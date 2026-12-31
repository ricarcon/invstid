"""Parameter search: grid, genetic algorithm and simulated annealing.

The reference tests compare with outputs of the original (pre-release)
optimizers run on the synthetic objectives below; see
``tests/fixtures/README.md``. The objectives use only arithmetic, so they
evaluate identically on every platform. Floating-point values are compared
to a relative tolerance of 1e-9 (random draws pass through platform maths
libraries); counts, generations and accepted moves are compared exactly.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from invstid.optimize import OptimizationResult, SearchStep, genetic_search, grid_search, simulated_annealing
from tests.conftest import FIXTURES

EXACT = {"float_precision": "round_trip"} if int(pd.__version__.split(".")[0]) < 3 else {}
NAMES = ["le", "lx", "se", "sx"]
BOUNDS = dict(zip(NAMES, [(-3.0, -1.6), (-2.8, -0.1), (2.0, 3.8), (0.1, 2.8)], strict=True))
SIGMA = [0.12, 0.10, 0.12, 0.10]
GA_SETTINGS = [
    dict(pop_size=24, generations=30, mutation_rate=0.3, elitism=2, patience=8, seed=42, constrained=True),
    dict(pop_size=16, generations=40, mutation_rate=0.25, elitism=1, patience=40, seed=7, constrained=False),
    dict(pop_size=30, generations=12, mutation_rate=0.5, elitism=3, patience=5, seed=123, constrained=True),
    dict(pop_size=12, generations=80, mutation_rate=0.1, elitism=2, patience=3, seed=5, constrained=True),
]
SA_NAMES = ["x0", "x1", "x2", "x3", "x4", "x5"]
SA_SPACE = dict(
    zip(
        SA_NAMES,
        [(-8.0, -0.5, 0.1), (-8.0, -0.5, 0.1), (0.0, 0.5, 0.01), (0.05, 1.0, 0.05), (1, 50, 1), (3, 50, 1)],
        strict=True,
    )
)
SA_START = dict(zip(SA_NAMES, [-2.0, -0.6, 0.2, 0.5, 10, 20], strict=True))
SA_SETTINGS = [(3, 150), (11, 60), (2027, 250)]


def threshold_score(p: dict) -> float:
    a, b, c, d = p["le"] + 2.2, p["lx"] + 0.9, p["se"] - 2.9, p["sx"] - 1.1
    return (
        -(3.0 * a * a + b * b + 2.0 * c * c + d * d)
        + 0.8 * a * a * a
        - 0.6 * c * c * c * c
        + 0.5 * a * c
        - 0.3 * b * d
        + 0.25 * (b * b - 0.04) * (d * d - 0.09)
    )


def ordered(p: dict) -> bool:
    return p["le"] < p["lx"] < 0.0 and p["se"] > p["sx"] > 0.0


def composite_score(p: dict) -> float:
    x0, x1, x2, x3, x4, x5 = (p[n] for n in SA_NAMES)
    pnl = 40000.0 - 900.0 * (x0 + 2.7) * (x0 + 2.7) - 1300.0 * (x1 + 1.1) * (x1 + 1.1) + 25000.0 * x2 * (0.5 - x2)
    sharpe = 1.2 - 40.0 * (x3 - 0.35) * (x3 - 0.35) - 0.02 * (x4 - 17.0) * (x4 - 17.0) + 0.08 * x5 - 0.0015 * x5 * x5
    pf = 1.4 + 0.1 * x2 - 0.00003 * (x5 - 30.0) * (x5 - 30.0) * (x5 - 30.0) / 30.0
    dd_reward = max(1.0 - (0.2 + 0.3 * x3 * x3 + 0.001 * x4), 0.0)
    return 0.45 * sharpe + 0.25 * pf + 0.20 * dd_reward + 0.10 * (pnl / 100000.0)


def _read(name: str) -> pd.DataFrame:
    return pd.read_csv(FIXTURES / "reference" / f"{name}.csv.gz", **EXACT)


def _close(actual, expected) -> None:
    np.testing.assert_allclose(np.asarray(actual, float), np.asarray(expected, float), rtol=1e-9, atol=1e-12)


# --- equivalence with the original implementation ------------------------------------------------


def test_grid_matches_reference() -> None:
    reference = _read("optimize_grid_reference")
    space = {name: sorted(reference[name].unique()) for name in NAMES}
    result = grid_search(threshold_score, space)
    assert result.n_evaluations == len(reference) == 108
    _close(result.evaluations[NAMES], reference[NAMES])
    _close(result.evaluations["score"], reference["score"])
    best = reference.loc[reference["best"]].iloc[0]
    assert [result.best_params[n] for n in NAMES] == [best[n] for n in NAMES]


@pytest.mark.parametrize("setting", range(len(GA_SETTINGS)))
def test_genetic_matches_reference(setting: int) -> None:
    s = GA_SETTINGS[setting]
    history = _read("optimize_genetic_history").query("setting == @setting")
    evaluations = _read("optimize_genetic_evaluations").query("setting == @setting")
    result = genetic_search(
        threshold_score,
        BOUNDS,
        pop_size=s["pop_size"],
        generations=s["generations"],
        mutation_rate=s["mutation_rate"],
        mutation_sigma=SIGMA,
        elitism=s["elitism"],
        patience=s["patience"],
        seed=s["seed"],
        constraint=ordered if s["constrained"] else None,
    )
    assert result.n_evaluations == len(evaluations)
    assert list(result.history["generation"]) == list(history["generation"])
    assert list(result.evaluations["generation"]) == list(evaluations["generation"])
    _close(result.evaluations[[*NAMES, "score"]], evaluations[[*NAMES, "score"]])
    _close(result.history[["best_score", *NAMES]], history[["best_score", *NAMES]])
    later = history["generation"] > 0
    for column in ("generation_best", "generation_mean", "generation_median"):
        _close(result.history.loc[later.to_numpy(), column], history.loc[later, column])
    assert result.best_score == pytest.approx(history["best_score"].iloc[-1], rel=1e-12)


@pytest.mark.parametrize("setting", range(len(SA_SETTINGS)))
def test_annealing_matches_reference(setting: int) -> None:
    seed, iterations = SA_SETTINGS[setting]
    reference = _read("optimize_annealing_reference").query("setting == @setting")
    steps, final = reference[~reference["final"].astype(bool)], reference[reference["final"].astype(bool)].iloc[0]
    result = simulated_annealing(composite_score, SA_SPACE, SA_START, iterations=iterations, seed=seed)
    assert list(result.history["parameter"]) == list(steps["parameter"])
    assert list(result.history["accepted"]) == list(steps["accepted"].astype(bool))
    _close(
        result.history[["value", "score", "current_score", "best_score"]],
        steps[["value", "score", "current_score", "best_score"]],
    )
    _close([result.final_params[n] for n in SA_NAMES], [final[f"final_{n}"] for n in SA_NAMES])
    assert result.final_score == pytest.approx(final["score"], rel=1e-12)
    assert result.n_evaluations == iterations + 1


# --- grid -----------------------------------------------------------------------------------------


def test_grid_order_ties_and_validation() -> None:
    result = grid_search(lambda p: p["a"] % 2, {"a": [3, 5, 2], "b": ["x", "y"]})
    assert list(result.evaluations["a"]) == [3, 3, 5, 5, 2, 2]  # the last parameter varies fastest
    assert result.best_params == {"a": 3, "b": "x"}  # the first of the tied maxima
    assert isinstance(result, OptimizationResult) and result.method == "grid"
    nan = grid_search(lambda p: float("nan"), {"a": [1, 2]})
    assert nan.best_params is None and nan.best_score == float("-inf") and nan.n_evaluations == 2
    with pytest.raises(ValueError):
        grid_search(lambda p: 0.0, {})
    with pytest.raises(ValueError):
        grid_search(lambda p: 0.0, {"a": []})


# --- genetic algorithm ----------------------------------------------------------------------------


def test_genetic_finds_a_known_optimum_within_bounds() -> None:
    def bowl(p: dict) -> float:
        return -((p["x"] - 0.3) ** 2) - (p["y"] + 1.2) ** 2

    result = genetic_search(bowl, {"x": (-2.0, 2.0), "y": (-2.0, 2.0)}, pop_size=30, generations=60, seed=1)
    assert result.best_params["x"] == pytest.approx(0.3, abs=0.05)
    assert result.best_params["y"] == pytest.approx(-1.2, abs=0.05)
    evaluated = result.evaluations
    assert evaluated["x"].between(-2.0, 2.0).all() and evaluated["y"].between(-2.0, 2.0).all()
    keys = evaluated[["x", "y"]].round(4).apply(tuple, axis=1)
    assert keys.is_unique  # the cache prevents re-evaluating a candidate
    again = genetic_search(bowl, {"x": (-2.0, 2.0), "y": (-2.0, 2.0)}, pop_size=30, generations=60, seed=1)
    pd.testing.assert_frame_equal(result.evaluations, again.evaluations)


def test_genetic_constraint_elitism_and_errors() -> None:
    result = genetic_search(threshold_score, BOUNDS, pop_size=10, generations=10, elitism=0, seed=3, constraint=ordered)
    assert result.evaluations.apply(lambda r: ordered(r.to_dict()), axis=1).all()
    assert result.history["best_score"].is_monotonic_increasing
    with pytest.raises(RuntimeError, match="feasible"):
        genetic_search(lambda p: 0.0, {"x": (0.0, 1.0)}, pop_size=4, constraint=lambda p: False)
    with pytest.raises(ValueError):
        genetic_search(lambda p: 0.0, {"x": (1.0, 0.0)})
    with pytest.raises(ValueError):
        genetic_search(lambda p: 0.0, {"x": (0.0, 1.0)}, mutation_sigma=[0.1, 0.2])
    with pytest.raises(ValueError):
        genetic_search(lambda p: 0.0, {"x": (0.0, 1.0)}, pop_size=4, tournament_k=5)


# --- simulated annealing --------------------------------------------------------------------------


def test_annealing_steps_clamping_and_fixed_parameters() -> None:
    seen: list[dict] = []

    def objective(p: dict) -> float:
        seen.append(p)
        return -abs(p["x"] - 0.5)

    result = simulated_annealing(
        objective, {"x": SearchStep(0.0, 1.0, 0.25)}, {"x": 0.0, "label": "fixed"}, iterations=40, seed=0
    )
    assert all(p["label"] == "fixed" for p in seen)
    assert {p["x"] for p in seen} <= {0.0, 0.25, 0.5, 0.75, 1.0}  # one step at a time, clamped to the range
    assert result.best_params["x"] == 0.5 and result.best_score == 0.0
    assert result.best_score >= result.final_score
    assert result.history["temperature"].iloc[0] == 1.0
    assert result.history["temperature"].is_monotonic_decreasing


def test_annealing_acceptance_rule() -> None:
    # A flat objective: every candidate scores the same, so every move is accepted.
    flat = simulated_annealing(lambda p: 1.0, {"x": (0.0, 10.0, 1.0)}, {"x": 5.0}, iterations=30, seed=4)
    assert flat.history["accepted"].all()
    # A steep objective at low temperature: worse moves are essentially never accepted.
    steep = simulated_annealing(
        lambda p: -1000.0 * p["x"], {"x": (0.0, 10.0, 1.0)}, {"x": 5.0}, iterations=60, t_start=0.01, seed=4
    )
    worse = steep.history["score"] < steep.history["current_score"].shift(fill_value=-5000.0)
    assert not steep.history.loc[worse, "accepted"].any()
    assert steep.final_params["x"] == 0.0
    expected = math.exp(-1.0 / (1.0 + 1e-9))
    assert 0.3 < expected < 0.4  # the probability of accepting a move one unit worse at T = 1


def test_annealing_validation() -> None:
    with pytest.raises(ValueError, match="start"):
        simulated_annealing(lambda p: 0.0, {"x": (0.0, 1.0, 0.1)}, {}, iterations=1)
    with pytest.raises(ValueError):
        SearchStep(1.0, 0.0, 0.1)
    with pytest.raises(ValueError):
        SearchStep(0.0, 1.0, 0.0)
    with pytest.raises(ValueError):
        simulated_annealing(lambda p: 0.0, {}, {"x": 0.0})
