"""Parameter search: exhaustive grid, a genetic algorithm and simulated annealing.

Each search maximizes a user-supplied ``objective(params) -> float``, where
``params`` maps parameter names to values. The objective can be anything: a
simulation run on a training window, an out-of-sample score, or a statistic
of an indicator. Every evaluation is recorded, so the result shows the whole
search surface, not only its maximum.

**These are search tools, not validation tools.** The best score found by a
search over many candidates is an optimistic estimate of how that candidate
performs, because the maximum of many noisy scores is biased upward. Search
on training data and judge the chosen parameters on data the search never
saw, for example with :func:`invstid.stats.walk_forward_splits`; see
``docs/optimize.md``.

* :func:`grid_search` evaluates every combination of the candidate values.
* :func:`genetic_search` evolves a population of real-valued parameter
  vectors within bounds: tournament selection, blend crossover with slight
  extrapolation, per-gene Gaussian mutation, reflection into bounds, elitism
  and early stopping, with an evaluation cache.
* :func:`simulated_annealing` walks one parameter at a time by a fixed step,
  accepting a worse candidate with probability ``exp(delta / T)`` under a
  geometric temperature schedule.

All three are deterministic for a given ``seed`` and objective.
"""

from __future__ import annotations

import itertools
import math
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

__all__ = [
    "OptimizationResult",
    "SearchStep",
    "genetic_search",
    "grid_search",
    "simulated_annealing",
]

Objective = Callable[[dict[str, Any]], float]


@dataclass(frozen=True)
class OptimizationResult:
    """The outcome of a parameter search.

    Attributes
    ----------
    method:
        ``"grid"``, ``"genetic"`` or ``"annealing"``.
    best_params, best_score:
        The highest-scoring parameters evaluated (the first one, on ties) and
        their score. ``best_params`` is ``None`` when no score exceeded
        ``-inf`` (for example, when every score was NaN).
    evaluations:
        One row per objective evaluation, in evaluation order: the parameters
        and ``score`` (plus ``generation`` or ``iteration`` where relevant).
        Cached repeats are not re-evaluated and do not appear twice.
    history:
        Per-generation (genetic) or per-iteration (annealing) progress; for a
        grid search, the same as ``evaluations``.
    final_params, final_score:
        For simulated annealing, the state the chain ended in, which need not
        be the best state it visited; ``None`` otherwise.
    """

    method: str
    best_params: dict[str, Any] | None
    best_score: float
    evaluations: pd.DataFrame
    history: pd.DataFrame
    final_params: dict[str, Any] | None = None
    final_score: float | None = None

    @property
    def n_evaluations(self) -> int:
        """Number of objective evaluations."""
        return len(self.evaluations)


# --- grid -----------------------------------------------------------------------------------------


def grid_search(objective: Objective, space: Mapping[str, Sequence[Any]]) -> OptimizationResult:
    """Evaluate ``objective`` on every combination of the values in ``space``.

    Combinations are enumerated in the order of ``space`` (the last parameter
    varies fastest). The best combination is the first with the highest
    score.

    >>> result = grid_search(lambda p: -(p["x"] - 2) ** 2, {"x": [0, 1, 2, 3]})
    >>> result.best_params, result.best_score, result.n_evaluations
    ({'x': 2}, 0, 4)
    """
    names = list(space)
    if not names:
        raise ValueError("space must name at least one parameter")
    for name in names:
        if len(space[name]) == 0:
            raise ValueError(f"no candidate values for {name!r}")

    rows: list[dict[str, Any]] = []
    best_params: dict[str, Any] | None = None
    best_score = float("-inf")
    for values in itertools.product(*(space[name] for name in names)):
        params = dict(zip(names, values, strict=True))
        score = objective(dict(params))
        rows.append({**params, "score": score})
        if score > best_score:
            best_score = score
            best_params = params
    evaluations = pd.DataFrame(rows, columns=[*names, "score"])
    return OptimizationResult("grid", best_params, best_score, evaluations, evaluations)


# --- genetic algorithm ----------------------------------------------------------------------------


def genetic_search(
    objective: Objective,
    bounds: Mapping[str, tuple[float, float]],
    *,
    pop_size: int = 40,
    generations: int = 60,
    tournament_k: int = 3,
    crossover_rate: float = 0.85,
    mutation_rate: float = 0.25,
    mutation_sigma: Mapping[str, float] | Sequence[float] | None = None,
    elitism: int = 2,
    patience: int = 15,
    seed: int | None = 42,
    round_key: int = 4,
    constraint: Callable[[dict[str, float]], bool] | None = None,
) -> OptimizationResult:
    """Maximize ``objective`` over real-valued parameters with a genetic algorithm.

    ``bounds`` maps each parameter to ``(low, high)``. Each generation keeps
    the ``elitism`` best individuals and fills the rest of the population by:

    1. **tournament selection**: the best of ``tournament_k`` individuals
       drawn without replacement;
    2. **blend crossover**, with probability ``crossover_rate``: per gene,
       ``w * a + (1 - w) * b`` with ``w`` uniform on [-0.25, 1.25], so
       children may extrapolate slightly beyond their parents;
    3. **Gaussian mutation**: each gene, with probability ``mutation_rate``,
       moves by a normal draw with standard deviation ``mutation_sigma``
       (default: 10% of the parameter's range).

    Out-of-bounds values are reflected back inside the bounds. When
    ``constraint`` is given, infeasible children are discarded and the
    initial population is drawn until feasible. The search stops early after
    ``patience`` generations without a new best. Scores are cached on
    parameters rounded to ``round_key`` decimals, so a repeated candidate is
    not re-evaluated.

    The random draws come from ``numpy.random.RandomState(seed)``, so a
    given seed always produces the same search.
    """
    names = list(bounds)
    if not names:
        raise ValueError("bounds must name at least one parameter")
    lows_highs = np.array([bounds[name] for name in names], dtype=float)
    if (lows_highs[:, 0] > lows_highs[:, 1]).any():
        raise ValueError("each bound must be (low, high) with low <= high")
    if pop_size < 2:
        raise ValueError("pop_size must be >= 2")
    if not 1 <= tournament_k <= pop_size:
        raise ValueError("tournament_k must be between 1 and pop_size")
    if generations < 0 or patience < 1:
        raise ValueError("generations must be >= 0 and patience >= 1")
    if mutation_sigma is None:
        sigma = 0.1 * (lows_highs[:, 1] - lows_highs[:, 0])
    elif isinstance(mutation_sigma, Mapping):
        sigma = np.array([mutation_sigma[name] for name in names], dtype=float)
    else:
        sigma = np.array(mutation_sigma, dtype=float)
        if sigma.shape != (len(names),):
            raise ValueError("mutation_sigma must give one value per parameter")
    elitism = max(0, min(elitism, pop_size))
    rng = np.random.RandomState(seed)
    cache: dict[tuple[float, ...], float] = {}
    rows: list[dict[str, Any]] = []
    generation = 0

    def as_params(vector: np.ndarray) -> dict[str, float]:
        return {name: float(x) for name, x in zip(names, vector, strict=True)}

    def feasible(vector: np.ndarray) -> bool:
        return constraint is None or bool(constraint(as_params(vector)))

    def score(vector: np.ndarray) -> float:
        key = tuple(round(float(x), round_key) for x in vector)
        if key not in cache:
            value = float(objective(as_params(vector)))
            cache[key] = value
            rows.append({**as_params(vector), "score": value, "generation": generation})
        return cache[key]

    def reflect(vector: np.ndarray) -> np.ndarray:
        out = vector.copy()
        for i in range(len(out)):
            lo, hi = lows_highs[i]
            if out[i] < lo:
                out[i] = lo + (lo - out[i])
            if out[i] > hi:
                out[i] = hi - (out[i] - hi)
            out[i] = min(max(out[i], lo), hi)
        return out

    def select(population: np.ndarray, fitness: np.ndarray) -> np.ndarray:
        idxs = rng.choice(len(population), size=tournament_k, replace=False)
        return population[idxs[np.argmax(fitness[idxs])]].copy()

    def crossover(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if rng.rand() > crossover_rate:
            return a.copy(), b.copy()
        w = rng.uniform(low=-0.25, high=1.25, size=a.shape)
        return reflect(w * a + (1 - w) * b), reflect(w * b + (1 - w) * a)

    def mutate(vector: np.ndarray) -> np.ndarray:
        child = vector.copy()
        for i in range(len(child)):
            if rng.rand() < mutation_rate:
                child[i] += rng.normal(0.0, sigma[i])
        return reflect(child)

    initial: list[np.ndarray] = []
    attempts = 0
    while len(initial) < pop_size and attempts < pop_size * 20:
        attempts += 1
        candidate = np.array([rng.uniform(lows_highs[i, 0], lows_highs[i, 1]) for i in range(len(names))])
        if feasible(candidate):
            initial.append(candidate)
    if len(initial) < pop_size:
        raise RuntimeError("could not draw a feasible initial population within the bounds and constraint")
    population = np.array(initial)
    fitness = np.array([score(ind) for ind in population], dtype=float)

    best_idx = int(np.argmax(fitness))
    best = population[best_idx].copy()
    best_score = float(fitness[best_idx])
    history = [{"generation": 0, "best_score": best_score, **as_params(best)}]
    stale = 0
    for generation in range(1, generations + 1):  # score() records the current generation
        elite_idx = np.argsort(fitness)[::-1][:elitism]
        next_pop = [population[i].copy() for i in elite_idx]
        while len(next_pop) < pop_size:
            child1, child2 = crossover(select(population, fitness), select(population, fitness))
            child1, child2 = mutate(child1), mutate(child2)
            if feasible(child1):
                next_pop.append(child1)
            if len(next_pop) < pop_size and feasible(child2):
                next_pop.append(child2)
        population = np.array(next_pop)
        fitness = np.array([score(ind) for ind in population], dtype=float)

        gen_idx = int(np.argmax(fitness))
        if float(fitness[gen_idx]) > best_score:
            best_score = float(fitness[gen_idx])
            best = population[gen_idx].copy()
            stale = 0
        else:
            stale += 1
        history.append(
            {
                "generation": generation,
                "best_score": best_score,
                **as_params(best),
                "generation_best": float(np.max(fitness)),
                "generation_mean": float(np.mean(fitness)),
                "generation_median": float(np.median(fitness)),
            }
        )
        if stale >= patience:
            break

    evaluations = pd.DataFrame(rows, columns=[*names, "score", "generation"])
    return OptimizationResult("genetic", as_params(best), best_score, evaluations, pd.DataFrame(history))


# --- simulated annealing --------------------------------------------------------------------------


@dataclass(frozen=True)
class SearchStep:
    """The range and step of one parameter for :func:`simulated_annealing`."""

    minimum: float
    maximum: float
    step: float

    def __post_init__(self) -> None:
        if self.minimum > self.maximum:
            raise ValueError("minimum must be <= maximum")
        if self.step <= 0:
            raise ValueError("step must be > 0")


@dataclass
class _Chain:
    params: dict[str, Any]
    score: float
    history: list[dict[str, Any]] = field(default_factory=list)


def simulated_annealing(
    objective: Objective,
    space: Mapping[str, SearchStep | tuple[float, float, float]],
    start: Mapping[str, Any],
    *,
    iterations: int = 100,
    t_start: float = 1.0,
    t_end: float = 0.01,
    seed: int | None = None,
) -> OptimizationResult:
    """Maximize ``objective`` by simulated annealing from ``start``.

    ``space`` maps each tunable parameter to a :class:`SearchStep` (or a
    ``(minimum, maximum, step)`` tuple); ``start`` gives the initial value of
    every tunable parameter and may hold fixed parameters too, which are
    passed to the objective unchanged.

    At iteration ``i`` the temperature is
    ``T = t_start * (t_end / t_start) ** (i / iterations)``. One tunable
    parameter, chosen uniformly, moves one step up or down (clamped to its
    range). A better candidate is always accepted; a worse one with
    probability ``exp((new - current) / (T + 1e-9))``. A candidate with an
    equal score is always accepted.

    The result's ``best_params`` is the best state visited;
    ``final_params`` is the state the chain ended in. Random draws come from
    ``random.Random(seed)``.
    """
    steps = {name: spec if isinstance(spec, SearchStep) else SearchStep(*spec) for name, spec in space.items()}
    if not steps:
        raise ValueError("space must name at least one parameter")
    missing = [name for name in steps if name not in start]
    if missing:
        raise ValueError(f"start gives no value for {missing}")
    if iterations < 0 or t_start <= 0 or t_end <= 0:
        raise ValueError("iterations must be >= 0 and temperatures > 0")

    rng = random.Random(seed)
    names = list(steps)
    initial = dict(start)
    chain = _Chain(initial, objective(dict(initial)))
    evaluations = [{**initial, "score": chain.score, "iteration": -1}]
    best_params, best_score = dict(initial), chain.score

    for i in range(iterations):
        temperature = t_start * ((t_end / t_start) ** (i / float(iterations)))
        candidate = dict(chain.params)
        name = rng.choice(names)
        spec = steps[name]
        moved = candidate[name] + rng.choice([-1, 1]) * spec.step
        candidate[name] = max(spec.minimum, min(spec.maximum, moved))
        score = objective(dict(candidate))
        evaluations.append({**candidate, "score": score, "iteration": i})

        if score > chain.score:
            accepted = True
        else:
            accepted = rng.random() < math.exp((score - chain.score) / (temperature + 1e-9))
        if accepted:
            chain.params, chain.score = candidate, score
        if chain.score > best_score:
            best_params, best_score = dict(chain.params), chain.score
        chain.history.append(
            {
                "iteration": i,
                "temperature": temperature,
                "parameter": name,
                "value": candidate[name],
                "score": score,
                "accepted": accepted,
                "current_score": chain.score,
                "best_score": best_score,
            }
        )

    columns = [*initial, "score", "iteration"]
    history = pd.DataFrame(
        chain.history,
        columns=["iteration", "temperature", "parameter", "value", "score", "accepted", "current_score", "best_score"],
    )
    return OptimizationResult(
        "annealing",
        best_params,
        best_score,
        pd.DataFrame(evaluations, columns=columns),
        history,
        final_params=dict(chain.params),
        final_score=chain.score,
    )
