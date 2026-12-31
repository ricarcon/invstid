"""Independent checks of invstid.statespace."""

from __future__ import annotations

import doctest
import math

import numpy as np
import pandas as pd
import pytest

import invstid
import invstid.statespace
from invstid import stats
from invstid.statespace import (
    NoEligibleNeighborsError,
    StateSpace,
    StateSpaceConfig,
    calibration_table,
    entropy_confidence,
    evaluate_out_of_sample,
    predicted_label,
    probability_scores,
)


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    bars = invstid.add_indicators(invstid.generate_ohlcv(3000, seed=21), ["stretch", "eszs", "vector"])
    return stats.add_forward_outcomes(bars, 5, threshold=0.0005)


FEATS = ["stretch_z_adjusted", "eszs_z_adjusted", "vector_velocity_bps"]


def test_docstring_example():
    failures, _ = doctest.testmod(invstid.statespace, verbose=False)
    assert failures == 0


def test_neighbours_match_brute_force(frame):
    space = StateSpace.fit(frame, FEATS, label="forward_label_5", outcomes=["forward_return_5"])
    ref = frame.dropna(subset=[*FEATS, "forward_label_5", "forward_return_5"])
    x = ref[FEATS].to_numpy()
    mean, std = x.mean(axis=0), x.std(axis=0)
    q = np.array([1.2, -0.4, 0.05])
    z = (x - mean) / std
    qz = (q - mean) / std
    d = np.sqrt(((z - qz) ** 2).sum(axis=1))
    order = np.lexsort((np.arange(len(d)), d))[:100]
    hood = space.query(dict(zip(FEATS, q, strict=True)))
    np.testing.assert_array_equal(hood.neighbors["index"], ref.index[order])
    np.testing.assert_allclose(hood.neighbors["distance"], d[order], rtol=1e-12)
    w = 1 / (d[order] + 1e-12)
    w /= w.sum()
    labels = ref["forward_label_5"].to_numpy()[order]
    assert hood.metrics["prob_up"] == pytest.approx(w[labels == 1].sum())
    r = ref["forward_return_5"].to_numpy()[order]
    assert hood.outcomes["forward_return_5"]["mean"] == pytest.approx(r.mean())
    assert hood.outcomes["forward_return_5"]["weighted_mean"] == pytest.approx((w * r).sum())
    assert hood.neighbors["weight"].sum() == pytest.approx(1.0)
    assert (np.diff(hood.neighbors["distance"]) >= 0).all()


def test_ties_break_by_position():
    data = pd.DataFrame({"a": [1.0, 0.0, 1.0, 1.0, 5.0], "label": [1, 0, -1, 0, 1]})
    hood = StateSpace.fit(data, ["a"], label="label", config=StateSpaceConfig(k=3)).query([1.0])
    assert hood.neighbors["position"].tolist() == [0, 2, 3]


def test_weighting_options():
    data = pd.DataFrame({"a": [0.0, 1.0, 2.0, 0.0], "y": [1.0, 2.0, 3.0, 5.0]})
    uniform = StateSpace.fit(data, ["a"], outcomes=["y"], config=StateSpaceConfig(k=3, weighting="uniform"))
    assert uniform.query([0.0]).neighbors["weight"].tolist() == pytest.approx([1 / 3] * 3)
    dominate = StateSpace.fit(data, ["a"], outcomes=["y"], config=StateSpaceConfig(k=3, exact_matches="dominate"))
    hood = dominate.query([0.0])
    assert hood.neighbors["weight"].tolist() == [0.5, 0.5, 0.0]
    assert hood.outcomes["y"]["weighted_mean"] == 3.0
    include = StateSpace.fit(data, ["a"], outcomes=["y"], config=StateSpaceConfig(k=3))
    assert include.query([0.0]).neighbors["weight"].iloc[2] > 0


def test_entropy_confidence_and_predicted_label():
    assert entropy_confidence(1 / 3, 1 / 3, 1 / 3) == pytest.approx(0.0, abs=1e-12)
    assert entropy_confidence(0.0, 0.0, 1.0) == pytest.approx(1.0, abs=1e-9)
    p = np.array([0.2, 0.3, 0.5])
    assert entropy_confidence(*p) == pytest.approx(1 + (p * np.log(p)).sum() / np.log(3))
    assert predicted_label(0.3, 0.4, 0.3) == 0  # flat wins ties and pluralities
    assert predicted_label(0.45, 0.1, 0.45) == 1  # up wins an up/down tie
    assert predicted_label(0.4, 0.1, 0.5) == 1
    assert predicted_label(0.4, 0.1, 0.5, margin_cutoff=0.2) == 0


def test_exclusion_window_prevents_self_matches(frame):
    space = StateSpace.fit(frame, FEATS, label="forward_label_5", config=StateSpaceConfig(k=20))
    pos = 1500
    state = frame.loc[pos, FEATS]
    assert space.query(state).neighbors["position"].iloc[0] == pos
    hood = space.query(state, exclude_position=pos, exclude_window=5)
    assert (np.abs(hood.neighbors["position"] - pos) > 5).all()
    table = space.query_frame(frame.iloc[[pos]], exclude_window=5)
    assert table.loc[pos, "prob_up"] == pytest.approx(hood.metrics["prob_up"])


def test_pairwise_mode_handles_missing_values():
    data = pd.DataFrame({"a": [0.0, 1.0, np.nan, 3.0], "b": [0.0, np.nan, 2.0, 3.0], "y": [1.0, 2.0, 3.0, 4.0]})
    cfg = StateSpaceConfig(k=4, missing="pairwise", min_overlap_fraction=1.0)
    space = StateSpace.fit(data, ["a", "b"], outcomes=["y"], config=cfg)
    hood = space.query([0.0, 0.0])
    assert hood.neighbors["position"].tolist() == [0, 3]  # rows 1 and 2 share only one feature
    with pytest.raises(NoEligibleNeighborsError):
        space.query([np.nan, np.nan])
    half = StateSpace.fit(data, ["a", "b"], outcomes=["y"], config=StateSpaceConfig(k=4, missing="pairwise"))
    assert len(half.query([0.0, np.nan])) == 3


@pytest.mark.parametrize(
    "kwargs",
    [{"k": 0}, {"missing": "drop"}, {"min_overlap_fraction": 0}, {"weighting": "gauss"}, {"epsilon": 0}],
)
def test_config_validation(kwargs):
    with pytest.raises(ValueError):
        StateSpaceConfig(**kwargs)


def test_fit_and_query_validation():
    data = pd.DataFrame({"a": [0.0, 1.0, np.inf], "label": [1, 0, 2]})
    with pytest.raises(ValueError):
        StateSpace.fit(data, ["a"])  # infinite feature
    with pytest.raises(ValueError):
        StateSpace.fit(data.iloc[:2].assign(label=[1, 2]), ["a"], label="label")
    with pytest.raises(ValueError):
        StateSpace.fit(data, ["missing"])
    space = StateSpace.fit(data.iloc[:2], ["a"])
    with pytest.raises(ValueError):
        space.query([np.nan])
    with pytest.raises(ValueError):
        space.query([1.0, 2.0])


def test_sklearn_backend_matches_numpy(frame):
    pytest.importorskip("sklearn")
    kwargs = {"label": "forward_label_5", "outcomes": ["forward_return_5"]}
    a = StateSpace.fit(frame, FEATS, **kwargs)
    b = StateSpace.fit(frame, FEATS, config=StateSpaceConfig(backend="sklearn"), **kwargs)
    for pos in (600, 1500, 2500):
        state = frame.loc[pos, FEATS]
        ha, hb = (
            a.query(state, exclude_position=pos, exclude_window=5),
            b.query(state, exclude_position=pos, exclude_window=5),
        )
        np.testing.assert_array_equal(ha.neighbors["position"], hb.neighbors["position"])
        assert ha.metrics["confidence"] == pytest.approx(hb.metrics["confidence"], rel=1e-12)


def test_probability_scores_and_calibration():
    probs = pd.DataFrame({"prob_down": [0.2, 0.5], "prob_flat": [0.3, 0.0], "prob_up": [0.5, 0.5]})
    s = probability_scores(probs, [1, -1])
    assert s["brier"] == pytest.approx(((0.04 + 0.09 + 0.25) + (0.25 + 0 + 0.25)) / 2)
    assert s["log_loss"] == pytest.approx(-math.log(0.5))
    table = calibration_table([0.05, 0.15, 0.95, 0.96], [0, 1, 1, 1], bins=[0, 0.5, 1])
    assert table["count"].tolist() == [2, 2] and table["observed"].tolist() == [0.5, 1.0]


def test_evaluate_out_of_sample_on_random_walk(frame):
    train, test = stats.holdout_split(len(frame), 0.3, gap=5)
    estimates, metrics = evaluate_out_of_sample(
        frame,
        FEATS,
        train,
        test,
        label="forward_label_5",
        outcome="forward_return_5",
        config=StateSpaceConfig(k=50),
    )
    assert len(estimates) == len(test) and metrics["scored_rows"] > 800
    # Synthetic data has no predictive structure: no meaningful skill over the base rates.
    assert abs(metrics["brier_skill"]) < 0.05
    assert abs(metrics["rank_correlation"]) < 0.15
    assert set(metrics["baseline_probabilities"]) == {-1, 0, 1}
    with pytest.raises(ValueError):
        evaluate_out_of_sample(frame, FEATS, train, test)
