"""invstid.statespace reproduces the original nearest-neighbour implementations.

Fixtures were recorded by running the original classifier (with
scikit-learn) and the original missing-tolerant analogue search on the
synthetic inputs stored next to them (see tests/fixtures/README.md).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from invstid.statespace import NoEligibleNeighborsError, StateSpace, StateSpaceConfig

REF = Path(__file__).resolve().parents[1] / "fixtures" / "reference"
EXACT = {"float_precision": "round_trip"} if int(pd.__version__.split(".")[0]) < 3 else {}
FEATURES = ["stretch", "eszs", "vector", "energy"]


def _read(name: str) -> pd.DataFrame:
    return pd.read_csv(REF / name, **EXACT)


@pytest.fixture(scope="module")
def complete():
    data = _read("statespace_complete_input.csv.gz")
    space = StateSpace.fit(
        data, FEATURES, label="label", outcomes=["retT", "mfeT", "maeT"], config=StateSpaceConfig(k=100)
    )
    return space, _read("statespace_complete_queries.csv.gz"), _read("statespace_complete_neighbors.csv.gz")


def test_complete_mode_neighbors_match_reference(complete):
    space, queries, neighbors = complete
    assert len(queries) == 60
    for q in queries.itertuples():
        hood = space.query([getattr(q, f) for f in FEATURES])
        want = neighbors[neighbors["query"] == q.query]
        np.testing.assert_array_equal(hood.neighbors["position"], want["position"])
        np.testing.assert_allclose(hood.neighbors["distance"], want["distance"], rtol=1e-12, atol=1e-13)


def test_complete_mode_summaries_match_reference(complete):
    space, queries, _ = complete
    summary = _read("statespace_complete_summary.csv.gz").set_index("query")
    for q in queries.itertuples():
        hood = space.query([getattr(q, f) for f in FEATURES])
        m, o = hood.metrics, hood.outcomes
        got = {
            "prob_up": m["prob_up"],
            "prob_down": m["prob_down"],
            "prob_flat": m["prob_flat"],
            "bias": m["bias"],
            "confidence": m["confidence"],
            "directional_mass": m["directional_mass"],
            "margin": m["margin"],
            "decisiveness": m["decisiveness"],
            "ret_mean": o["retT"]["mean"],
            "ret_abs_mean": o["retT"]["abs_mean"],
            "ret_std": o["retT"]["std"],
            "ret_p25": o["retT"]["p25"],
            "ret_p50": o["retT"]["p50"],
            "ret_p75": o["retT"]["p75"],
            "mfe_mean": o["mfeT"]["mean"],
            "mfe_std": o["mfeT"]["std"],
            "mfe_p90": o["mfeT"]["p90"],
            "mae_mean": o["maeT"]["mean"],
            "mae_p10": o["maeT"]["p10"],
            "dispersion": o["retT"]["std"],
        }
        want = summary.loc[q.query]
        for key, value in got.items():
            assert value == pytest.approx(want[key], rel=1e-12, abs=1e-15), (q.query, key)
        assert hood.predicted_label() == want["direction"]
        assert hood.predicted_label(0.2) == want["direction_cut_0_2"]


def test_pairwise_mode_matches_reference():
    data = _read("statespace_pairwise_input.csv.gz")
    feats = [*FEATURES, "flat"]
    cfg = StateSpaceConfig(k=25, missing="pairwise", min_overlap_fraction=0.6, epsilon=1e-6, exact_matches="dominate")
    space = StateSpace.fit(data, feats, outcomes=["outcome"], config=cfg)
    queries = _read("statespace_pairwise_queries.csv.gz")
    neighbors = _read("statespace_pairwise_neighbors.csv.gz")
    summary = _read("statespace_pairwise_summary.csv.gz").set_index("query")
    assert (summary["contributing"] == 0).sum() == 3
    assert ((summary["contributing"] > 0) & (summary["contributing"] < 25)).sum() == 20
    for q in queries.itertuples():
        state = [getattr(q, f) for f in feats]
        want = summary.loc[q.query]
        if want["contributing"] == 0:
            with pytest.raises(NoEligibleNeighborsError):
                space.query(state)
            continue
        hood = space.query(state)
        rows = neighbors[neighbors["query"] == q.query]
        np.testing.assert_array_equal(hood.neighbors["position"], rows["position"])
        # Python 3.12's compensated sum() can move the original's distances by one ulp.
        np.testing.assert_allclose(hood.neighbors["distance"], rows["distance"], rtol=1e-12, atol=0)
        np.testing.assert_allclose(hood.neighbors["weight"], rows["weight"], rtol=1e-12, atol=0)
        assert (hood.neighbors["weight"] > 0).sum() == want["contributing"]
        for name in ("weighted_p25", "weighted_p50", "weighted_p75"):
            assert hood.outcomes["outcome"][name] == pytest.approx(want[name], rel=1e-12, abs=1e-12)
