"""invstid.stats reproduces the original research implementations.

The fixtures were recorded by running the original functions on the
synthetic inputs stored next to them (see tests/fixtures/README.md).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from invstid import stats

REF = Path(__file__).resolve().parents[1] / "fixtures" / "reference"
EXACT = {"float_precision": "round_trip"} if int(pd.__version__.split(".")[0]) < 3 else {}
SERIES = ["stretch", "eszs", "energy", "rounded"]


def _read(name: str) -> pd.DataFrame:
    return pd.read_csv(REF / name, **EXACT)


@pytest.fixture(scope="module")
def inputs() -> pd.DataFrame:
    frame = _read("stats_input.csv.gz")
    frame["timestamp_utc"] = pd.to_datetime(frame["timestamp_utc"], utc=True)
    return frame


def test_quantiles_match_reference():
    data = _read("stats_weighted_input.csv.gz")
    expected = _read("stats_quantiles_reference.csv.gz")
    assert len(expected) == 60
    for row in expected.itertuples():
        grp = data[data["case"] == row.case]
        assert stats.quantiles(grp["value"], [row.q])[row.q] == row.unweighted
        weighted = stats.weighted_quantile(grp["value"], grp["weight"], row.q)
        assert math.isclose(weighted, row.weighted, rel_tol=1e-12, abs_tol=1e-12)


def test_forward_outcomes_match_reference(inputs):
    expected = _read("stats_forward_reference.csv.gz")
    actual = stats.add_forward_outcomes(inputs, (1, 5, 20), threshold=0.0005)
    for h in (1, 5, 20):
        for name in ("return", "label", "mfe", "mae"):
            got = actual[f"forward_{name}_{h}"].astype(float).to_numpy()
            want = expected[f"{name}_{h}"].to_numpy(dtype=float)
            np.testing.assert_array_equal(got, want)


def test_threshold_transitions_match_reference(inputs):
    expected = _read("stats_transitions_reference.csv.gz")
    for s in SERIES:
        want = expected[expected["series"] == s].reset_index(drop=True)
        got = stats.threshold_transitions(
            inputs[s], lower=[-0.5, -1.0, -2.0, -3.0], upper=[0.5, 1.0, 2.0, 3.0]
        ).reset_index()
        assert list(got["side"]) == list(want["side"])
        for col in ("threshold", "count", "p_deeper", "p_revert", "p_equal", "avg_delta"):
            np.testing.assert_array_equal(got[col].to_numpy(dtype=float), want[col].to_numpy(dtype=float))
    assert (expected.loc[expected["series"] == "rounded", "p_equal"] > 0).any()


def test_excursions_match_reference(inputs):
    expected = _read("stats_excursions_reference.csv.gz")
    assert len(expected) > 2000
    for (s, side, thr), want in expected.groupby(["series", "side", "threshold"], sort=False):
        got = stats.excursions(inputs[s], thr, side)
        assert len(got) == len(want)
        for a, b in (
            ("start_idx", "start"),
            ("end_idx", "end"),
            ("length", "length"),
            ("start_z", "start_value"),
            ("min_z", "min_value"),
            ("max_z", "max_value"),
        ):
            np.testing.assert_array_equal(got[b].to_numpy(dtype=float), want[a].to_numpy(dtype=float))


def _close(actual: float, expected: float, decimals: int) -> bool:
    return abs(actual - expected) <= 0.5 * 10.0**-decimals + 1e-12


def test_distribution_diagnostics_match_reference(inputs):
    expected = _read("stats_printed_reference.csv.gz")
    rows = expected[expected["kind"] == "diagnostics"]
    assert len(rows) == 52
    for s in SERIES:
        got = stats.describe_distribution(inputs[s].dropna())
        for row in rows[rows["group"] == s].itertuples():
            assert _close(got[row.key], row.value, row.decimals), (s, row.key)


def test_hazard_and_conditional_outcomes_match_reference():
    runs = _read("stats_runs_input.csv.gz")
    expected = _read("stats_printed_reference.csv.gz")
    hazard = stats.run_hazard(runs["length"])
    for row in expected[expected["kind"] == "hazard"].itertuples():
        assert _close(hazard.loc[int(row.group), row.key], row.value, row.decimals)
    table = stats.conditional_outcomes(runs["length"], runs["forward3"])
    for row in expected[expected["kind"] == "forward_by_length"].itertuples():
        k = int(row.group)
        value = table.loc[k, row.key]
        if row.key == "std" and table.loc[k, "count"] == 1:
            # Documented difference: one observation has an undefined, not zero, deviation.
            assert row.value == 0.0 and np.isnan(value)
        else:
            assert _close(value, row.value, row.decimals), (k, row.key)
