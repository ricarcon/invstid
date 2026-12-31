"""Equivalence with the execution engine invstid.simulation was extracted from.

``tests/fixtures/reference/simulation_records.csv.gz`` holds the execution
records produced by the original engine for every scenario in
``tests/simulation/scenarios.py`` (265 scenarios on synthetic one-minute bars,
covering each ambiguity, gap, pending-end, expiration, horizon, pre-entry,
concurrency and invalidation policy). This test reruns the catalogue with
``invstid.simulation`` and requires identical records and metrics.
"""

from __future__ import annotations

import io

import pandas as pd
import pytest

from tests.conftest import FIXTURES
from tests.simulation import scenarios


def _roundtrip(frame: pd.DataFrame) -> pd.DataFrame:
    buffer = io.StringIO()
    frame.to_csv(buffer, index=False, float_format="%.17g")
    buffer.seek(0)
    return pd.read_csv(buffer, keep_default_na=True, **scenarios.EXACT_FLOATS)


@pytest.fixture(scope="module")
def computed():
    return scenarios.build_records(scenarios.invstid_engine())


def test_execution_records_match_reference(computed):
    records, _ = computed
    expected = pd.read_csv(FIXTURES / "reference" / "simulation_records.csv.gz", **scenarios.EXACT_FLOATS)
    actual = _roundtrip(records)
    assert list(actual.columns) == list(expected.columns)
    assert len(actual) == len(expected) == 19155
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)


def test_execution_metrics_match_reference(computed):
    _, metrics = computed
    expected = pd.read_csv(FIXTURES / "reference" / "simulation_metrics.csv.gz", **scenarios.EXACT_FLOATS)
    pd.testing.assert_frame_equal(_roundtrip(metrics), expected, check_exact=True)


def test_reference_covers_every_disposition():
    expected = pd.read_csv(FIXTURES / "reference" / "simulation_records.csv.gz", **scenarios.EXACT_FLOATS)
    statuses = set(expected["status"])
    for status in (
        "RESOLVED",
        "CANCELLED",
        "INVALIDATED",
        "EXPIRED_UNFILLED",
        "PENDING_UNRESOLVED",
        "PENDING_AMBIGUOUS",
        "FILL_REJECTED",
        "PRE_ENTRY_INVALIDATED",
        "CONCURRENCY_BLOCKED",
        "INCOMPLETE_DATA_BOUNDARY",
        "INTRABAR_UNRESOLVED",
    ):
        assert status in statuses
    reasons = set(expected["exit_reason"].dropna())
    assert {"TP", "SL", "TIME", "TERMINAL", "FAST_INVALIDATION", "INTRABAR_UNRESOLVED"} <= reasons
