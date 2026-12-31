"""Behavioral contract 13: time-slicing over internal data gaps is
timestamp-based, not bar-count-based. Protects the holiday/session-gap
defect class found during Phase 2 and again during the folder migration.
"""

from __future__ import annotations

from invstid.simulation.horizon import DurationSinceFillHorizon
from invstid.simulation.spec import FillResult
from invstid.simulation.timeslice import slice_between, timestamp_values
from tests.simulation.helpers import bars, ts


def test_slice_between_excludes_bars_past_a_gap_by_timestamp_not_position():
    # bars at 10:00, 10:01, then a large internal gap, then 14:00, 14:01
    management = bars(
        [
            {"timestamp_utc": "2026-01-05 10:00:00", "open": 1, "high": 1, "low": 1, "close": 1},
            {"timestamp_utc": "2026-01-05 10:01:00", "open": 2, "high": 2, "low": 2, "close": 2},
            {"timestamp_utc": "2026-01-05 14:00:00", "open": 3, "high": 3, "low": 3, "close": 3},
            {"timestamp_utc": "2026-01-05 14:01:00", "open": 4, "high": 4, "low": 4, "close": 4},
        ]
    )
    mgmt_ts = timestamp_values(management)

    window = slice_between(
        management, mgmt_ts, ts("2026-01-05 10:00:00"), ts("2026-01-05 11:00:00"), end_inclusive=True
    )

    # only the two pre-gap bars -- not "the first 4 rows" or any other
    # position-based interpretation
    assert list(window["close"]) == [1.0, 2.0]


def test_duration_horizon_does_not_treat_a_post_deadline_gap_bar_as_in_window():
    horizon = DurationSinceFillHorizon(minutes=60, data_end_time=ts("2026-01-05 20:00:00"))
    fill = FillResult(filled=True, fill_time=ts("2026-01-05 10:00:00"), fill_price=100.0)

    management = bars(
        [
            {"timestamp_utc": "2026-01-05 10:00:00", "open": 100, "high": 100.1, "low": 99.9, "close": 100.0},
            {"timestamp_utc": "2026-01-05 10:01:00", "open": 100, "high": 100.1, "low": 99.9, "close": 100.5},
            # gap: the next available bar is at 14:00, long after the
            # 60-minute (11:00) horizon deadline
            {"timestamp_utc": "2026-01-05 14:00:00", "open": 200, "high": 200.1, "low": 199.9, "close": 200.0},
        ]
    )
    mgmt_ts = timestamp_values(management)
    scan_end = horizon.scan_end_time(fill)
    window = slice_between(management, mgmt_ts, fill.fill_time, scan_end, end_inclusive=horizon.scan_end_inclusive)

    exit_time, exit_price = horizon.resolve_timeout(None, None, fill, window, None)

    assert exit_time == ts("2026-01-05 10:01:00")  # the last bar actually inside the window
    assert exit_price == 100.5  # not the 14:00 bar's price
