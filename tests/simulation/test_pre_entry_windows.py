"""Behavioral contracts 1 & 2: pre-entry validation-window semantics.

Protects the generic early-touch window mechanism without hardcoding any
strategy's thresholds or timeframes.
"""

from __future__ import annotations

from invstid.simulation.fills import RestingLimitFill
from invstid.simulation.horizon import DurationSinceFillHorizon
from invstid.simulation.runner import run
from tests.simulation.helpers import (
    EMPTY_SIGNAL_DATA,
    bars,
    candidate,
    eligibility_of,
    favor_stop_tie_break,
    minimal_spec,
    touch_window,
    ts,
)


def test_pre_entry_touch_permanently_invalidates_and_never_resurrects():
    c = candidate(detected_at="2026-01-05 10:00:00", metadata={"entry_level": 100.0})
    management = bars(
        [
            # first bar after t0: touches the entry level -> INVALIDATE
            {"timestamp_utc": "2026-01-05 10:01:00", "open": 99.0, "high": 100.5, "low": 98.5, "close": 99.5},
            # price returns to the same level later -- must NOT resurrect the setup
            {"timestamp_utc": "2026-01-05 10:30:00", "open": 99.0, "high": 101.0, "low": 98.0, "close": 100.5},
            {"timestamp_utc": "2026-01-05 11:00:00", "open": 100.0, "high": 102.0, "low": 99.0, "close": 101.0},
        ]
    )
    spec = minimal_spec(
        eligibility=eligibility_of(c),
        pre_entry_windows=[touch_window()],
        fill_model=RestingLimitFill(entry_level_key="entry_level"),
        horizon_policy=DurationSinceFillHorizon(minutes=600, data_end_time=ts("2026-01-06 00:00:00")),
    )

    result = run(EMPTY_SIGNAL_DATA, management, spec, favor_stop_tie_break)

    assert result.skipped.get(c.event_id) == "PRE_ENTRY_INVALIDATED"
    assert result.trades == []
    assert c.event_id not in result.filled_event_ids


def test_pre_entry_survives_then_fills_only_after_window_completes():
    c = candidate(detected_at="2026-01-05 10:00:00", metadata={"entry_level": 100.0})
    management = bars(
        [
            # t0 itself touches the level -- must be irrelevant: the window
            # inspects the bar strictly AFTER t0, and fill-scanning starts
            # only at activation_time (after the window), never at t0.
            {"timestamp_utc": "2026-01-05 10:00:00", "open": 99.0, "high": 105.0, "low": 98.0, "close": 99.0},
            # window-inspected bar: stays below the level -> window PASSES
            {"timestamp_utc": "2026-01-05 10:01:00", "open": 99.0, "high": 99.5, "low": 98.5, "close": 99.2},
            # activation_time = 10:01 + 1 minute = 10:02 -- first bar eligible to fill
            {"timestamp_utc": "2026-01-05 10:02:00", "open": 99.0, "high": 100.2, "low": 98.5, "close": 99.8},
        ]
    )
    spec = minimal_spec(
        eligibility=eligibility_of(c),
        pre_entry_windows=[touch_window()],
        fill_model=RestingLimitFill(entry_level_key="entry_level"),
        horizon_policy=DurationSinceFillHorizon(minutes=600, data_end_time=ts("2026-01-06 00:00:00")),
    )

    result = run(EMPTY_SIGNAL_DATA, management, spec, favor_stop_tie_break)

    assert c.event_id not in result.skipped
    assert c.event_id in result.filled_event_ids
    assert len(result.trades) == 1
    trade = result.trades[0]
    assert trade.entry_time == ts("2026-01-05 10:02:00")  # not the earlier 10:00 touch
    assert trade.entry_price == 100.0  # resting-limit fill at the level itself, not gapped
