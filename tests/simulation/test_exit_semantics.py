"""Behavioral contracts 10, 11 & 12: exit-timestamp convention stays
setup-specific, exit-condition precedence is deterministic, and same-bar
tie-break behavior remains explicit (never silently assumed).
"""

from __future__ import annotations

import pandas as pd

from invstid.simulation.runner import run
from invstid.simulation.spec import ScheduledInvalidation
from tests.simulation.helpers import (
    EMPTY_SIGNAL_DATA,
    bars,
    candidate,
    eligibility_of,
    favor_stop_tie_break,
    favor_target_tie_break,
    minimal_spec,
    ts,
    unresolved_tie_break,
)


def test_exit_timestamp_offset_is_setup_specific_not_a_hidden_default():
    c = candidate(detected_at="2026-01-05 10:00:00", metadata={"entry_price": 100.0})
    management = bars(
        [{"timestamp_utc": "2026-01-05 10:01:00", "open": 100.0, "high": 111.0, "low": 99.0, "close": 100.0}]
    )
    spec_offset_0 = minimal_spec(eligibility=eligibility_of(c), exit_timestamp_offset_minutes=0)
    spec_offset_1 = minimal_spec(eligibility=eligibility_of(c), exit_timestamp_offset_minutes=1)

    result_0 = run(EMPTY_SIGNAL_DATA, management, spec_offset_0, favor_stop_tie_break)
    result_1 = run(EMPTY_SIGNAL_DATA, management, spec_offset_1, favor_stop_tie_break)

    exit_0 = result_0.trades[0].exit_time
    exit_1 = result_1.trades[0].exit_time

    assert exit_0 == ts("2026-01-05 10:01:00")  # the bar's own timestamp, no offset
    assert exit_1 == ts("2026-01-05 10:02:00")  # bar timestamp + 1 minute (bar-close convention)
    assert exit_1 - exit_0 == pd.Timedelta(minutes=1)


def test_target_and_stop_take_precedence_over_invalidation_on_the_same_bar():
    c = candidate(detected_at="2026-01-05 10:00:00", metadata={"entry_price": 100.0})
    bar_time = ts("2026-01-05 10:01:00")
    # hits target (95) only, not stop (110)
    management = bars(
        [{"timestamp_utc": "2026-01-05 10:01:00", "open": 100.0, "high": 100.5, "low": 94.0, "close": 100.0}]
    )

    def invalidation_rule(cand, reference_frame, fill):
        # scheduled to trigger on the EXACT same bar that also resolves via target
        return ScheduledInvalidation(trigger_time=bar_time, exit_price=999.0)

    spec = minimal_spec(eligibility=eligibility_of(c), invalidation_rule=invalidation_rule)

    result = run(EMPTY_SIGNAL_DATA, management, spec, favor_stop_tie_break)

    assert len(result.trades) == 1
    assert result.trades[0].exit_reason == "TP"  # target/stop precedence wins over invalidation


def test_tie_break_policy_is_respected_in_both_directions_from_identical_data():
    c = candidate(detected_at="2026-01-05 10:00:00", metadata={"entry_price": 100.0})
    # both stop (110) and target (95) hit on the same bar
    management = bars(
        [{"timestamp_utc": "2026-01-05 10:01:00", "open": 100.0, "high": 111.0, "low": 94.0, "close": 100.0}]
    )
    spec = minimal_spec(eligibility=eligibility_of(c))

    result_stop = run(EMPTY_SIGNAL_DATA, management, spec, favor_stop_tie_break)
    result_target = run(EMPTY_SIGNAL_DATA, management, spec, favor_target_tie_break)
    result_unresolved = run(EMPTY_SIGNAL_DATA, management, spec, unresolved_tie_break)

    assert result_stop.trades[0].exit_reason == "SL"
    assert result_target.trades[0].exit_reason == "TP"
    assert result_unresolved.trades == []
    assert result_unresolved.skipped.get(c.event_id) == "INTRABAR_UNRESOLVED"
