"""Behavioral contracts 8 & 9: one-at-a-time family concurrency blocks
only an actually-OPEN same-family position (never a merely-pending one),
and never touches an unrelated family.
"""

from __future__ import annotations

from invstid.simulation.expiration import DurationExpiration
from invstid.simulation.fills import ImmediateFill, RestingLimitFill
from invstid.simulation.horizon import DurationSinceFillHorizon
from invstid.simulation.runner import run
from invstid.simulation.spec import OneAtATimePerFamily
from tests.simulation.helpers import (
    EMPTY_SIGNAL_DATA,
    bars,
    candidate,
    eligibility_of,
    favor_stop_tie_break,
    flat_bars,
    minimal_spec,
    ts,
)


def test_pending_unfilled_candidates_do_not_block_each_other():
    # Neither candidate's resting entry level is ever touched -- both
    # remain unfilled/PENDING (never OPEN), so neither can occupy the
    # family slot and neither blocks the other.
    c1 = candidate(event_id="C1", detected_at="2026-01-05 10:00:00", metadata={"entry_level": 200.0})
    c2 = candidate(event_id="C2", detected_at="2026-01-05 10:05:00", metadata={"entry_level": 200.0})
    management = bars(
        [{"timestamp_utc": "2026-01-05 10:01:00", "open": 100.0, "high": 100.5, "low": 99.5, "close": 100.0}]
    )
    spec = minimal_spec(
        eligibility=eligibility_of(c1, c2),
        family_id="FAM",
        fill_model=RestingLimitFill(entry_level_key="entry_level"),
        expiration_policy=DurationExpiration(hours=1.0),
        concurrency_policy=OneAtATimePerFamily("FAM"),
    )

    result = run(EMPTY_SIGNAL_DATA, management, spec, favor_stop_tie_break)

    assert result.skipped.get("C1") != "CONCURRENCY_BLOCKED"
    assert result.skipped.get("C2") != "CONCURRENCY_BLOCKED"
    assert result.skipped.get("C1") == "EXPIRED_UNFILLED"
    assert result.skipped.get("C2") == "EXPIRED_UNFILLED"


def test_open_position_blocks_later_same_family_signal_until_it_closes():
    # C1 fills immediately (OPEN from 10:00) and holds until its 30-minute
    # horizon exit at 10:29 (last bar within the scan window).
    c1 = candidate(event_id="C1", detected_at="2026-01-05 10:00:00", metadata={"entry_price": 100.0})
    # C2 arrives while C1 is still open -> must be blocked.
    c2 = candidate(event_id="C2", detected_at="2026-01-05 10:05:00", metadata={"entry_price": 100.0})
    # C3 arrives after C1 has closed -> must be admitted.
    c3 = candidate(event_id="C3", detected_at="2026-01-05 10:30:00", metadata={"entry_price": 100.0})

    management = flat_bars("2026-01-05 10:01:00", "2026-01-05 10:29:00")

    spec = minimal_spec(
        eligibility=eligibility_of(c1, c2, c3),
        family_id="FAM",
        fill_model=ImmediateFill(
            time_fn=lambda cand, ref: cand.detected_at,
            price_fn=lambda cand, ref: cand.metadata["entry_price"],
        ),
        horizon_policy=DurationSinceFillHorizon(minutes=30, data_end_time=ts("2026-01-06 00:00:00")),
        concurrency_policy=OneAtATimePerFamily("FAM"),
    )

    result = run(EMPTY_SIGNAL_DATA, management, spec, favor_stop_tie_break)

    resolved_ids = {t.candidate_id for t in result.trades}
    assert resolved_ids == {"C1", "C3"}
    assert result.skipped.get("C2") == "CONCURRENCY_BLOCKED"  # blocked, and auditable -- not silently dropped


def test_different_family_not_blocked_by_unrelated_open_family_position():
    policy_b = OneAtATimePerFamily("FAMILY_B")
    family_open_until = {"FAMILY_A": ts("2026-01-05 12:00:00")}  # FAMILY_A has an open position until noon
    candidate_b = candidate(event_id="B1", detected_at="2026-01-05 10:00:00")

    assert policy_b.allow_new_signal(candidate_b, family_open_until) is True
