"""Behavioral contracts 4 & 5: pending-order expiration is anchored
correctly and stays a distinct concept from the open-trade horizon.
"""

from __future__ import annotations

from invstid.simulation.expiration import DurationExpiration
from invstid.simulation.fills import RestingLimitFill
from invstid.simulation.horizon import DurationSinceFillHorizon
from invstid.simulation.pre_entry import evaluate_pre_entry
from invstid.simulation.reference import build_reference_frame
from invstid.simulation.spec import FillResult
from invstid.simulation.timeslice import timestamp_values
from tests.simulation.helpers import bars, candidate, minimal_spec, touch_window, ts


def test_expiration_deadline_anchored_to_t0_and_not_shifted_by_activation_delay():
    c = candidate(detected_at="2026-01-05 10:00:00", metadata={"entry_level": 100.0})
    # window bar does not touch -> pre-entry passes, consuming 2 minutes
    # before the order may activate
    management = bars(
        [{"timestamp_utc": "2026-01-05 10:01:00", "open": 90.0, "high": 91.0, "low": 89.0, "close": 90.5}]
    )
    spec = minimal_spec(pre_entry_windows=[touch_window()], expiration_policy=DurationExpiration(hours=1.0))
    reference_frame = build_reference_frame(c, spec, signal_data=None)
    mgmt_ts = timestamp_values(management)

    _, activation_time = evaluate_pre_entry(c, reference_frame, spec, management, mgmt_ts)
    deadline = spec.expiration_policy.deadline(reference_frame)

    assert activation_time == ts("2026-01-05 10:02:00")  # window consumed 2 minutes
    assert deadline == ts("2026-01-05 11:00:00")  # still exactly t0 + 1h, unaffected by the delay


def test_touch_after_expiration_deadline_does_not_fill():
    c = candidate(detected_at="2026-01-05 10:00:00", metadata={"entry_level": 100.0})
    management = bars(
        [
            {"timestamp_utc": "2026-01-05 10:00:30", "open": 90.0, "high": 91.0, "low": 89.0, "close": 90.5},
            # the only touch of the level happens well after the 1-hour deadline
            {"timestamp_utc": "2026-01-05 11:30:00", "open": 99.0, "high": 100.5, "low": 98.0, "close": 100.0},
        ]
    )
    spec = minimal_spec(
        fill_model=RestingLimitFill(entry_level_key="entry_level"),
        expiration_policy=DurationExpiration(hours=1.0),
    )
    reference_frame = build_reference_frame(c, spec, signal_data=None)
    deadline = spec.expiration_policy.deadline(reference_frame)
    mgmt_ts = timestamp_values(management)

    fill = spec.fill_model.resolve(
        c,
        reference_frame,
        activation_time=c.detected_at,
        management_data=management,
        management_ts_values=mgmt_ts,
        expiration_deadline=deadline,
    )

    assert fill.filled is False


def test_horizon_scan_end_is_independent_of_the_expiration_deadline():
    expiration_policy = DurationExpiration(hours=0.5)  # 30-minute PENDING deadline
    horizon_policy = DurationSinceFillHorizon(minutes=60, data_end_time=ts("2026-01-06 00:00:00"))

    c = candidate(detected_at="2026-01-05 10:00:00")
    reference_frame = build_reference_frame(c, minimal_spec(), signal_data=None)
    deadline = expiration_policy.deadline(reference_frame)  # 10:30

    # the order fills before the deadline (25 minutes after t0)
    fill = FillResult(filled=True, fill_time=ts("2026-01-05 10:25:00"), fill_price=100.0)
    scan_end = horizon_policy.scan_end_time(fill)  # 10:25 + 60 min = 11:25

    assert deadline == ts("2026-01-05 10:30:00")
    assert scan_end == ts("2026-01-05 11:25:00")
    # the OPEN trade's own monitoring window legitimately extends past the
    # (now-irrelevant, already-filled) PENDING-order expiration boundary --
    # the two concepts do not share or clip each other's clock.
    assert scan_end > deadline
