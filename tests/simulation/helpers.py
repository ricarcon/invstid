"""Shared synthetic builders for the simulation-engine behavioral tests.

Kept intentionally small -- a handful of builder functions, not a
framework. Every helper here is generic (strategy-agnostic).
"""

from __future__ import annotations

import pandas as pd

from invstid.simulation.fills import ImmediateFill
from invstid.simulation.horizon import BarCountHorizon
from invstid.simulation.spec import (
    PRICE_TOUCH_EPSILON,
    CandidateEvent,
    ExecutionSpec,
    NoConcurrencyLimit,
    PreEntryWindow,
    TieBreakResult,
)
from invstid.simulation.stops_targets import fixed_points_above, fixed_points_below
from invstid.simulation.timeslice import slice_after

#: An empty signal-timeframe frame for tests whose spec supplies its own
#: fixed candidate list (eligibility ignores its `signal_data` argument)
#: and whose horizon policy does not need real signal-timeframe rows.
EMPTY_SIGNAL_DATA = pd.DataFrame(
    {"timestamp_utc": pd.Series(dtype="datetime64[ns, UTC]"), "close": pd.Series(dtype=float)}
)


def ts(value: str) -> pd.Timestamp:
    return pd.Timestamp(value, tz="UTC")


def bars(rows: list[dict]) -> pd.DataFrame:
    """rows: [{"timestamp_utc": "...", "open":.., "high":.., "low":.., "close":..}, ...]
    -> a sorted, positionally-indexed management-timeframe DataFrame."""
    df = pd.DataFrame(rows)
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    for col in ("open", "high", "low", "close"):
        df[col] = df[col].astype(float)
    return df.sort_values("timestamp_utc").reset_index(drop=True)


def flat_bars(start: str, end: str, price: float = 100.0, freq: str = "1min") -> pd.DataFrame:
    """A run of minute bars that never moves far enough to hit a
    fixed_points stop/target of +-a few points -- useful for isolating
    horizon/concurrency behavior from fill/exit-price behavior."""
    times = pd.date_range(ts(start), ts(end), freq=freq, tz="UTC")
    return bars(
        [
            {"timestamp_utc": t.isoformat(), "open": price, "high": price + 0.2, "low": price - 0.2, "close": price}
            for t in times
        ]
    )


def candidate(
    event_id: str = "C1",
    detected_at: str = "2026-01-05 10:00:00",
    detected_index: int = 0,
    classification: str | None = None,
    metadata: dict | None = None,
) -> CandidateEvent:
    return CandidateEvent(
        event_id=event_id,
        detected_at=ts(detected_at),
        detected_index=detected_index,
        classification=classification,
        metadata=metadata or {},
    )


def eligibility_of(*candidates: CandidateEvent):
    """A fixed-candidate-list eligibility callable -- tests supply their
    own pre-built CandidateEvents rather than deriving them from
    `signal_data`, which is ignored."""
    fixed = list(candidates)

    def _eligibility(signal_data):
        return fixed

    return _eligibility


def touch_window(entry_level_key: str = "entry_level", bar_minutes: int = 1, bar_count: int = 1) -> PreEntryWindow:
    """A generic one-window pre-entry gate: inspect the first `bar_count`
    management bars strictly after detection; invalidate if any of them
    touches the (reference-frame) entry level. Only the mechanism is
    exercised; no strategy threshold is hardcoded."""

    def bars_fn(cand, reference_frame, management_data, management_ts_values):
        return slice_after(management_data, management_ts_values, cand.detected_at, count=bar_count)

    def condition(bar, reference_frame):
        return float(bar["high"]) >= reference_frame.values[entry_level_key] - PRICE_TOUCH_EPSILON

    return PreEntryWindow(name="touch_window", bar_minutes=bar_minutes, bars_fn=bars_fn, condition=condition)


def favor_stop_tie_break(stop_price: float, target_price: float) -> TieBreakResult:
    return TieBreakResult(exit_reason="SL", exit_price=stop_price, ambiguous=True)


def favor_target_tie_break(stop_price: float, target_price: float) -> TieBreakResult:
    return TieBreakResult(exit_reason="TP", exit_price=target_price, ambiguous=True)


def unresolved_tie_break(stop_price: float, target_price: float):
    return None


def minimal_spec(**overrides) -> ExecutionSpec:
    """A tiny, fully-generic short-side ExecutionSpec: immediate fill at
    a fixed price, fixed-points stop/target, a generous bar-count
    horizon, no pre-entry windows, no concurrency limit. Override any
    field for a specific test -- this is a starting point, not a fixture
    every test must use unmodified."""
    defaults = dict(
        name="test_spec",
        family_id="TEST_FAMILY",
        exit_timestamp_offset_minutes=0,
        eligibility=eligibility_of(),
        reference_values=lambda cand, signal_data: dict(cand.metadata),
        pre_entry_windows=[],
        fill_model=ImmediateFill(
            time_fn=lambda cand, ref: cand.detected_at,
            price_fn=lambda cand, ref: cand.metadata.get("entry_price", 100.0),
        ),
        stop_rule=fixed_points_above(10.0),
        target_rule=fixed_points_below(5.0),
        horizon_policy=BarCountHorizon(bars=100, bar_minutes=1),
        concurrency_policy=NoConcurrencyLimit(),
    )
    defaults.update(overrides)
    return ExecutionSpec(**defaults)
