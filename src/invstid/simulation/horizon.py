"""OPEN-trade horizon (time-based mark-to-market exit) policies.

Distinct from expiration.py: expiration governs an unfilled *resting
order* (PENDING state); horizon governs how long an already-*filled*
trade (OPEN state) is held before a time exit if neither target nor stop
was reached.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import pandas as pd

from invstid.simulation.spec import CandidateEvent, FillResult, ReferenceFrame


@dataclass(frozen=True)
class BoundaryHorizon:
    """Adapter-supplied observation end and designated terminal close.

    Scans bars with open < boundary. A supplied price is explicitly known
    to belong to the boundary. Otherwise the last observed bar must close
    exactly there; a missing terminal candle is unresolved, not imputed.
    Use ExecutionSpec.horizon_rule to bind a different boundary per event.
    """

    boundary: pd.Timestamp
    settlement_price: float | None = None
    management_bar_minutes: int = 1
    scan_end_inclusive: bool = field(default=False, init=False)
    exit_reason: str = field(default="TERMINAL", init=False)

    def __post_init__(self):
        if pd.isna(self.boundary) or self.management_bar_minutes <= 0:
            raise ValueError("A valid boundary and positive bar duration are required")
        if self.settlement_price is not None and not math.isfinite(self.settlement_price):
            raise ValueError("Terminal reference price must be finite")

    @property
    def settlement_reason(self):
        return "terminal_reference_price" if self.settlement_price is not None else "terminal_bar_close"

    def scan_end_time(self, fill: FillResult) -> pd.Timestamp:
        return self.boundary

    def resolve_timeout(self, candidate, reference_frame, fill, management_window, signal_data):
        if self.boundary < fill.fill_time:
            return None
        if self.settlement_price is not None:
            return self.boundary, self.settlement_price
        if management_window.empty:
            return None
        bar = management_window.iloc[-1]
        if bar["timestamp_utc"] + pd.Timedelta(minutes=self.management_bar_minutes) != self.boundary:
            return None
        return self.boundary, float(bar["close"])


@dataclass(frozen=True)
class BarCountHorizon:
    """A fixed number of signal-timeframe bars held before a time exit.
    The timeout bar is `candidate.detected_index + bars` on the
    signal-timeframe frame, independent of the management-timeframe
    window used for TP/SL/invalidation checks."""

    bars: int
    bar_minutes: int
    scan_end_inclusive: bool = False

    def scan_end_time(self, fill: FillResult) -> pd.Timestamp:
        return fill.fill_time + pd.Timedelta(minutes=self.bars * self.bar_minutes)

    def resolve_timeout(
        self,
        candidate: CandidateEvent,
        reference_frame: ReferenceFrame,
        fill: FillResult,
        management_window: pd.DataFrame,
        signal_data: pd.DataFrame,
    ) -> tuple[pd.Timestamp, float] | None:
        exit_index = candidate.detected_index + self.bars
        if exit_index >= len(signal_data):
            return None
        exit_price = float(signal_data.at[exit_index, "close"])
        exit_time = signal_data.at[exit_index, "timestamp_utc"] + pd.Timedelta(minutes=self.bar_minutes)
        return exit_time, exit_price


@dataclass(frozen=True)
class DurationSinceFillHorizon:
    """A fixed wall-clock duration after fill, held before a
    mark-to-market time exit.

    Three cases:
      - If the nominal boundary (fill_time + minutes) falls beyond the
        *entire dataset's* last available timestamp, no timeout can be
        resolved and the trade is excluded (INCOMPLETE_DATA_BOUNDARY).
        This is a global check, not a "did this particular window reach
        the boundary" check -- a local data gap (e.g. an overnight
        session break) inside the window is NOT a data-boundary
        exclusion; it just means fewer bars are available to exit on.
      - If zero management bars fall between fill and the boundary (a
        gap swallows the entire window), the trade exits flat at the
        fill price, timestamped at the nominal boundary itself
        (COMPLETE_ZERO_OBSERVATIONS_GAP).
      - Otherwise, the trade exits at the close of the last available
        bar at or before the boundary -- whatever bar that actually is,
        which may be earlier than the nominal boundary if there's a gap.
    """

    minutes: int
    data_end_time: pd.Timestamp
    scan_end_inclusive: bool = True

    def scan_end_time(self, fill: FillResult) -> pd.Timestamp:
        return fill.fill_time + pd.Timedelta(minutes=self.minutes)

    def resolve_timeout(
        self,
        candidate: CandidateEvent,
        reference_frame: ReferenceFrame,
        fill: FillResult,
        management_window: pd.DataFrame,
        signal_data: pd.DataFrame,
    ) -> tuple[pd.Timestamp, float] | None:
        scan_end = self.scan_end_time(fill)
        if scan_end > self.data_end_time:
            return None
        if management_window.empty:
            return scan_end, fill.fill_price
        last_bar = management_window.iloc[-1]
        return last_bar["timestamp_utc"], float(last_bar["close"])
