"""A compact way to turn a per-bar signal into an :class:`ExecutionSpec`.

:class:`SignalStrategy` covers the common research case: a function marks
bars where a long (+1) or short (-1) position should be opened at that bar's
close, with a stop a given distance away, a target a multiple of that risk,
and a time exit after a fixed number of bars. It builds an ordinary
:class:`~invstid.simulation.spec.ExecutionSpec`, so everything the engine
records (dispositions, ambiguity, R) applies unchanged. Strategies that need
resting limit orders, pre-entry windows or invalidation rules can build an
``ExecutionSpec`` directly; see ``docs/simulation/strategies.md``.

Timing contract
---------------
The signal for bar ``i`` may use any information up to and including bar
``i``'s close. The position is filled at that close, timestamped at the end
of bar ``i``. Stops and targets are evaluated from bar ``i + 1`` onward, and
the time exit settles at the close of bar ``i + hold_bars``. Nothing at or
before the fill can resolve the trade, so a signal cannot see its own outcome.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from invstid._validation import TIMESTAMP_COLUMN, prepare_ohlcv
from invstid.simulation.fills import ImmediateFill
from invstid.simulation.horizon import BarCountHorizon
from invstid.simulation.runner import RunResult, run
from invstid.simulation.spec import (
    AmbiguityPolicy,
    CandidateEvent,
    Direction,
    ExecutionPolicy,
    ExecutionSpec,
    ExitPricePolicy,
    NoConcurrencyLimit,
    OneAtATimePerFamily,
    ReferenceFrame,
    TieBreakPolicy,
    TieBreakResult,
)
from invstid.simulation.stops_targets import risk_multiple_target

__all__ = ["SignalStrategy", "conservative_stop_tie_break", "optimistic_target_tie_break"]


def conservative_stop_tie_break(stop_price: float, target_price: float) -> TieBreakResult:
    """Resolve a same-bar stop/target collision as a stop (pessimistic bound)."""
    return TieBreakResult(exit_reason="SL", exit_price=stop_price, ambiguous=True)


def optimistic_target_tie_break(stop_price: float, target_price: float) -> TieBreakResult:
    """Resolve a same-bar stop/target collision as a target (optimistic bound)."""
    return TieBreakResult(exit_reason="TP", exit_price=target_price, ambiguous=True)


def _default_policy() -> ExecutionPolicy:
    return ExecutionPolicy.ohlc_evidence(
        gap_exit_price=ExitPricePolicy.OPEN, ambiguity=AmbiguityPolicy.CONSERVATIVE_STOP
    )


def _infer_bar_minutes(timestamps: pd.Series) -> int:
    diffs = timestamps.diff().dropna()
    if diffs.empty:
        raise ValueError("At least two bars are needed to infer bar_minutes")
    minutes = diffs.median() / pd.Timedelta(minutes=1)
    if minutes <= 0 or not float(minutes).is_integer():
        raise ValueError("Could not infer a whole-minute bar duration; pass bar_minutes explicitly")
    return int(minutes)


def _stop_rule(fill_price: float, reference: ReferenceFrame) -> float:
    return fill_price - reference.values["direction_sign"] * reference.values["stop_distance"]


@dataclass(frozen=True)
class HeldBarsHorizon(BarCountHorizon):
    """A :class:`BarCountHorizon` whose stop and target scan ends at the close of the timeout bar.

    ``BarCountHorizon`` scans a wall-clock window of ``bars * bar_minutes``
    after the fill. When the held bars span a session or weekend gap, that
    window ends before the timeout bar, and bars inside the holding period
    would not be checked. This horizon covers exactly the held bars. Without
    a gap the two windows are identical.
    """

    scan_end: pd.Timestamp | None = None

    def scan_end_time(self, fill) -> pd.Timestamp:
        return self.scan_end if self.scan_end is not None else super().scan_end_time(fill)


@dataclass(frozen=True)
class SignalStrategy:
    """A bar-close signal with a fixed-distance stop, an R-multiple target and a time exit.

    Parameters
    ----------
    name:
        Identifier used in candidate IDs and execution records.
    signal:
        ``signal(bars) -> Series`` aligned with ``bars``: +1 to go long at that
        bar's close, -1 to go short, 0 or NaN for no signal. It receives the
        prepared bars (UTC ``timestamp_utc``, sorted, positional index).
    stop_distance:
        Distance from the fill to the stop in price points: a positive number,
        or a callable returning a per-bar Series (for example a multiple of an
        ATR computed from data up to that bar). Bars whose distance is missing
        or not positive produce no candidate.
    target_r:
        Target distance as a multiple of the initial risk (positive).
    hold_bars:
        Bars after the fill before a time exit at that bar's close.
    bar_minutes:
        Bar duration; inferred from the median timestamp spacing when omitted.
    one_position_at_a_time:
        Block new candidates while a position from this strategy is open.
    edge_triggered:
        Open a candidate only when the signal changes to a non-zero value,
        rather than on every bar where it is non-zero.
    execution_policy:
        Exit chronology. Defaults to OHLC-evidence mode with conservative
        resolution of unorderable same-bar outcomes and opening-gap exits at
        the observed open.
    """

    name: str
    signal: Callable[[pd.DataFrame], pd.Series]
    stop_distance: float | Callable[[pd.DataFrame], pd.Series]
    target_r: float = 2.0
    hold_bars: int = 12
    bar_minutes: int | None = None
    one_position_at_a_time: bool = True
    edge_triggered: bool = True
    execution_policy: ExecutionPolicy = field(default_factory=_default_policy)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("name must be a non-empty string")
        if not callable(self.signal):
            raise TypeError("signal must be callable")
        if not callable(self.stop_distance):
            d = self.stop_distance
            if isinstance(d, bool) or not isinstance(d, (int, float)) or not math.isfinite(d) or d <= 0:
                raise ValueError("stop_distance must be a positive number or a callable")
        if isinstance(self.target_r, bool) or not math.isfinite(self.target_r) or self.target_r <= 0:
            raise ValueError("target_r must be finite and positive")
        if isinstance(self.hold_bars, bool) or not isinstance(self.hold_bars, int) or self.hold_bars < 1:
            raise ValueError("hold_bars must be a positive integer")
        if self.bar_minutes is not None and (
            isinstance(self.bar_minutes, bool) or not isinstance(self.bar_minutes, int) or self.bar_minutes < 1
        ):
            raise ValueError("bar_minutes must be a positive integer")

    # ------------------------------------------------------------------
    def prepare(self, bars: pd.DataFrame) -> pd.DataFrame:
        """Validate and normalise bars exactly as :meth:`run` does."""
        return prepare_ohlcv(bars, ["open", "high", "low", "close"])

    def candidates(self, bars: pd.DataFrame) -> list[CandidateEvent]:
        """Candidates implied by the signal on already-prepared ``bars``."""
        raw = self.signal(bars)
        values = pd.Series(raw, index=bars.index) if not isinstance(raw, pd.Series) else raw
        if len(values) != len(bars):
            raise ValueError("signal must return one value per bar")
        sig = np.sign(pd.to_numeric(values, errors="coerce").to_numpy(dtype=float))
        sig = np.where(np.isfinite(sig), sig, 0.0)
        if callable(self.stop_distance):
            dist = pd.to_numeric(pd.Series(self.stop_distance(bars)), errors="coerce").to_numpy(dtype=float)
            if len(dist) != len(bars):
                raise ValueError("stop_distance must return one value per bar")
        else:
            dist = np.full(len(bars), float(self.stop_distance))
        minutes = self.bar_minutes or _infer_bar_minutes(bars[TIMESTAMP_COLUMN])
        close_offset = pd.Timedelta(minutes=minutes)
        times = bars[TIMESTAMP_COLUMN]
        out: list[CandidateEvent] = []
        previous = 0.0
        for i, s in enumerate(sig):
            fire = s != 0 and (not self.edge_triggered or s != previous)
            previous = s
            if not fire or i + 1 >= len(bars):
                continue
            d = dist[i]
            if not (np.isfinite(d) and d > 0):
                continue
            out.append(
                CandidateEvent(
                    event_id=f"{self.name}-{i}",
                    detected_at=times.iloc[i] + close_offset,
                    detected_index=i,
                    direction=Direction.LONG if s > 0 else Direction.SHORT,
                    metadata={"signal_bar": i, "stop_distance": float(d)},
                )
            )
        return out

    def to_spec(self, bars: pd.DataFrame) -> ExecutionSpec:
        """Build the ExecutionSpec for already-prepared ``bars``."""
        minutes = self.bar_minutes or _infer_bar_minutes(bars[TIMESTAMP_COLUMN])
        found = self.candidates(bars)
        closes = bars["close"].to_numpy(dtype=float)
        bar_closes = bars[TIMESTAMP_COLUMN] + pd.Timedelta(minutes=minutes)

        def horizon_rule(candidate: CandidateEvent, reference: ReferenceFrame, fill) -> HeldBarsHorizon:
            timeout_bar = min(candidate.detected_index + self.hold_bars, len(bars) - 1)
            return HeldBarsHorizon(bars=self.hold_bars, bar_minutes=minutes, scan_end=bar_closes.iloc[timeout_bar])

        def reference_values(candidate: CandidateEvent, signal_data: pd.DataFrame) -> dict:
            return {
                "entry_price": float(closes[candidate.detected_index]),
                "stop_distance": candidate.metadata["stop_distance"],
                "direction_sign": Direction(candidate.direction).sign,
            }

        return ExecutionSpec(
            name=self.name,
            family_id=self.name,
            exit_timestamp_offset_minutes=minutes,
            eligibility=lambda signal_data: found,
            reference_values=reference_values,
            pre_entry_windows=[],
            fill_model=ImmediateFill(
                time_fn=lambda candidate, reference: candidate.detected_at,
                price_fn=lambda candidate, reference: reference.values["entry_price"],
            ),
            stop_rule=_stop_rule,
            target_rule=risk_multiple_target(_stop_rule, self.target_r),
            horizon_policy=BarCountHorizon(bars=self.hold_bars, bar_minutes=minutes),
            horizon_rule=horizon_rule,
            concurrency_policy=OneAtATimePerFamily(self.name) if self.one_position_at_a_time else NoConcurrencyLimit(),
            execution_policy=self.execution_policy,
        )

    def run(self, bars: pd.DataFrame, tie_break: TieBreakPolicy = conservative_stop_tie_break) -> RunResult:
        """Simulate the strategy on ``bars`` (used as both signal and management data)."""
        prepared = self.prepare(bars)
        return run(prepared, prepared, self.to_spec(prepared), tie_break)
