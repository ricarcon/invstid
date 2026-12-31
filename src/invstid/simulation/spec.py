"""Strategy-agnostic execution-engine data types and the ExecutionSpec contract.

This module defines only *types* and small factory helpers -- no strategy's
concrete thresholds, timeframes, or rule values live here. A strategy
implements ExecutionSpec by composing these types with its own concrete
callables; the engine (runner.py) only ever depends on this contract,
never on a concrete strategy.

Lifecycle this contract supports (a setup may use any subset of it):

    DETECTED -> PRE_ENTRY_VALIDATION (0..n windows) -> INVALIDATED | PENDING
             -> FILLED | EXPIRED
             -> OPEN
             -> CLOSED (TARGET | STOP | invalidation-in-trade | TIME)

A strategy with no pre-entry windows and an always-fills fill model
(e.g. entry at the signal bar's close) collapses straight through
PRE_ENTRY_VALIDATION and PENDING without those phases having any
observable effect; a strategy with a pre-entry invalidation window and a
resting-limit fill model uses the same contract.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol

import numpy as np
import pandas as pd


class Direction(str, Enum):
    LONG = "LONG"
    SHORT = "SHORT"

    @property
    def sign(self) -> int:
        return 1 if self is Direction.LONG else -1


class GapFillPolicy(str, Enum):
    FIRST_ELIGIBLE_OPEN = "first_eligible_open"  # default
    EVERY_OPEN = "every_open"
    LIMIT_PRICE = "limit_price"


class FillType(str, Enum):
    UNKNOWN = "unknown"
    AT_TIME = "at_time"  # supplied immediate fill at an observable boundary
    OPEN = "open"
    INTRABAR_LIMIT = "intrabar_limit"


class PendingDisposition(str, Enum):
    CANCELLED = "CANCELLED"
    INVALIDATED = "INVALIDATED"
    EXPIRED = "EXPIRED_UNFILLED"
    AMBIGUOUS = "PENDING_AMBIGUOUS"
    REJECTED = "FILL_REJECTED"
    UNRESOLVED = "PENDING_UNRESOLVED"


class PendingEndPolicy(str, Enum):
    LEGACY_EXPIRE = "legacy_expire_at_scan_end"
    REQUIRE_BOUNDARY = "censor_without_observed_expiration"


class BarrierSide(str, Enum):
    FAVORABLE = "favorable"
    ADVERSE = "adverse"


class ObservationPhase(str, Enum):
    OPEN = "open"
    CLOSE = "close"


class AmbiguityPolicy(str, Enum):
    EXCLUDE = "exclude"
    CONSERVATIVE_STOP = "conservative_stop"
    CALLER_TIE_BREAK = "caller_tie_break"
    FEASIBLE_LOWER = "feasible_lower"
    FEASIBLE_UPPER = "feasible_upper"


class ExitPricePolicy(str, Enum):
    THRESHOLD = "threshold"
    OPEN = "open"


@dataclass(frozen=True)
class ExecutionPolicy:
    """Range-based defaults are stable; evidence mode is an explicit opt-in."""

    chronology: str = "legacy_range"
    ambiguity: AmbiguityPolicy = AmbiguityPolicy.CALLER_TIE_BREAK
    gap_exit_price: ExitPricePolicy = ExitPricePolicy.THRESHOLD
    allow_close_proof: bool = False
    validate_geometry: bool = False

    @classmethod
    def ohlc_evidence(
        cls,
        *,
        gap_exit_price: ExitPricePolicy,
        ambiguity: AmbiguityPolicy = AmbiguityPolicy.EXCLUDE,
        allow_close_proof: bool = False,
    ) -> ExecutionPolicy:
        return cls("ohlc_evidence", ambiguity, gap_exit_price, allow_close_proof, True)

    def __post_init__(self):
        if self.chronology not in ("legacy_range", "ohlc_evidence"):
            raise ValueError("Unknown chronology policy")
        object.__setattr__(self, "ambiguity", AmbiguityPolicy(self.ambiguity))
        object.__setattr__(self, "gap_exit_price", ExitPricePolicy(self.gap_exit_price))


# --------------------------------------------------------------------------
# Candidate detection
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class CandidateEvent:
    """One DETECTED candidate produced by a setup's eligibility logic."""

    event_id: str
    detected_at: pd.Timestamp
    detected_index: int
    classification: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    direction: Direction = Direction.SHORT


# --------------------------------------------------------------------------
# Reference frame -- values frozen once at DETECTED, never recomputed later
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ReferenceFrame:
    t0_time: pd.Timestamp
    values: dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------------------
# Pre-entry validation windows
# --------------------------------------------------------------------------


class PreEntryOutcome:
    """The two outcomes a pre-entry window can produce."""

    PASS = "PASS"
    INVALIDATE = "INVALIDATE"


#: Generic numerical tolerance for "did price touch this level" comparisons.
#: A floating-point precision constant, not a strategy threshold.
PRICE_TOUCH_EPSILON = 1e-9


@dataclass(frozen=True)
class PreEntryWindow:
    """A single pre-entry gate evaluated in the DETECTED -> PENDING gap.

    `bars_fn` returns the bars to inspect (already sliced to this
    window's resolution/count by the strategy, since only the strategy knows
    which lower-timeframe series applies -- it receives the full
    management-timeframe data and slices it itself). `condition` returns
    True if the window's adverse condition fired. The engine only knows
    how to walk what `bars_fn` gives it and apply `condition`; it has no
    built-in notion of "1 minute" or "touched a price level".

    `bar_minutes` is the duration each returned bar represents, needed
    only so the engine can compute when the window's observation period
    ends (activation_time = last inspected bar's time + bar_minutes) --
    the engine never hardcodes this duration itself.
    """

    name: str
    bar_minutes: int
    bars_fn: Callable[[CandidateEvent, ReferenceFrame, pd.DataFrame, np.ndarray], pd.DataFrame]
    condition: Callable[[pd.Series, ReferenceFrame], bool]
    outcome_on_condition: str = PreEntryOutcome.INVALIDATE


# --------------------------------------------------------------------------
# Fill model
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class FillResult:
    filled: bool
    fill_time: pd.Timestamp | None = None
    fill_price: float | None = None
    fill_type: FillType = FillType.UNKNOWN
    planned_entry: float | None = None
    disposition: PendingDisposition | None = None
    reason: str | None = None
    observation_time: pd.Timestamp | None = None
    ambiguity: str | None = None
    competing_rules: tuple[str, ...] = ()
    policy_id: str | None = None


@dataclass(frozen=True)
class PendingBarrier:
    """Adapter supplies a frozen price; the engine owns threshold ordering.

    Open-only adverse barriers can cancel a gap without canceling an entry
    that must precede a later intrabar crossing of that barrier.
    """

    name: str
    price: Callable[[CandidateEvent, ReferenceFrame], float]
    side: BarrierSide
    disposition: PendingDisposition = PendingDisposition.CANCELLED
    open_only: bool = False

    def __post_init__(self):
        object.__setattr__(self, "side", BarrierSide(self.side))
        object.__setattr__(self, "disposition", PendingDisposition(self.disposition))
        if self.disposition not in (PendingDisposition.CANCELLED, PendingDisposition.INVALIDATED):
            raise ValueError("A pending barrier must cancel or invalidate")


@dataclass(frozen=True)
class PendingCondition:
    """OPEN receives time/open only. CLOSE runs only if no fill occurred."""

    name: str
    condition: Callable[[pd.Series, ReferenceFrame], bool]
    phase: ObservationPhase
    disposition: PendingDisposition = PendingDisposition.CANCELLED

    def __post_init__(self):
        object.__setattr__(self, "phase", ObservationPhase(self.phase))
        object.__setattr__(self, "disposition", PendingDisposition(self.disposition))
        if self.disposition not in (PendingDisposition.CANCELLED, PendingDisposition.INVALIDATED):
            raise ValueError("A pending condition must cancel or invalidate")


@dataclass(frozen=True)
class FillValidationContext:
    """Strategy eligibility evidence, not permission to select a fill or exit.

    prior_bars are completed before the proposed fill bar. For an intrabar
    limit the open precedes entry but its extrema have unknown timing. For
    an opening fill the entire remaining bar is post-entry. Validators may
    accept, permanently reject, or mark eligibility ambiguous only.
    """

    candidate: CandidateEvent
    reference_frame: ReferenceFrame
    prior_bars: pd.DataFrame
    fill_bar: pd.Series
    proposed_fill: FillResult


@dataclass(frozen=True)
class AdmissionDecision:
    accepted: bool
    reason: str
    ambiguous: bool = False


@dataclass(frozen=True)
class PlannedGeometry:
    entry: float
    stop: float
    target: float | None = None


class FillModel(Protocol):
    def resolve(
        self,
        candidate: CandidateEvent,
        reference_frame: ReferenceFrame,
        activation_time: pd.Timestamp,
        management_data: pd.DataFrame,
        management_ts_values: np.ndarray,
        expiration_deadline: pd.Timestamp | None,
    ) -> FillResult: ...


# --------------------------------------------------------------------------
# Expiration (PENDING order timeout) vs. horizon (OPEN trade timeout)
#
# These are kept as two distinct concepts, not merged: PENDING expiration
# governs an unfilled resting order (irrelevant for a strategy whose
# fill_model never rests, such as an immediate fill), while horizon governs
# how long an already-OPEN trade is held before a mark-to-market time exit.
# --------------------------------------------------------------------------


class ExpirationPolicy(Protocol):
    def deadline(self, reference_frame: ReferenceFrame) -> pd.Timestamp | None:
        """Absolute timestamp after which an unfilled resting order
        expires, or None if this strategy's fill model never rests (so no
        deadline is meaningful)."""
        ...


@dataclass(frozen=True)
class NeverExpires:
    """No PENDING-order expiration (e.g. for an immediate fill model)."""

    def deadline(self, reference_frame: ReferenceFrame) -> pd.Timestamp | None:
        return None


class HorizonPolicy(Protocol):
    #: Whether scan_end_time() is inclusive. Policies differ (a bar-count
    #: horizon is exclusive, a duration-since-fill horizon inclusive), so
    #: the engine asks each policy rather than assuming one convention.
    scan_end_inclusive: bool

    def scan_end_time(self, fill: FillResult) -> pd.Timestamp:
        """Upper bound of the management-bar scan window used to resolve
        target/stop/invalidation after fill (inclusive or exclusive per
        `scan_end_inclusive`)."""
        ...

    def resolve_timeout(
        self,
        candidate: CandidateEvent,
        reference_frame: ReferenceFrame,
        fill: FillResult,
        management_window: pd.DataFrame,
        signal_data: pd.DataFrame,
    ) -> tuple[pd.Timestamp, float] | None:
        """(exit_time, exit_price) for a mark-to-market timeout when
        neither target nor stop was reached within the scan window, or
        None if no valid timeout point exists (in which case the trade
        is skipped as INCOMPLETE_DATA_BOUNDARY and excluded from resolved
        statistics).

        Implementations use whichever of `management_window` (the same
        bars already scanned for target/stop) or `signal_data` +
        `candidate.detected_index` fits their strategy. Both parameters are always provided so
        the engine's call site never needs to know which a given policy
        needs."""
        ...


# --------------------------------------------------------------------------
# In-trade invalidation -- a precomputed, scheduled event, not a per-bar
# predicate: the condition is evaluated once, at fill time, from
# already-available signal-timeframe data, and produces at most one fixed
# trigger time.
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ScheduledInvalidation:
    trigger_time: pd.Timestamp | None
    exit_price: float | None


NO_INVALIDATION = ScheduledInvalidation(trigger_time=None, exit_price=None)

InvalidationRule = Callable[[CandidateEvent, ReferenceFrame, FillResult], ScheduledInvalidation]


# --------------------------------------------------------------------------
# Concurrency. `family_open_until` is the engine's running record of, for
# each family_id, the exit time of that family's currently open position
# (absent/None if nothing is open) -- maintained by the runner as it
# processes candidates in chronological order. A policy only ever reads
# it; only the runner updates it, after a trade actually resolves.
# --------------------------------------------------------------------------


class ConcurrencyPolicy(Protocol):
    def allow_new_signal(self, candidate: CandidateEvent, family_open_until: dict[str, pd.Timestamp]) -> bool: ...


@dataclass(frozen=True)
class NoConcurrencyLimit:
    def allow_new_signal(self, candidate: CandidateEvent, family_open_until: dict[str, pd.Timestamp]) -> bool:
        return True


@dataclass(frozen=True)
class OneAtATimePerFamily:
    """Skip a new candidate while its family already has an open position
    (fill_time <= candidate.detected_at < exit_time of that position)."""

    family_id: str

    def allow_new_signal(self, candidate: CandidateEvent, family_open_until: dict[str, pd.Timestamp]) -> bool:
        open_until = family_open_until.get(self.family_id)
        return open_until is None or candidate.detected_at >= open_until


# --------------------------------------------------------------------------
# Same-bar stop/target tie-break (a run-level policy, not a per-candidate
# concept; running a population once per tie-break policy brackets the
# effect of same-bar ambiguity)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class TieBreakResult:
    exit_reason: str
    exit_price: float
    ambiguous: bool


#: (stop_price, target_price) -> result, or None to mean "same-bar
#: collision is unresolved and excluded from trade accounting entirely"
TieBreakPolicy = Callable[[float, float], TieBreakResult | None]


# --------------------------------------------------------------------------
# The strategy contract
# --------------------------------------------------------------------------


@dataclass
class ExecutionSpec:
    name: str
    family_id: str

    #: How many minutes after a management bar's own (open/start)
    #: timestamp a resolution occurring on that bar is reported as
    #: occurring: the management bar duration reports "at bar close",
    #: 0 reports the bar's own timestamp. Not a hidden default -- every
    #: strategy must set this explicitly, since guessing wrong silently
    #: shifts every exit timestamp by a fixed amount.
    exit_timestamp_offset_minutes: int

    eligibility: Callable[[pd.DataFrame], list[CandidateEvent]]
    reference_values: Callable[[CandidateEvent, pd.DataFrame], dict[str, Any]]

    pre_entry_windows: list[PreEntryWindow]

    fill_model: FillModel
    stop_rule: Callable[[float, ReferenceFrame], float]
    target_rule: Callable[[float, ReferenceFrame], float]
    horizon_policy: HorizonPolicy | None
    invalidation_rule: InvalidationRule | None = None
    expiration_policy: ExpirationPolicy = field(default_factory=NeverExpires)
    concurrency_policy: ConcurrencyPolicy = field(default_factory=NoConcurrencyLimit)
    execution_policy: ExecutionPolicy = field(default_factory=ExecutionPolicy)
    planned_geometry: Callable[[CandidateEvent, ReferenceFrame], PlannedGeometry] | None = None
    horizon_rule: Callable[[CandidateEvent, ReferenceFrame, FillResult], HorizonPolicy] | None = None
