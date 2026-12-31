"""Event-driven trade simulation with explicit execution semantics.

A strategy describes *what* to trade by implementing
:class:`~invstid.simulation.spec.ExecutionSpec`: which bars produce
candidates, the frozen reference values each candidate carries, optional
pre-entry windows, a fill model, stop/target/horizon/expiration rules and a
concurrency policy. :func:`run` owns *how* those candidates are executed
against OHLC bars: activation, resting-order traversal, fills, stop/target
chronology, ambiguity, terminal boundaries and per-candidate accounting.

The engine never looks ahead: every decision is made from bars that have
been observed by the time it applies, and outcomes that OHLC data cannot
order (for example a stop and a target inside one bar) are reported as
ambiguous or resolved only by an explicit, recorded policy.

See ``docs/simulation/`` for the execution contract and a tutorial.
"""

from invstid.simulation.accounting import (
    ExecutionRecord,
    TradeRecord,
    aggregate_by,
    execution_metrics,
    execution_records_to_dataframe,
    metrics,
    trades_to_dataframe,
)
from invstid.simulation.costs import CostModel, apply_costs
from invstid.simulation.expiration import DurationExpiration, ReferenceExpiration
from invstid.simulation.fills import ImmediateFill, RestingLimitFill
from invstid.simulation.horizon import BarCountHorizon, BoundaryHorizon, DurationSinceFillHorizon
from invstid.simulation.performance import drawdown, equity_curve, performance_summary
from invstid.simulation.runner import RunResult, run
from invstid.simulation.spec import (
    NO_INVALIDATION,
    AdmissionDecision,
    AmbiguityPolicy,
    BarrierSide,
    CandidateEvent,
    Direction,
    ExecutionPolicy,
    ExecutionSpec,
    ExitPricePolicy,
    FillResult,
    FillType,
    FillValidationContext,
    GapFillPolicy,
    NeverExpires,
    NoConcurrencyLimit,
    ObservationPhase,
    OneAtATimePerFamily,
    PendingBarrier,
    PendingCondition,
    PendingDisposition,
    PendingEndPolicy,
    PlannedGeometry,
    PreEntryOutcome,
    PreEntryWindow,
    ReferenceFrame,
    ScheduledInvalidation,
    TieBreakResult,
)
from invstid.simulation.stops_targets import (
    absolute_stop,
    atr_multiple_above,
    atr_multiple_below,
    fixed_points_above,
    fixed_points_below,
    geometry_error,
    risk_multiple_target,
)
from invstid.simulation.strategy import SignalStrategy, conservative_stop_tie_break, optimistic_target_tie_break

__all__ = [
    "NO_INVALIDATION",
    "AdmissionDecision",
    "AmbiguityPolicy",
    "BarCountHorizon",
    "BarrierSide",
    "BoundaryHorizon",
    "CandidateEvent",
    "CostModel",
    "Direction",
    "DurationExpiration",
    "DurationSinceFillHorizon",
    "ExecutionPolicy",
    "ExecutionRecord",
    "ExecutionSpec",
    "ExitPricePolicy",
    "FillResult",
    "FillType",
    "FillValidationContext",
    "GapFillPolicy",
    "ImmediateFill",
    "NeverExpires",
    "NoConcurrencyLimit",
    "ObservationPhase",
    "OneAtATimePerFamily",
    "PendingBarrier",
    "PendingCondition",
    "PendingDisposition",
    "PendingEndPolicy",
    "PlannedGeometry",
    "PreEntryOutcome",
    "PreEntryWindow",
    "ReferenceExpiration",
    "ReferenceFrame",
    "RestingLimitFill",
    "RunResult",
    "ScheduledInvalidation",
    "SignalStrategy",
    "TieBreakResult",
    "TradeRecord",
    "absolute_stop",
    "aggregate_by",
    "apply_costs",
    "atr_multiple_above",
    "atr_multiple_below",
    "conservative_stop_tie_break",
    "drawdown",
    "equity_curve",
    "execution_metrics",
    "execution_records_to_dataframe",
    "fixed_points_above",
    "fixed_points_below",
    "geometry_error",
    "metrics",
    "optimistic_target_tie_break",
    "performance_summary",
    "risk_multiple_target",
    "run",
    "trades_to_dataframe",
]
