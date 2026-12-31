"""The shared execution-engine entrypoint.

run(signal_data, management_data, spec, tie_break) walks the full
generic lifecycle:

    DETECTED -> PRE_ENTRY_VALIDATION -> INVALIDATED | PENDING
             -> FILLED | EXPIRED
             -> OPEN
             -> CLOSED (TARGET | STOP | invalidation | TIME)

with a concurrency check ahead of DETECTED admission. Every
setup-specific decision (what counts as a candidate, how a reference
frame is built, whether any pre-entry windows apply, how a fill
resolves, what the stop/target/horizon/expiration/invalidation/
concurrency rules are) is delegated to the `spec`. This module contains
no strategy-specific constant, threshold, or timeframe value.

Candidates are processed in the order `spec.eligibility()` returns them
-- for a strategy using a real ConcurrencyPolicy, that
order must be chronological by detection time, since concurrency state
is threaded through the loop sequentially.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import pandas as pd

from invstid.simulation.accounting import ExecutionRecord, TradeRecord
from invstid.simulation.chronology import resolve_bar_exit
from invstid.simulation.invalidation import NO_INVALIDATION
from invstid.simulation.pre_entry import evaluate_pre_entry
from invstid.simulation.reference import build_reference_frame
from invstid.simulation.spec import (
    AmbiguityPolicy,
    Direction,
    ExecutionSpec,
    FillType,
    PreEntryOutcome,
    TieBreakPolicy,
)
from invstid.simulation.stops_targets import geometry_error
from invstid.simulation.timeslice import slice_between, timestamp_values


@dataclass
class RunResult:
    trades: list[TradeRecord]
    #: candidate_id -> reason, for every DETECTED candidate that produced
    #: no trade row for a reason other than "resolved to nothing" (i.e.
    #: pre-entry invalidation, expiration, or concurrency). Auditability
    #: requirement: nothing is silently dropped from accounting.
    skipped: dict[str, str] = field(default_factory=dict)
    #: candidate_ids whose order actually filled, whether or not the
    #: resulting trade went on to resolve into a TradeRecord (some fills
    #: are excluded from `trades` -- e.g. an unresolved same-bar target/
    #: stop collision, or a resolution the horizon policy could not
    #: compute -- but they still occupied a fill, and "fills" as a
    #: reported statistic must include them).
    filled_event_ids: set[str] = field(default_factory=set)
    executions: list[ExecutionRecord] = field(default_factory=list)


def _callable_id(obj) -> str:
    module = getattr(obj, "__module__", type(obj).__module__)
    name = getattr(obj, "__qualname__", type(obj).__qualname__)
    return f"{module}.{name}"


def run(
    signal_data: pd.DataFrame,
    management_data: pd.DataFrame,
    spec: ExecutionSpec,
    tie_break: TieBreakPolicy,
) -> RunResult:
    trades: list[TradeRecord] = []
    skipped: dict[str, str] = {}
    filled_event_ids: set[str] = set()
    executions: list[ExecutionRecord] = []
    family_open_until: dict[str, pd.Timestamp] = {}
    management_ts_values = timestamp_values(management_data)
    policy = spec.execution_policy
    evidence_mode = policy.chronology == "ohlc_evidence"
    seen = set()

    for candidate in spec.eligibility(signal_data):
        if evidence_mode and candidate.event_id in seen:
            raise ValueError("Candidate IDs must be unique within one run")
        seen.add(candidate.event_id)
        direction = Direction(candidate.direction)
        record = ExecutionRecord(
            candidate.event_id,
            candidate.detected_at,
            direction.value,
            metadata=dict(candidate.metadata),
            policy_ids={
                "spec": spec.name,
                "chronology": policy.chronology,
                "ambiguity": policy.ambiguity.value,
                "gap_exit_price": policy.gap_exit_price.value,
                "close_proof": policy.allow_close_proof,
                "tie_break": _callable_id(tie_break),
                "exit_offset_minutes": spec.exit_timestamp_offset_minutes,
            },
        )
        executions.append(record)

        def skip(reason):
            # Called only within the iteration that defines it.
            skipped[candidate.event_id] = reason  # noqa: B023
            record.status = reason  # noqa: B023

        if not spec.concurrency_policy.allow_new_signal(candidate, family_open_until):
            skip("CONCURRENCY_BLOCKED")
            continue

        reference_frame = build_reference_frame(candidate, spec, signal_data)
        if spec.planned_geometry is not None:
            plan = spec.planned_geometry(candidate, reference_frame)
            record.planned_entry, record.planned_stop, record.planned_target = plan.entry, plan.stop, plan.target
            error = geometry_error(plan.entry, plan.stop, plan.target, direction, require_target=False)
            if (policy.validate_geometry or evidence_mode) and error:
                record.pending_reason = error
                skip("INVALID_GEOMETRY")
                continue

        pre_entry_outcome, activation_time = evaluate_pre_entry(
            candidate, reference_frame, spec, management_data, management_ts_values
        )
        record.activation_time = activation_time
        if pre_entry_outcome == PreEntryOutcome.INVALIDATE:
            skip("PRE_ENTRY_INVALIDATED")
            continue
        if evidence_mode and activation_time < candidate.detected_at:
            raise ValueError("Activation cannot precede detection")
        record.eligible = True
        record.was_pending = bool(getattr(spec.fill_model, "rests", False))
        expiration_deadline = spec.expiration_policy.deadline(reference_frame)
        fill = spec.fill_model.resolve(
            candidate, reference_frame, activation_time, management_data, management_ts_values, expiration_deadline
        )
        if fill.planned_entry is not None:
            record.planned_entry = fill.planned_entry
        record.pending_time = fill.observation_time
        record.pending_reason = fill.reason
        record.competing_pending_rules = fill.competing_rules
        record.ambiguity_kind = fill.ambiguity
        record.ambiguous = fill.ambiguity is not None
        record.policy_ids["fill"] = fill.policy_id
        if not fill.filled:
            # Old custom fill models returned only filled=False. Keep that
            # public skipped reason unchanged; richer models state a disposition.
            skip(fill.disposition.value if fill.disposition is not None else "EXPIRED_UNFILLED")
            continue
        filled_event_ids.add(candidate.event_id)
        record.filled, record.fill_time, record.fill_price = True, fill.fill_time, fill.fill_price
        record.fill_type, record.fill_reason = fill.fill_type.value, fill.reason
        if evidence_mode and (fill.fill_time is None or fill.fill_time < activation_time):
            raise ValueError("Filled timestamp cannot precede activation")
        if evidence_mode and (fill.fill_price is None or not math.isfinite(fill.fill_price)):
            record.pending_reason = "NONFINITE_FILL"
            skip("INVALID_GEOMETRY")
            continue
        stop_price = spec.stop_rule(fill.fill_price, reference_frame)
        target_price = spec.target_rule(fill.fill_price, reference_frame)
        record.stop, record.target = stop_price, target_price
        if fill.fill_type == FillType.AT_TIME:
            if record.planned_entry is None:
                record.planned_entry = fill.fill_price
            if record.planned_stop is None:
                record.planned_stop = stop_price
            if record.planned_target is None:
                record.planned_target = target_price
        error = geometry_error(fill.fill_price, stop_price, target_price, direction)
        risk_error = geometry_error(fill.fill_price, stop_price, None, direction, require_target=False)
        if not risk_error:
            record.initial_risk = direction.sign * (fill.fill_price - stop_price)
        horizon = spec.horizon_rule(candidate, reference_frame, fill) if spec.horizon_rule else spec.horizon_policy
        if horizon is None:
            raise ValueError("A horizon_policy or horizon_rule is required")
        scan_end = horizon.scan_end_time(fill)
        record.policy_ids["horizon"] = type(horizon).__name__
        record.policy_ids["expiration"] = type(spec.expiration_policy).__name__
        if (policy.validate_geometry or evidence_mode) and error:
            record.pending_reason = error
            skip("INVALID_GEOMETRY")
            family_open_until[spec.family_id] = scan_end
            continue
        if evidence_mode and fill.fill_type == FillType.UNKNOWN:
            record.ambiguity_kind, record.ambiguous = "UNKNOWN_FILL_CHRONOLOGY", True
            skip("UNRESOLVED_FILL_CHRONOLOGY")
            family_open_until[spec.family_id] = scan_end
            continue
        scheduled_invalidation = (
            spec.invalidation_rule(candidate, reference_frame, fill)
            if spec.invalidation_rule is not None
            else NO_INVALIDATION
        )
        window = slice_between(
            management_data, management_ts_values, fill.fill_time, scan_end, end_inclusive=horizon.scan_end_inclusive
        )
        exit_reason = exit_price = exit_time = None
        ambiguous = False
        branch_ambiguity = None
        exit_offset = pd.Timedelta(minutes=spec.exit_timestamp_offset_minutes)

        for _, bar in window.iterrows():
            bar_time = bar["timestamp_utc"]
            if policy.ambiguity in (AmbiguityPolicy.FEASIBLE_LOWER, AmbiguityPolicy.FEASIBLE_UPPER):
                evidence = resolve_bar_exit(
                    bar,
                    fill,
                    stop_price,
                    target_price,
                    direction,
                    replace(policy, ambiguity=AmbiguityPolicy.EXCLUDE),
                    tie_break,
                )
                if evidence is not None and evidence.reason == "INTRABAR_UNRESOLVED":
                    branch_ambiguity = evidence.ambiguity_kind
            decision = resolve_bar_exit(bar, fill, stop_price, target_price, direction, policy, tie_break)
            if decision is not None:
                exit_reason, exit_price, ambiguous = decision.reason, decision.price, decision.ambiguous
                exit_time = bar_time if decision.reason == "INTRABAR_UNRESOLVED" else bar_time + exit_offset
                record.ambiguity_kind = decision.ambiguity_kind
                record.assumed_resolution = decision.assumed
                record.exit_provenance = decision.provenance
                break
            if scheduled_invalidation.trigger_time is not None and bar_time == scheduled_invalidation.trigger_time:
                if evidence_mode and fill.fill_type == FillType.INTRABAR_LIMIT and bar_time == fill.fill_time:
                    exit_reason, exit_price, exit_time, ambiguous = "INTRABAR_UNRESOLVED", None, bar_time, True
                    record.ambiguity_kind = "ENTRY_INVALIDATION_ORDER"
                    record.exit_provenance = "unobservable_order"
                    break
                exit_reason, exit_price = "FAST_INVALIDATION", scheduled_invalidation.exit_price
                exit_time = scheduled_invalidation.trigger_time + exit_offset
                record.exit_provenance = "scheduled_invalidation_after_price_checks"
                break

        if exit_reason is None:
            timeout = horizon.resolve_timeout(candidate, reference_frame, fill, window, signal_data)
            if timeout is None:
                skip("INCOMPLETE_DATA_BOUNDARY")
                if evidence_mode:
                    family_open_until[spec.family_id] = scan_end
                continue
            exit_time, exit_price = timeout
            exit_reason = getattr(horizon, "exit_reason", "TIME")
            record.settlement_reason = getattr(horizon, "settlement_reason", "horizon_timeout")
            record.exit_provenance = record.settlement_reason

        record.exit_time, record.exit_price, record.exit_reason = exit_time, exit_price, exit_reason
        record.ambiguous = ambiguous or branch_ambiguity is not None
        if branch_ambiguity is not None:
            record.ambiguity_kind = branch_ambiguity
            record.assumed_resolution = True
        if exit_reason == "INTRABAR_UNRESOLVED":
            skip("INTRABAR_UNRESOLVED")
            family_open_until[spec.family_id] = exit_time
            continue
        if evidence_mode and (exit_price is None or not math.isfinite(exit_price)):
            skip("INVALID_EXIT_PRICE")
            family_open_until[spec.family_id] = scan_end
            continue

        pnl = exit_price - fill.fill_price if direction == Direction.LONG else fill.fill_price - exit_price
        record.status, record.resolved, record.realized_points = "RESOLVED", True, pnl
        record.realized_r = pnl / record.initial_risk if record.initial_risk is not None else None
        trades.append(
            TradeRecord(
                candidate_id=candidate.event_id,
                classification=candidate.classification,
                signal_time=candidate.detected_at,
                entry_time=fill.fill_time,
                entry_price=fill.fill_price,
                exit_time=exit_time,
                exit_price=exit_price,
                exit_reason=exit_reason,
                ambiguous=ambiguous,
                pnl=pnl,
                extra=dict(candidate.metadata),
            )
        )
        family_open_until[spec.family_id] = exit_time

    return RunResult(trades=trades, skipped=skipped, filled_event_ids=filled_event_ids, executions=executions)
