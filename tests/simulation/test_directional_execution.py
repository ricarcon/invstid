"""Generic deterministic contracts: no strategy imports or historical datasets."""

import pandas as pd
import pytest

from invstid.simulation.accounting import execution_metrics, execution_records_to_dataframe
from invstid.simulation.expiration import ReferenceExpiration
from invstid.simulation.fills import RestingLimitFill
from invstid.simulation.horizon import BoundaryHorizon
from invstid.simulation.runner import run
from invstid.simulation.spec import (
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
    GapFillPolicy,
    NoConcurrencyLimit,
    ObservationPhase,
    PendingBarrier,
    PendingCondition,
    PendingDisposition,
    PendingEndPolicy,
    PlannedGeometry,
    PreEntryOutcome,
    PreEntryWindow,
    ScheduledInvalidation,
    TieBreakResult,
)
from invstid.simulation.stops_targets import absolute_stop, geometry_error, risk_multiple_target
from tests.simulation.helpers import (
    EMPTY_SIGNAL_DATA,
    bars,
    favor_stop_tie_break,
    ts,
)

SIDES = pytest.mark.parametrize("direction", [Direction.LONG, Direction.SHORT])


def execute(
    rows,
    direction=Direction.LONG,
    *,
    entry=100.0,
    stop=99.0,
    reward=2.0,
    barriers=(),
    conditions=(),
    admission_rule=None,
    policy=None,
    gap=GapFillPolicy.EVERY_OPEN,
    end=None,
    terminal_price=None,
    expiration_inclusive=False,
    pre_entry_windows=(),
    candidates=None,
    planned=True,
    spec_overrides=None,
):
    """Rows are long-side O/H/L/C; reflect all prices for the short test."""

    def mirror(p):
        return p if direction == Direction.LONG else 200 - p

    transformed = []
    for i, (o, h, lo, c) in enumerate(rows):
        transformed.append(
            {
                "timestamp_utc": ts("2026-01-05 10:00:00") + pd.Timedelta(minutes=i),
                "open": mirror(o),
                "high": mirror(h if direction == Direction.LONG else lo),
                "low": mirror(lo if direction == Direction.LONG else h),
                "close": mirror(c),
            }
        )
    data = (
        bars(transformed)
        if transformed
        else pd.DataFrame(
            {
                "timestamp_utc": pd.Series(dtype="datetime64[ns, UTC]"),
                **{k: pd.Series(dtype=float) for k in ("open", "high", "low", "close")},
            }
        )
    )
    boundary = end or ts("2026-01-05 10:00:00") + pd.Timedelta(minutes=max(1, len(rows)))
    candidate = CandidateEvent("C1", ts("2026-01-05 10:00:00"), 0, direction=direction)
    refs = {
        "entry_level": mirror(entry),
        "planned_stop": mirror(stop),
        "pending_target": mirror(entry + reward * (entry - stop)),
        "end": boundary,
    }
    stop_rule = absolute_stop()
    kwargs = dict(
        name="generic_test",
        family_id="F",
        exit_timestamp_offset_minutes=0,
        eligibility=lambda data: list(candidates or [candidate]),
        reference_values=lambda c, data: dict(refs),
        pre_entry_windows=list(pre_entry_windows),
        fill_model=RestingLimitFill(
            gap_policy=gap,
            barriers=barriers,
            conditions=conditions,
            admission_rule=admission_rule,
            expiration_inclusive=expiration_inclusive,
            touch_epsilon=0,
            end_policy=PendingEndPolicy.REQUIRE_BOUNDARY,
        ),
        stop_rule=stop_rule,
        target_rule=risk_multiple_target(stop_rule, reward),
        horizon_policy=None,
        horizon_rule=lambda c, r, f: BoundaryHorizon(
            r.values["end"], mirror(terminal_price) if terminal_price is not None else None
        ),
        expiration_policy=ReferenceExpiration("end"),
        concurrency_policy=NoConcurrencyLimit(),
        execution_policy=policy or ExecutionPolicy.ohlc_evidence(gap_exit_price=ExitPricePolicy.THRESHOLD),
        planned_geometry=(
            lambda c, r: PlannedGeometry(r.values["entry_level"], r.values["planned_stop"], r.values["pending_target"])
        )
        if planned
        else None,
    )
    kwargs.update(spec_overrides or {})
    result = run(EMPTY_SIGNAL_DATA, data, ExecutionSpec(**kwargs), favor_stop_tie_break)
    return result


def target_barrier(disposition=PendingDisposition.CANCELLED):
    return PendingBarrier(
        "favorable_boundary", lambda c, r: r.values["pending_target"], BarrierSide.FAVORABLE, disposition
    )


@SIDES
def test_directional_limit_fill_target_and_r(direction):
    r = execute([(101, 101.5, 99.8, 100.2), (100.2, 102.5, 100, 102)], direction)
    e = r.executions[0]
    assert e.fill_type == "intrabar_limit" and e.exit_reason == "TP"
    assert e.initial_risk == 1 and e.realized_points == 2 and e.realized_r == 2
    assert r.trades[0].pnl == 2 and e.direction == direction.value
    assert e.planned_entry == e.fill_price and e.policy_ids["chronology"] == "ohlc_evidence"


@SIDES
@pytest.mark.parametrize(
    "final_bar,reason,value", [((100.2, 100.5, 98.5, 99), "SL", -1), ((100.2, 102.5, 100.1, 102), "TP", 2)]
)
def test_open_position_single_threshold(direction, final_bar, reason, value):
    e = execute([(101, 101.5, 99.8, 100.2), final_bar], direction).executions[0]
    assert e.exit_reason == reason and e.realized_r == value and not e.ambiguous


@SIDES
@pytest.mark.parametrize(
    "policy,expected",
    [(GapFillPolicy.FIRST_ELIGIBLE_OPEN, 100.0), (GapFillPolicy.EVERY_OPEN, 99.5), (GapFillPolicy.LIMIT_PRICE, 100.0)],
)
def test_later_bar_gap_improvement_is_explicit(direction, policy, expected):
    e = execute([(101, 101.5, 100.5, 101), (99.5, 100, 99.3, 99.7)], direction, gap=policy).executions[0]
    assert e.fill_price == pytest.approx(expected if direction == Direction.LONG else 200 - expected)
    assert e.fill_type == "open"
    assert policy.value in e.policy_ids["fill"]


@SIDES
def test_gap_improvement_keeps_stop_and_recalculates_target(direction):
    e = execute([(99.5, 100.6, 99.3, 100.4)], direction).executions[0]
    assert e.initial_risk == 0.5 and e.realized_r == 2
    assert abs(e.fill_price - e.stop) == 0.5 and abs(e.target - e.fill_price) == 1
    assert abs(e.planned_target - e.planned_entry) == 2
    assert e.planned_stop == e.stop and e.planned_entry != e.fill_price


@SIDES
@pytest.mark.parametrize("stop", [100.0, 101.0, float("nan"), float("inf")])
def test_invalid_planned_geometry_is_explicit(direction, stop):
    e = execute([(100, 101, 99, 100)], direction, stop=stop).executions[0]
    assert e.status == "INVALID_GEOMETRY" and not e.filled and e.pending_reason


@SIDES
def test_gap_beyond_fixed_stop_without_cancellation_reports_invalid_actual_geometry(direction):
    r = execute([(98.5, 100, 98, 99)], direction)
    assert r.filled_event_ids == {"C1"} and not r.trades
    assert r.executions[0].status == "INVALID_GEOMETRY"
    assert r.executions[0].initial_risk is None


@SIDES
def test_pending_expiration_without_fill(direction):
    r = execute([(101, 101.5, 100.5, 101)], direction)
    assert r.executions[0].status == "EXPIRED_UNFILLED" and not r.filled_event_ids
    assert execution_metrics(r.executions)["expired"] == 1


@SIDES
def test_pending_data_boundary_is_not_expiration(direction):
    e = execute([(101, 101.5, 100.5, 101)], direction, end=ts("2026-01-05 10:05:00")).executions[0]
    assert e.status == "PENDING_UNRESOLVED"


@SIDES
@pytest.mark.parametrize("disposition", [PendingDisposition.CANCELLED, PendingDisposition.INVALIDATED])
def test_permanent_pending_barrier_before_later_fill(direction, disposition):
    r = execute([(101, 102.5, 100.5, 102), (100, 101, 99.5, 100)], direction, barriers=(target_barrier(disposition),))
    e = r.executions[0]
    assert e.status == disposition.value and not r.trades and not r.filled_event_ids
    assert e.pending_time == ts("2026-01-05 10:00:00")


@SIDES
def test_pending_entry_and_favorable_boundary_is_not_a_fill(direction):
    r = execute([(101, 102.5, 99.5, 102.2)], direction, barriers=(target_barrier(),))
    e = r.executions[0]
    assert e.status == "PENDING_AMBIGUOUS" and not e.filled
    assert e.ambiguity_kind == "ENTRY_BARRIER_ORDER" and e.competing_pending_rules == ("favorable_boundary",)


@SIDES
def test_open_proves_pending_cancellation_before_potential_entry(direction):
    e = execute([(103, 104, 99.5, 100)], direction, barriers=(target_barrier(),)).executions[0]
    assert e.status == "CANCELLED" and e.pending_reason.endswith(":open") and not e.filled


@SIDES
def test_open_only_adverse_invalidation_and_intrabar_stop_are_distinct(direction):
    barrier = PendingBarrier(
        "adverse_open",
        lambda c, r: r.values["planned_stop"],
        BarrierSide.ADVERSE,
        PendingDisposition.INVALIDATED,
        open_only=True,
    )
    e = execute([(98.5, 101, 98, 100)], direction, barriers=(barrier,)).executions[0]
    assert e.status == "INVALIDATED" and not e.filled
    e = execute([(101, 101.5, 98.5, 99.5)], direction, barriers=(barrier,)).executions[0]
    assert e.exit_reason == "SL" and e.realized_r == -1


@SIDES
def test_adverse_intrabar_barrier_beyond_entry_cannot_cancel_before_fill(direction):
    barrier = PendingBarrier("adverse_range", lambda c, r: r.values["planned_stop"], BarrierSide.ADVERSE)
    e = execute([(101, 101.5, 98.5, 99.5)], direction, barriers=(barrier,)).executions[0]
    assert e.filled and e.exit_reason == "SL"


@SIDES
def test_adverse_boundary_between_open_and_entry_proves_cancellation(direction):
    barrier = PendingBarrier(
        "between_open_and_entry",
        lambda c, r: r.values["entry_level"] + Direction(c.direction).sign * 0.5,
        BarrierSide.ADVERSE,
    )
    e = execute([(101, 101.5, 99.5, 100)], direction, barriers=(barrier,)).executions[0]
    assert e.status == "CANCELLED" and e.pending_reason.endswith("before_entry_crossing")


@SIDES
def test_closed_bar_condition_cannot_cancel_a_fill_retroactively(direction):
    condition = PendingCondition("closed_retirement", lambda bar, ref: True, ObservationPhase.CLOSE)
    e = execute([(101, 101.5, 99.8, 100.2)], direction, conditions=(condition,)).executions[0]
    assert e.filled and e.exit_reason == "TERMINAL"
    e = execute([(101, 101.5, 100.5, 101), (100, 101, 99.8, 100)], direction, conditions=(condition,)).executions[0]
    assert e.status == "CANCELLED" and not e.filled


def test_open_condition_does_not_receive_future_high_low_close():
    seen = []
    condition = PendingCondition(
        "opening_rule", lambda bar, ref: seen.append(set(bar.index)) or True, ObservationPhase.OPEN
    )
    e = execute([(100, 102, 99.5, 101)], conditions=(condition,)).executions[0]
    assert e.status == "CANCELLED" and seen == [{"timestamp_utc", "open"}]


@SIDES
def test_strategy_admission_rejection_is_permanent(direction):
    contexts = []

    def gate(context):
        contexts.append(context)
        return AdmissionDecision(False, "minimum_condition_not_established")

    e = execute([(101, 101.5, 99.8, 100.2), (101, 101.5, 99.8, 100.2)], direction, admission_rule=gate).executions[0]
    assert e.status == "FILL_REJECTED" and not e.filled and len(contexts) == 1
    assert contexts[0].prior_bars.empty and contexts[0].proposed_fill.fill_type == FillType.INTRABAR_LIMIT


def test_strategy_admission_ambiguity_and_completed_prior_evidence():
    def gate(context):
        assert len(context.prior_bars) == 1
        assert context.prior_bars.timestamp_utc.max() < context.proposed_fill.fill_time
        return AdmissionDecision(False, "qualification_order_unknown", ambiguous=True)

    e = execute([(101, 101.5, 100.5, 101), (101, 101.5, 99.8, 100.2)], admission_rule=gate).executions[0]
    assert e.status == "PENDING_AMBIGUOUS" and e.ambiguity_kind == "ELIGIBILITY_ORDER"


@SIDES
def test_pre_entry_validation_window_defers_activation(direction):
    gate = PreEntryWindow("closed_validation", 1, lambda c, r, d, t: d.iloc[:1], lambda bar, ref: False)
    e = execute([(100, 100.5, 99.5, 100), (101, 101.5, 100.5, 101)], direction, pre_entry_windows=(gate,)).executions[0]
    assert not e.filled and e.activation_time == ts("2026-01-05 10:01:00")


@SIDES
def test_pre_entry_invalidated_candidate_never_becomes_pending(direction):
    gate = PreEntryWindow("reject", 1, lambda c, r, d, t: d.iloc[:1], lambda bar, ref: True)
    e = execute([(100, 101, 99.5, 100)], direction, pre_entry_windows=(gate,)).executions[0]
    assert e.status == "PRE_ENTRY_INVALIDATED" and not e.was_pending and not e.eligible


@SIDES
@pytest.mark.parametrize("row,reason", [((100, 100.5, 98.5, 99.5), "SL"), ((100, 102.5, 99.5, 102), "TP")])
def test_opening_fill_then_single_exit(direction, row, reason):
    e = execute([row], direction).executions[0]
    assert e.fill_type == "open" and e.exit_reason == reason and not e.ambiguous


@SIDES
def test_intrabar_entry_then_stop_is_proven(direction):
    e = execute([(101, 101.5, 98.5, 100)], direction).executions[0]
    assert e.exit_reason == "SL" and not e.ambiguous and not e.assumed_resolution
    assert e.exit_provenance == "entry_then_adverse_stop_crossing"


@SIDES
@pytest.mark.parametrize(
    "row,kind",
    [((101, 102.5, 99.8, 100.2), "ENTRY_TARGET_ORDER"), ((101, 102.5, 98.5, 100.2), "ENTRY_STOP_TARGET_ORDER")],
)
def test_intrabar_entry_target_collision_is_unresolved(direction, row, kind):
    r = execute([row], direction)
    e = r.executions[0]
    assert e.filled and not e.resolved and e.realized_r is None and e.ambiguity_kind == kind
    assert not r.trades and r.filled_event_ids == {"C1"}


@SIDES
def test_close_proof_is_explicit_and_requires_no_stop_conflict(direction):
    policy = ExecutionPolicy.ohlc_evidence(gap_exit_price=ExitPricePolicy.THRESHOLD, allow_close_proof=True)
    e = execute([(101, 102.5, 99.8, 102.2)], direction, policy=policy).executions[0]
    assert e.exit_reason == "TP" and not e.assumed_resolution and e.exit_provenance == "close_proves_post_entry_target"
    e = execute([(101, 102.5, 98.5, 102.2)], direction, policy=policy).executions[0]
    assert not e.resolved and e.ambiguous
    e = execute([(101, 102.5, 99.8, 102.2)], direction).executions[0]
    assert not e.resolved  # opt-in proof is not silently enabled


@SIDES
@pytest.mark.parametrize(
    "ambiguity,reason,assumed",
    [
        (AmbiguityPolicy.EXCLUDE, "INTRABAR_UNRESOLVED", False),
        (AmbiguityPolicy.CONSERVATIVE_STOP, "SL", True),
        (AmbiguityPolicy.CALLER_TIE_BREAK, "SL", True),
    ],
)
def test_later_collision_policies_and_assumption_provenance(direction, ambiguity, reason, assumed):
    policy = ExecutionPolicy.ohlc_evidence(gap_exit_price=ExitPricePolicy.THRESHOLD, ambiguity=ambiguity)
    r = execute([(101, 101.5, 99.8, 100.2), (100.2, 102.5, 98.5, 100)], direction, policy=policy)
    e = r.executions[0]
    assert e.exit_reason == reason and e.ambiguous and e.assumed_resolution == assumed
    m = execution_metrics(r.executions, conservative_unresolved=True)
    assert m["resolved"] == 0 and m["unresolved"] == 1 and m["net_r"] == 0
    assert m["conservative"]["net_r"] == -1
    assert m["policy_resolved"] == int(assumed)


@SIDES
def test_conservative_stop_without_observed_stop_is_marked_assumed(direction):
    policy = ExecutionPolicy.ohlc_evidence(
        gap_exit_price=ExitPricePolicy.THRESHOLD, ambiguity=AmbiguityPolicy.CONSERVATIVE_STOP
    )
    e = execute([(101, 102.5, 99.8, 100.2)], direction, policy=policy).executions[0]
    assert e.exit_reason == "SL" and e.realized_r == -1 and e.assumed_resolution and e.ambiguous


@SIDES
@pytest.mark.parametrize("row,reason,r_value", [((98.5, 103, 98, 100), "SL", -1), ((103, 104, 98, 101), "TP", 2)])
def test_open_first_exit_precedes_conflicting_intrabar_range(direction, row, reason, r_value):
    e = execute([(101, 101.5, 99.8, 100.2), row], direction).executions[0]
    assert e.exit_reason == reason and e.realized_r == r_value and not e.ambiguous
    assert e.exit_provenance.startswith("open_at_or_beyond")


@SIDES
def test_open_price_exit_is_an_explicit_alternative(direction):
    policy = ExecutionPolicy.ohlc_evidence(gap_exit_price=ExitPricePolicy.OPEN)
    e = execute([(101, 101.5, 99.8, 100.2), (98.5, 100, 98, 99)], direction, policy=policy).executions[0]
    assert e.exit_reason == "SL" and e.realized_r == -1.5


@SIDES
@pytest.mark.parametrize("close,value", [(100.5, 0.5), (99.5, -0.5), (100.0, 0.0)])
def test_partial_terminal_settlement(direction, close, value):
    e = execute([(101, 101.5, 99.8, 100.2), (100.2, 100.8, 99.2, close)], direction).executions[0]
    assert e.exit_reason == "TERMINAL" and e.realized_r == pytest.approx(value)
    assert e.exit_time == ts("2026-01-05 10:02:00") and e.settlement_reason == "terminal_bar_close"


@SIDES
def test_known_reference_terminal_price(direction):
    e = execute([(101, 101.5, 99.8, 100.2)], direction, terminal_price=100.4).executions[0]
    assert e.realized_r == pytest.approx(0.4) and e.settlement_reason == "terminal_reference_price"


@SIDES
def test_missing_terminal_bar_remains_unresolved(direction):
    e = execute([(101, 101.5, 99.8, 100.2)], direction, end=ts("2026-01-05 10:05:00")).executions[0]
    assert e.status == "INCOMPLETE_DATA_BOUNDARY" and e.filled and not e.resolved


@SIDES
def test_expiration_excludes_boundary_open_and_horizon_excludes_boundary_range(direction):
    end = ts("2026-01-05 10:01:00")
    e = execute([(101, 101.5, 100.5, 101), (100, 103, 98, 101)], direction, end=end).executions[0]
    assert not e.filled and e.status == "EXPIRED_UNFILLED"
    e = execute([(101, 101.5, 99.8, 100.2), (100, 103, 98, 101)], direction, end=end).executions[0]
    assert e.exit_reason == "TERMINAL" and e.realized_r == pytest.approx(0.2)


def test_unknown_fill_chronology_cannot_produce_a_winner():
    class OldFill:
        def resolve(self, c, r, a, d, t, e):
            return FillResult(True, a, 100.0)

    e = execute([(100, 103, 99.5, 102)], spec_overrides={"fill_model": OldFill()}).executions[0]
    assert e.status == "UNRESOLVED_FILL_CHRONOLOGY" and not e.resolved and e.initial_risk == 1


def test_accounting_denominators_settlements_and_conservative_sensitivity():
    records = []
    cases = [
        [(100, 102.5, 99.5, 102)],
        [(100, 100.5, 98.5, 99)],
        [(100, 100.5, 99.5, 100.5)],
        [(100, 100.5, 99.5, 99.5)],
        [(100, 100.5, 99.5, 100)],
        [(101, 102.5, 99.8, 100.2)],
    ]
    for i, case in enumerate(cases):
        e = execute(case).executions[0]
        e.candidate_id = f"C{i}"
        records.append(e)
    m = execution_metrics(records, conservative_unresolved=True)
    assert (m["filled"], m["resolved"], m["unresolved"], m["terminal_settlements"]) == (6, 5, 1, 3)
    assert m["gross_positive_r"] == 2.5 and m["gross_negative_r"] == 1.5 and m["net_r"] == 1
    assert m["profit_factor"] == pytest.approx(5 / 3) and m["mean_r_resolved"] == 0.2
    assert m["mean_r_admitted"] == pytest.approx(1 / 6)
    assert m["positive_r_win_rate"] == 0.5 and m["zero_r_trades"] == 1
    assert m["conservative"]["net_r"] == 0 and m["conservative"]["profit_factor"] == 1
    assert records[-1].realized_r is None


def test_overall_win_rate_is_distinct_from_target_stop_win_rate():
    a = execute([(100, 102.5, 99.5, 102)]).executions[0]
    b = execute([(100, 100.5, 99.5, 99.5)]).executions[0]
    b.candidate_id = "C2"
    m = execution_metrics([a, b])
    assert m["positive_r_win_rate"] == 0.5 and m["target_vs_stop_win_rate"] == 1
    assert m["profit_factor"] == 4 and m["terminal_settlements"] == 1


def test_undefined_r_statistics_are_none():
    m = execution_metrics([])
    assert m["profit_factor"] is None and m["positive_r_win_rate"] is None
    assert m["mean_r_resolved"] is None and m["mean_r_admitted"] is None
    e = execute([(100, 102.5, 99.5, 102)]).executions[0]
    assert execution_metrics([e])["profit_factor"] is None


def test_independent_overlapping_candidates_and_duplicate_guard():
    candidates = [CandidateEvent(str(i), ts("2026-01-05 10:00:00"), 0, direction=Direction.LONG) for i in range(2)]
    r = execute([(100, 102.5, 99.5, 102)], candidates=candidates)
    assert len(r.trades) == 2 and execution_metrics(r.executions)["net_r"] == 4
    with pytest.raises(ValueError, match="unique"):
        execution_metrics([r.executions[0], r.executions[0]])
    with pytest.raises(ValueError, match="unique"):
        execute([(100, 102.5, 99.5, 102)], candidates=[candidates[0], candidates[0]])


def test_provenance_export_keeps_metadata_separate():
    r = execute([(101, 101.5, 99.8, 100.2)])
    e = r.executions[0]
    e.metadata["fill_price"] = "must not overwrite"
    frame = execution_records_to_dataframe(r.executions)
    assert frame.iloc[0].fill_price == 100 and frame.iloc[0].metadata["fill_price"] == "must not overwrite"


@SIDES
@pytest.mark.parametrize("target", [None, 100.0, 99.0, float("nan"), float("inf")])
def test_invalid_actual_target_geometry(direction, target):
    value = target if target is None or direction == Direction.LONG else 200 - target
    e = execute(
        [(100, 100.5, 99.5, 100)], direction, planned=False, spec_overrides={"target_rule": lambda fill, ref: value}
    ).executions[0]
    assert e.status == "INVALID_GEOMETRY" and e.filled and not e.resolved


def test_finite_prices_with_overflowing_risk_are_rejected():
    assert geometry_error(1e308, -1e308, 1.1e308, Direction.LONG) == "NONFINITE_INITIAL_RISK"


@SIDES
def test_nested_pending_barriers_resolve_nearest_threshold_not_declaration_order(direction):
    far = target_barrier(PendingDisposition.CANCELLED)
    near = PendingBarrier(
        "near",
        lambda c, r: r.values["entry_level"] + Direction(c.direction).sign,
        BarrierSide.FAVORABLE,
        PendingDisposition.INVALIDATED,
    )
    e = execute([(100.5, 102.5, 100.2, 102)], direction, barriers=(far, near)).executions[0]
    assert e.status == "INVALIDATED" and e.pending_reason == "near:intrabar"


@SIDES
def test_multiple_opening_rules_record_priority_without_inventing_gap_path(direction):
    far = target_barrier()
    near = PendingBarrier(
        "near",
        lambda c, r: r.values["entry_level"] + Direction(c.direction).sign,
        BarrierSide.FAVORABLE,
        PendingDisposition.INVALIDATED,
    )
    e = execute([(103, 104, 100.2, 103)], direction, barriers=(far, near)).executions[0]
    assert e.status == "CANCELLED" and e.competing_pending_rules == ("favorable_boundary", "near")


@SIDES
def test_opposite_pending_barrier_order_stays_ambiguous(direction):
    adverse = PendingBarrier(
        "adverse", lambda c, r: r.values["entry_level"] + Direction(c.direction).sign * 0.5, BarrierSide.ADVERSE
    )
    e = execute([(101, 103, 99.5, 101)], direction, barriers=(target_barrier(), adverse)).executions[0]
    assert e.status == "PENDING_AMBIGUOUS" and not e.filled


@SIDES
def test_scheduled_invalidation_cannot_claim_pre_fill_order(direction):
    overrides = {"invalidation_rule": lambda c, r, f: ScheduledInvalidation(f.fill_time, 100.2)}
    e = execute([(101, 101.5, 99.8, 100.2)], direction, spec_overrides=overrides).executions[0]
    assert not e.resolved and e.ambiguity_kind == "ENTRY_INVALIDATION_ORDER"


def test_policy_identifiers_are_validated():
    with pytest.raises(ValueError):
        ExecutionPolicy(chronology="invented")
    with pytest.raises(ValueError):
        RestingLimitFill(gap_policy="invented")
    with pytest.raises(ValueError):
        PendingCondition("x", lambda b, r: True, "intrabar")
    with pytest.raises(ValueError):
        PendingBarrier("x", lambda c, r: 100.0, "invented")


def test_new_policy_tie_break_cannot_hide_ambiguity_flag():
    from invstid.simulation.chronology import resolve_bar_exit

    bar = pd.Series(
        {"timestamp_utc": ts("2026-01-05 10:01:00"), "open": 100.0, "high": 103.0, "low": 98.0, "close": 100.0}
    )
    fill = FillResult(True, ts("2026-01-05 10:00:00"), 100.0, FillType.OPEN)
    policy = ExecutionPolicy.ohlc_evidence(
        gap_exit_price=ExitPricePolicy.THRESHOLD, ambiguity=AmbiguityPolicy.CALLER_TIE_BREAK
    )
    decision = resolve_bar_exit(
        bar, fill, 99.0, 102.0, Direction.LONG, policy, lambda s, t: TieBreakResult("TP", t, False)
    )
    assert decision.ambiguous and decision.assumed and decision.price == 102


def test_callable_object_tie_break_keeps_legacy_contract():
    from tests.simulation.helpers import candidate, eligibility_of, minimal_spec

    class Tie:
        def __call__(self, s, t):
            return TieBreakResult("SL", s, True)

    data = bars([{"timestamp_utc": "2026-01-05 10:01:00", "open": 100.0, "high": 111.0, "low": 94.0, "close": 100.0}])
    result = run(EMPTY_SIGNAL_DATA, data, minimal_spec(eligibility=eligibility_of(candidate())), Tie())
    assert result.trades[0].pnl == -10 and result.trades[0].ambiguous


@SIDES
def test_pass_on_closed_validation_candle_cannot_activate_in_that_candle(direction):
    gate = PreEntryWindow(
        "qualify_on_close",
        1,
        lambda c, r, d, t: d.iloc[:2],
        lambda b, r: True,
        outcome_on_condition=PreEntryOutcome.PASS,
    )
    e = execute([(100, 100.5, 99.5, 100), (100, 100.5, 99.5, 100)], direction, pre_entry_windows=(gate,)).executions[0]
    assert e.activation_time == ts("2026-01-05 10:01:00") and e.fill_time == e.activation_time


def test_later_validation_window_cannot_move_activation_backwards():
    later = PreEntryWindow("later", 1, lambda c, r, d, t: d.iloc[1:2], lambda b, r: False)
    earlier = PreEntryWindow("earlier", 1, lambda c, r, d, t: d.iloc[:1], lambda b, r: False)
    e = execute([(100, 100.5, 99.5, 100)] * 3, pre_entry_windows=(later, earlier)).executions[0]
    assert e.activation_time == ts("2026-01-05 10:02:00") and e.fill_time == e.activation_time


def test_invalid_initial_risk_does_not_invent_a_conservative_r_unit():
    r = execute([(98.5, 100, 98, 99)])
    m = execution_metrics(r.executions, conservative_unresolved=True)
    assert m["invalid_geometry"] == 1 and m["conservative"]["net_r"] is None
    assert m["conservative"]["profit_factor"] is None
    assert m["conservative"]["unresolved_without_valid_risk"] == 1
