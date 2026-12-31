"""Shared immediate and directional resting-limit fill mechanics.

RestingLimitFill defaults retain the historical short-limit policy. Explicit
options select opening-price improvement, pending retirement, admission
validation, expiration inclusion and data-boundary treatment. No strategy's
threshold or population is embedded here.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from invstid.simulation.spec import (
    PRICE_TOUCH_EPSILON,
    AdmissionDecision,
    BarrierSide,
    CandidateEvent,
    Direction,
    FillResult,
    FillType,
    FillValidationContext,
    GapFillPolicy,
    ObservationPhase,
    PendingBarrier,
    PendingCondition,
    PendingDisposition,
    PendingEndPolicy,
    ReferenceFrame,
)
from invstid.simulation.timeslice import slice_between


@dataclass(frozen=True)
class ImmediateFill:
    """Fills unconditionally at a spec-supplied (time, price) pair.

    No resting order, no scan, no possibility of EXPIRED -- this is the
    correct model for a strategy whose entry is defined as, for example,
    "signal-bar close".
    """

    time_fn: Callable[[CandidateEvent, ReferenceFrame], pd.Timestamp]
    price_fn: Callable[[CandidateEvent, ReferenceFrame], float]

    def resolve(
        self,
        candidate: CandidateEvent,
        reference_frame: ReferenceFrame,
        activation_time: pd.Timestamp,
        management_data: pd.DataFrame,
        management_ts_values: np.ndarray,
        expiration_deadline: pd.Timestamp | None,
    ) -> FillResult:
        return FillResult(
            filled=True,
            fill_time=self.time_fn(candidate, reference_frame),
            fill_price=self.price_fn(candidate, reference_frame),
            fill_type=FillType.AT_TIME,
            reason="supplied_immediate_fill",
            policy_id="immediate_at_supplied_time",
        )


@dataclass(frozen=True)
class RestingLimitFill:
    """A resting directional limit at `reference_frame.values[entry_level_key]`,
    scanned forward from `activation_time` through `expiration_deadline`
    (inclusive) on `management_data`.

    Default semantics (SHORT shown; LONG mirrors):
      - If the first bar at/after activation already opens at or beyond
        the entry level (price gapped through while the order was
        inactive), fill at that bar's OPEN ("gapped fill").
      - Otherwise, the first bar (from activation onward, inclusive)
        whose HIGH reaches the entry level fills at the entry level
        itself (a true resting-limit fill, no slippage).
      - If neither happens before the deadline, or the data does not
        extend far enough to know, the order does not fill.

    LONG mirrors all entry comparisons. EVERY_OPEN allows improvement at
    every pending bar; LIMIT_PRICE never improves. Pending barriers and
    conditions are permanent. See docs/simulation/execution_contract.md for
    their event-order and observation-phase contracts.
    """

    entry_level_key: str = "entry_level"
    gap_policy: GapFillPolicy = GapFillPolicy.FIRST_ELIGIBLE_OPEN
    barriers: tuple[PendingBarrier, ...] = ()
    conditions: tuple[PendingCondition, ...] = ()
    admission_rule: Callable[[FillValidationContext], AdmissionDecision] | None = None
    expiration_inclusive: bool = True
    touch_epsilon: float = PRICE_TOUCH_EPSILON
    rests: bool = True
    end_policy: PendingEndPolicy = PendingEndPolicy.LEGACY_EXPIRE
    management_bar_minutes: int = 1

    def __post_init__(self):
        object.__setattr__(self, "gap_policy", GapFillPolicy(self.gap_policy))
        object.__setattr__(self, "end_policy", PendingEndPolicy(self.end_policy))
        if not np.isfinite(self.touch_epsilon) or self.touch_epsilon < 0:
            raise ValueError("touch_epsilon must be finite and nonnegative")
        if self.management_bar_minutes <= 0:
            raise ValueError("Management bar duration must be positive")
        names = [x.name for x in (*self.barriers, *self.conditions)]
        if len(names) != len(set(names)):
            raise ValueError("Pending rule names must be unique")

    def resolve(
        self,
        candidate: CandidateEvent,
        reference_frame: ReferenceFrame,
        activation_time: pd.Timestamp,
        management_data: pd.DataFrame,
        management_ts_values: np.ndarray,
        expiration_deadline: pd.Timestamp | None,
    ) -> FillResult:
        entry_level = float(reference_frame.values[self.entry_level_key])
        if not np.isfinite(entry_level):
            return FillResult(
                False, planned_entry=entry_level, disposition=PendingDisposition.REJECTED, reason="nonfinite_entry"
            )
        direction = Direction(candidate.direction)
        sign = direction.sign
        epsilon = self.touch_epsilon

        def crossed(price, level, side):
            # Keep historical sell-limit floating-point comparison order.
            return price >= level - epsilon if side == 1 else price <= level + epsilon

        # All price comparisons share one directional implementation.
        levels = [
            (rule, float(rule.price(candidate, reference_frame)), sign if rule.side == BarrierSide.FAVORABLE else -sign)
            for rule in self.barriers
        ]
        if any(not np.isfinite(level) for _, level, _ in levels):
            raise ValueError("Pending barrier prices must be finite")

        window = slice_between(
            management_data,
            management_ts_values,
            activation_time,
            expiration_deadline,
            end_inclusive=self.expiration_inclusive,
        )

        expiry = "inclusive" if self.expiration_inclusive else "exclusive"
        gap = GapFillPolicy(self.gap_policy).value
        policy_id = f"limit:{gap}:expiry_{expiry}:{self.end_policy.value}:rules_before_open_fill"

        def retire(disposition, reason, time, ambiguity=None, competing=()):
            return FillResult(
                False,
                planned_entry=entry_level,
                disposition=disposition,
                reason=reason,
                observation_time=time,
                ambiguity=ambiguity,
                competing_rules=competing,
                policy_id=policy_id,
            )

        for j, bar in enumerate(window.itertuples(index=False)):
            time, opening = bar.timestamp_utc, float(bar.open)
            # Observable opening rules have declared priority over a marketable
            # opening order. Multiple opening rule names are retained; no gap
            # path between their thresholds is invented.
            opening_hits = [rule for rule, level, side in levels if crossed(opening, level, side)]
            if opening_hits:
                rule = opening_hits[0]
                return retire(
                    rule.disposition, rule.name + ":open", time, competing=tuple(x.name for x in opening_hits)
                )
            for condition in self.conditions:
                if condition.phase == ObservationPhase.OPEN and condition.condition(
                    pd.Series({"timestamp_utc": time, "open": opening}), reference_frame
                ):
                    return retire(condition.disposition, condition.name + ":open", time)

            at_open = crossed(opening, entry_level, -sign)
            adverse = float(bar.low if sign == 1 else bar.high)
            entry_hit = at_open or crossed(adverse, entry_level, -sign)
            intrabar_hits = [
                (rule, level, side)
                for rule, level, side in levels
                if not rule.open_only and crossed(float(bar.high if side == 1 else bar.low), level, side)
            ]
            if not at_open and intrabar_hits:
                if entry_hit:
                    # An adverse boundary strictly beyond the entry cannot
                    # precede a continuous intrabar crossing of that entry.
                    # Every other entry/barrier collision is unobservable.
                    uncertain = [
                        (rule, level, side)
                        for rule, level, side in intrabar_hits
                        if not (side == -sign and sign * (level - entry_level) < -epsilon)
                    ]
                    if uncertain:
                        # An adverse boundary between open and entry must be
                        # crossed before the limit; no target-first inference.
                        proven = [
                            rule
                            for rule, level, side in uncertain
                            if side == -sign and sign * (level - entry_level) > epsilon
                        ]
                        if proven:
                            if any(rule not in proven for rule, _, _ in uncertain):
                                return retire(
                                    PendingDisposition.AMBIGUOUS,
                                    "barrier_order_unknown_before_entry",
                                    time,
                                    "PENDING_BARRIER_ORDER",
                                    tuple(rule.name for rule, _, _ in uncertain),
                                )
                            rule, _, _ = min(
                                (x for x in uncertain if x[0] in proven), key=lambda x: abs(x[1] - opening)
                            )
                            return retire(rule.disposition, rule.name + ":before_entry_crossing", time)
                        return retire(
                            PendingDisposition.AMBIGUOUS,
                            "entry_barrier_order_unknown",
                            time,
                            "ENTRY_BARRIER_ORDER",
                            tuple(rule.name for rule, _, _ in uncertain),
                        )
                else:
                    sides = {side for _, _, side in intrabar_hits}
                    if len(sides) > 1:
                        return retire(
                            PendingDisposition.AMBIGUOUS,
                            "barrier_order_unknown",
                            time,
                            "PENDING_BARRIER_ORDER",
                            tuple(rule.name for rule, _, _ in intrabar_hits),
                        )
                    # Nested barriers on one side: the nearer level is crossed
                    # first. Equal levels use their explicit declaration order.
                    rule, _, _ = min(intrabar_hits, key=lambda x: abs(x[1] - opening))
                    return retire(rule.disposition, rule.name + ":intrabar", time)

            if entry_hit:
                improve = at_open and (
                    self.gap_policy == GapFillPolicy.EVERY_OPEN
                    or (self.gap_policy == GapFillPolicy.FIRST_ELIGIBLE_OPEN and j == 0)
                )
                price = opening if improve else entry_level
                proposal = FillResult(
                    True,
                    time,
                    price,
                    FillType.OPEN if at_open else FillType.INTRABAR_LIMIT,
                    entry_level,
                    reason="opening_price" if improve else "opening_planned_price" if at_open else "limit_touch",
                    observation_time=time,
                    policy_id=policy_id,
                )
                if self.admission_rule is not None:
                    decision = self.admission_rule(
                        FillValidationContext(
                            candidate,
                            reference_frame,
                            slice_between(
                                management_data, management_ts_values, candidate.detected_at, time, end_inclusive=False
                            ).copy(),
                            window.iloc[j].copy(),
                            proposal,
                        )
                    )
                    if not decision.accepted:
                        return retire(
                            PendingDisposition.AMBIGUOUS if decision.ambiguous else PendingDisposition.REJECTED,
                            decision.reason,
                            time,
                            "ELIGIBILITY_ORDER" if decision.ambiguous else None,
                        )
                return proposal
            for condition in self.conditions:
                if condition.phase == ObservationPhase.CLOSE and condition.condition(
                    window.iloc[j].copy(), reference_frame
                ):
                    return retire(condition.disposition, condition.name + ":close", time)

        if self.end_policy == PendingEndPolicy.REQUIRE_BOUNDARY:
            coverage_end = (
                management_data.iloc[-1]["timestamp_utc"] + pd.Timedelta(minutes=self.management_bar_minutes)
                if len(management_data)
                else None
            )
            required_end = (
                expiration_deadline
                + pd.Timedelta(minutes=self.management_bar_minutes if self.expiration_inclusive else 0)
                if expiration_deadline is not None
                else None
            )
            if required_end is None or coverage_end is None or coverage_end < required_end:
                return retire(PendingDisposition.UNRESOLVED, "data_end_before_expiration", coverage_end)
        return retire(PendingDisposition.EXPIRED, "deadline_without_fill", expiration_deadline)
