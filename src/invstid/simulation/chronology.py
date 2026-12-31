"""One-bar exit evidence. The runner remains the sole lifecycle walker.

Evidence mode assumes threshold crossings inside a bar are continuous (no
invented high/low sequence). Intrabar limit entry is reached from the favorable
side: an adverse stop beyond entry must then follow entry. A target does not
have that property. Only a subsequent close beyond it, with no stop conflict,
proves a target after entry, and that inference requires explicit opt-in.
"""

from dataclasses import dataclass

from invstid.simulation.spec import (
    AmbiguityPolicy,
    Direction,
    ExecutionPolicy,
    ExitPricePolicy,
    FillResult,
    FillType,
    TieBreakPolicy,
)


@dataclass(frozen=True)
class ExitDecision:
    reason: str
    price: float | None
    ambiguous: bool = False
    ambiguity_kind: str | None = None
    assumed: bool = False
    provenance: str = "range_touch"


def resolve_bar_exit(
    bar,
    fill: FillResult,
    stop: float,
    target: float,
    direction: Direction,
    policy: ExecutionPolicy,
    tie_break: TieBreakPolicy,
) -> ExitDecision | None:
    sign = Direction(direction).sign
    opening, close = float(bar["open"]), float(bar["close"])
    favorable = float(bar["high"] if sign == 1 else bar["low"])
    adverse = float(bar["low"] if sign == 1 else bar["high"])
    ht, hs = sign * (favorable - target) >= 0, sign * (adverse - stop) <= 0

    def uncertain(kind):
        # Explicit feasible-path branches, rather than an assumed single exit.
        # An entry-minute target alone can precede entry. The lower branch
        # continues; a competing adverse stop must follow the entry crossing.
        if policy.ambiguity == AmbiguityPolicy.FEASIBLE_LOWER:
            if kind == "ENTRY_TARGET_ORDER":
                return None
            return ExitDecision("SL", stop, True, kind, True, "feasible_lower_branch")
        if policy.ambiguity == AmbiguityPolicy.FEASIBLE_UPPER:
            return ExitDecision("TP", target, True, kind, True, "feasible_upper_branch")
        if policy.chronology == "legacy_range" or policy.ambiguity == AmbiguityPolicy.CALLER_TIE_BREAK:
            result = tie_break(stop, target)
            if result is not None:
                return ExitDecision(
                    result.exit_reason,
                    result.exit_price,
                    result.ambiguous if policy.chronology == "legacy_range" else True,
                    kind,
                    True,
                    "caller_tie_break_assumption",
                )
        elif policy.ambiguity == AmbiguityPolicy.CONSERVATIVE_STOP:
            return ExitDecision("SL", stop, True, kind, True, "conservative_stop_assumption")
        return ExitDecision("INTRABAR_UNRESOLVED", None, True, kind, False, "unobservable_order")

    evidence = policy.chronology == "ohlc_evidence"
    intrabar_entry = bar["timestamp_utc"] == fill.fill_time and fill.fill_type == FillType.INTRABAR_LIMIT
    if evidence and intrabar_entry:
        if ht:
            if not hs and policy.allow_close_proof and sign * (close - target) >= 0:
                return ExitDecision("TP", target, provenance="close_proves_post_entry_target")
            return uncertain("ENTRY_STOP_TARGET_ORDER" if hs else "ENTRY_TARGET_ORDER")
        if hs:
            return ExitDecision("SL", stop, provenance="entry_then_adverse_stop_crossing")
        return None

    if evidence:
        if sign * (opening - stop) <= 0:
            return ExitDecision(
                "SL",
                opening if policy.gap_exit_price == ExitPricePolicy.OPEN else stop,
                provenance="open_at_or_beyond_stop",
            )
        if sign * (opening - target) >= 0:
            return ExitDecision(
                "TP",
                opening if policy.gap_exit_price == ExitPricePolicy.OPEN else target,
                provenance="open_at_or_beyond_target",
            )
    if ht and hs:
        return uncertain("STOP_TARGET_ORDER")
    if ht:
        return ExitDecision("TP", target)
    if hs:
        return ExitDecision("SL", stop)
    return None
