"""Resting limit orders with a hand-built ExecutionSpec.

python examples/06_resting_limit_orders.py

A textbook breakout-pullback idea on synthetic data: when a bar closes at a
new 50-bar extreme, rest a limit order half a range back toward the breakout
level. The order expires after an hour, is cancelled if price runs one and a
half ranges further without it, and the stop is frozen at the moment of
detection. This exercises the parts of the engine SignalStrategy does not:
pending orders, barriers, expiration and the full disposition accounting.
It is a demonstration of the API, not a trading idea.
"""

from __future__ import annotations

import pandas as pd

import invstid
from invstid.simulation import (
    AmbiguityPolicy,
    BarrierSide,
    CandidateEvent,
    Direction,
    DurationSinceFillHorizon,
    ExecutionPolicy,
    ExecutionSpec,
    ExitPricePolicy,
    GapFillPolicy,
    OneAtATimePerFamily,
    PendingBarrier,
    PendingEndPolicy,
    PlannedGeometry,
    ReferenceExpiration,
    RestingLimitFill,
    absolute_stop,
    execution_metrics,
    execution_records_to_dataframe,
    risk_multiple_target,
    run,
)

BAR = pd.Timedelta(minutes=5)
LOOKBACK = 50


def breakout_candidates(bars: pd.DataFrame) -> list[CandidateEvent]:
    """A candidate when a bar closes beyond the previous LOOKBACK bars' extreme."""
    prior_high = bars["high"].rolling(LOOKBACK).max().shift(1)
    prior_low = bars["low"].rolling(LOOKBACK).min().shift(1)
    out = []
    for i in range(LOOKBACK + 14, len(bars)):
        close = bars.at[i, "close"]
        if close > prior_high.iat[i]:
            direction = Direction.LONG
        elif close < prior_low.iat[i]:
            direction = Direction.SHORT
        else:
            continue
        out.append(CandidateEvent(f"bo-{i}", bars.at[i, "timestamp_utc"] + BAR, i, direction=direction))
    return out


def reference_values(candidate: CandidateEvent, bars: pd.DataFrame) -> dict:
    """Values frozen at detection: they never change while the order rests."""
    i, sign = candidate.detected_index, candidate.direction.sign
    rng = float((bars["high"] - bars["low"]).iloc[i - 13 : i + 1].mean())
    close = float(bars.at[i, "close"])
    entry = close - sign * 0.5 * rng
    return {
        "entry_level": entry,
        "planned_stop": entry - sign * 1.5 * rng,
        "runaway_level": close + sign * 1.5 * rng,
        "expiry": candidate.detected_at + pd.Timedelta(hours=1),
    }


def main() -> None:
    bars = invstid.generate_ohlcv(20_000, seed=3)[["timestamp_utc", "open", "high", "low", "close"]]
    stop = absolute_stop("planned_stop")
    spec = ExecutionSpec(
        name="breakout_pullback",
        family_id="breakout_pullback",
        exit_timestamp_offset_minutes=5,
        eligibility=breakout_candidates,
        reference_values=reference_values,
        pre_entry_windows=[],
        fill_model=RestingLimitFill(
            gap_policy=GapFillPolicy.LIMIT_PRICE,
            barriers=(PendingBarrier("runaway", lambda c, r: r.values["runaway_level"], BarrierSide.FAVORABLE),),
            end_policy=PendingEndPolicy.REQUIRE_BOUNDARY,
            management_bar_minutes=5,
        ),
        stop_rule=stop,
        target_rule=risk_multiple_target(stop, 2.0),
        horizon_policy=DurationSinceFillHorizon(minutes=4 * 60, data_end_time=bars["timestamp_utc"].iloc[-1]),
        expiration_policy=ReferenceExpiration("expiry"),
        concurrency_policy=OneAtATimePerFamily("breakout_pullback"),
        execution_policy=ExecutionPolicy.ohlc_evidence(
            gap_exit_price=ExitPricePolicy.OPEN, ambiguity=AmbiguityPolicy.EXCLUDE
        ),
        planned_geometry=lambda c, r: PlannedGeometry(r.values["entry_level"], r.values["planned_stop"]),
    )
    result = run(bars, bars, spec, tie_break=lambda stop, target: None)
    records = execution_records_to_dataframe(result.executions)

    print(f"{len(records)} breakout candidates on {len(bars):,} synthetic 5-minute bars\n")
    print("Disposition of every candidate")
    print(records["status"].value_counts().to_string(), "\n")
    print("Fill types:", records["fill_type"].value_counts().to_dict())
    print("Exit reasons:", records["exit_reason"].value_counts().to_dict(), "\n")

    m = execution_metrics(result.executions, conservative_unresolved=True)
    print(f"filled {m['filled']}, resolved {m['resolved']}, unresolved {m['unresolved']}")
    print(f"net R (observed outcomes only)    {m['net_r']:8.2f}")
    print(f"net R (unresolved fills as -1R)   {m['conservative']['net_r']:8.2f}")
    print(f"mean R per resolved trade         {m['mean_r_resolved']:8.3f}")
    print(f"mean R per admitted fill          {m['mean_r_admitted']:8.3f}")
    r = records.loc[records["resolved"], "realized_r"]
    print(f"standard error of the mean R      {r.std(ddof=1) / len(r) ** 0.5:8.3f}  (random-walk data: expect noise)")

    sample = records.loc[records["resolved"], ["candidate_id", "direction", "fill_price", "stop", "target"]]
    print("\nFirst resolved orders")
    print(sample.join(records[["exit_reason", "exit_price", "realized_r"]]).head(5).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
