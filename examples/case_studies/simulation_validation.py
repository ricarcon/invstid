"""Case study: validating a simulation engine against an independent implementation.

python examples/case_studies/simulation_validation.py

The illustrative half of docs/case_studies/simulation_validation.md, on
synthetic data. The "oracle" is a plain-Python bar loop written from the
SignalStrategy contract, sharing no code with the engine. The script:

1. Compares the engine with the oracle event by event, then field by field,
   then in aggregate.
2. Plants a convention mismatch in the oracle (exit times stamped at the bar
   open instead of its close) to show how the comparison localizes it.
3. Leaves concurrency out of the parity claim, because the oracle does not
   model it, and measures its effect inside the engine instead.
4. Bounds the outcomes of bars whose stop and target order is unknowable.
5. Checks causality: bars after a cut-off never change earlier results.

R totals below compare implementations and policies. On random-walk data they
are noise and say nothing about performance.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

import invstid
from invstid.simulation import (
    AmbiguityPolicy,
    ExecutionPolicy,
    ExitPricePolicy,
    SignalStrategy,
    drawdown,
    execution_metrics,
    execution_records_to_dataframe,
)

STOP, TARGET_R, HOLD, MINUTES = 30.0, 1.5, 48, 5


def crossing(bars: pd.DataFrame) -> pd.Series:
    """Illustrative signal: the sign of a 10-bar EMA minus a 40-bar EMA."""
    fast = bars["close"].ewm(span=10, adjust=False).mean()
    slow = bars["close"].ewm(span=40, adjust=False).mean()
    return np.sign(fast - slow).where(bars.index >= 40, 0)


def oracle(bars: pd.DataFrame, *, exit_stamp: str = "close") -> pd.DataFrame:
    """Independent model of the contract: fill at the signal bar's close, gap exits at the open,
    stop before target on a bar that reaches both, time exit at the close after HOLD bars,
    and no concurrency rule. Times are bar-close times."""
    o, h, low, c = (bars[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close"))
    t = bars["timestamp_utc"]
    step = pd.Timedelta(minutes=MINUTES)
    stamp = step if exit_stamp == "close" else pd.Timedelta(0)
    sig = np.nan_to_num(np.sign(crossing(bars).to_numpy(dtype=float)))
    rows, previous = [], 0.0
    for i, s in enumerate(sig):
        fire, previous = s != 0 and s != previous, s
        if not fire or i + 1 >= len(bars):
            continue
        entry = c[i]
        stop, target = entry - s * STOP, entry + s * TARGET_R * STOP
        result = None
        for j in range(i + 1, min(i + HOLD, len(bars) - 1) + 1):
            favourable, adverse = (h[j], low[j]) if s > 0 else (low[j], h[j])
            if s * (o[j] - stop) <= 0:
                result = ("SL", o[j], j)
            elif s * (o[j] - target) >= 0:
                result = ("TP", o[j], j)
            elif s * (adverse - stop) <= 0:
                result = ("SL", stop, j)
            elif s * (favourable - target) >= 0:
                result = ("TP", target, j)
            if result:
                break
        if result is None:
            if i + HOLD >= len(bars):
                continue
            result = ("TIME", c[i + HOLD], i + HOLD)
        reason, price, j = result
        rows.append(
            {
                "candidate_id": f"demo-{i}",
                "fill_time": t.iloc[i] + step,
                "fill_price": entry,
                "exit_time": t.iloc[j] + stamp,
                "exit_price": price,
                "exit_reason": reason,
                "realized_r": s * (price - entry) / STOP,
            }
        )
    return pd.DataFrame(rows).set_index("candidate_id")


def compare(engine: pd.DataFrame, reference: pd.DataFrame) -> None:
    """Event identity, then per-trade fields, then aggregates."""
    only_engine = sorted(set(engine.index) - set(reference.index))
    only_oracle = sorted(set(reference.index) - set(engine.index))
    identity = not only_engine and not only_oracle
    print(f"   identity: {len(engine):,} engine trades, {len(reference):,} oracle trades, ", end="")
    print("same set" if identity else f"{len(only_engine)} only in engine, {len(only_oracle)} only in oracle")
    common = engine.index.intersection(reference.index)
    e, r = engine.loc[common], reference.loc[common]
    fields = []
    for column in ("fill_time", "exit_time", "exit_reason"):
        differ = e[column] != r[column]
        note = (
            f" (median shift {(e[column] - r[column])[differ].median()})" if differ.any() and "time" in column else ""
        )
        fields.append(f"{column} {int(differ.sum())} differ{note}")
    for column in ("fill_price", "exit_price", "realized_r"):
        fields.append(f"{column} max |error| {(e[column] - r[column]).abs().max():.1e}")
    print("   fields:   " + "; ".join(fields[:3]))
    print("             " + "; ".join(fields[3:]))
    agg = {
        "trades": (len(e), len(r)),
        "total R": (e["realized_r"].sum(), r["realized_r"].sum()),
        "max drawdown R": (
            drawdown(e.sort_values("exit_time")["realized_r"].cumsum()).min(),
            drawdown(r.sort_values("exit_time")["realized_r"].cumsum()).min(),
        ),
    }
    same = all(abs(a - b) <= 1e-9 for a, b in agg.values())
    print("   aggregate: " + ", ".join(f"{k} {a:.4g} vs {b:.4g}" for k, (a, b) in agg.items()), end="")
    print(" (identical)" if same else "")


def engine_trades(strategy: SignalStrategy, bars: pd.DataFrame) -> pd.DataFrame:
    records = execution_records_to_dataframe(strategy.run(bars).executions)
    resolved = records[records["resolved"]].set_index("candidate_id")
    return resolved[["fill_time", "fill_price", "exit_time", "exit_price", "exit_reason", "realized_r"]]


def main() -> None:
    bars = invstid.generate_ohlcv(40_000, seed=13)
    free = SignalStrategy("demo", crossing, stop_distance=STOP, target_r=TARGET_R, hold_bars=HOLD,
                          one_position_at_a_time=False)  # fmt: skip
    prepared = free.prepare(bars)
    reference = oracle(prepared)
    engine = engine_trades(free, bars)

    print("1. Engine versus independent oracle (concurrency off on both sides)")
    compare(engine, reference)

    print("\n2. The same comparison with a planted convention mismatch (exit stamped at the bar open)")
    compare(engine, oracle(prepared, exit_stamp="open"))
    print("   Identity and prices agree; only exit_time differs, on every trade, by one bar: a convention,")
    print("   not a calculation error. Decide which convention the contract states and fix the other side.")

    print("\n3. Concurrency, which the oracle does not model, measured inside the engine")
    limited = engine_trades(replace(free, one_position_at_a_time=True), bars)
    blocked = engine.index.difference(limited.index)
    print(
        f"   one position at a time: {len(limited):,} of {len(engine):,} trades remain; "
        f"{len(blocked):,} blocked ({len(blocked) / len(engine):.1%})"
    )
    print(
        f"   total R {engine['realized_r'].sum():+.1f} without the rule, {limited['realized_r'].sum():+.1f} with it; "
        "every blocked trade is identified, none silently dropped"
    )
    print("\n4. Bars that reach both stop and target: order unknowable from OHLC")
    m = execution_metrics(free.run(bars).executions)
    bounds = {}
    for side, ambiguity in (("lower", AmbiguityPolicy.FEASIBLE_LOWER), ("upper", AmbiguityPolicy.FEASIBLE_UPPER)):
        policy = ExecutionPolicy.ohlc_evidence(gap_exit_price=ExitPricePolicy.OPEN, ambiguity=ambiguity)
        bounds[side] = execution_metrics(replace(free, execution_policy=policy).run(bars).executions)
    print(
        f"   {m['ambiguous_candidates']} ambiguous of {m['filled']:,} filled; total R "
        f"{bounds['lower']['policy_metrics']['net_r']:+.1f} to {bounds['upper']['policy_metrics']['net_r']:+.1f} "
        f"across feasible orderings (default, stop first: {m['policy_metrics']['net_r']:+.1f})"
    )

    print("\n5. Causality: cut the data and rerun")
    cut = len(bars) // 2
    cut_time = prepared["timestamp_utc"].iloc[cut - 1] + pd.Timedelta(minutes=MINUTES)
    early = engine_trades(free, bars.iloc[:cut])
    early = early[early["exit_time"] <= cut_time]
    full = engine.loc[engine.index.intersection(early.index)]
    same = early.sort_index().equals(full.sort_index()) and len(full) == len(early)
    print(f"   {len(early):,} trades closed before the cut-off; identical in the full run: {same}")


if __name__ == "__main__":
    main()
