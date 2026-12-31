"""Backtest a simple signal with SignalStrategy, then apply costs and summarise.

python examples/05_signal_strategy_backtest.py [--plot output/equity.png]

The strategy is a textbook moving-average crossover on synthetic data. It is
a demonstration of the simulation API, not a trading idea: on a random-walk
market any apparent edge is noise.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

import invstid
from invstid.simulation import (
    AmbiguityPolicy,
    CostModel,
    ExecutionPolicy,
    ExitPricePolicy,
    SignalStrategy,
    apply_costs,
    equity_curve,
    execution_metrics,
    execution_records_to_dataframe,
    performance_summary,
)


def crossover(bars: pd.DataFrame) -> pd.Series:
    """+1 while the 20-bar EMA is above the 80-bar EMA, -1 while below."""
    fast = bars["close"].ewm(span=20, adjust=False).mean()
    slow = bars["close"].ewm(span=80, adjust=False).mean()
    return np.sign(fast - slow).where(bars.index >= 80, 0)


def atr_stop(bars: pd.DataFrame) -> pd.Series:
    """Stop distance: 1.5 x the mean bar range of the last 14 bars (known at each close)."""
    return 1.5 * (bars["high"] - bars["low"]).rolling(14).mean()


def fmt(value) -> str:
    if value is None:
        return "n/a"
    return f"{value:,}" if isinstance(value, int) else f"{value:,.3f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plot", type=Path, help="write an equity-curve PNG to this path")
    args = parser.parse_args()

    bars = invstid.generate_ohlcv(20_000, seed=11)
    strategy = SignalStrategy("ema_cross", crossover, stop_distance=atr_stop, target_r=1.0, hold_bars=48)
    result = strategy.run(bars)
    records = execution_records_to_dataframe(result.executions)

    m = execution_metrics(result.executions)
    print(f"{len(bars):,} synthetic 5-minute bars; {m['candidates']} candidates, {m['filled']} filled")
    print("Dispositions:", records["status"].value_counts().to_dict())
    print("Exit reasons: ", records["exit_reason"].value_counts().to_dict())

    # A bar that touches both stop and target cannot be ordered from OHLC data.
    # The default policy books those as stops; the feasible-branch policies give
    # explicit lower and upper bounds on the outcome.
    bounds = {}
    for label, ambiguity in (("lower", AmbiguityPolicy.FEASIBLE_LOWER), ("upper", AmbiguityPolicy.FEASIBLE_UPPER)):
        policy = ExecutionPolicy.ohlc_evidence(gap_exit_price=ExitPricePolicy.OPEN, ambiguity=ambiguity)
        bounds[label] = execution_metrics(replace(strategy, execution_policy=policy).run(bars).executions)
    print(
        f"\nAmbiguous outcomes: {m['ambiguous_candidates']}. Net R across feasible orderings: "
        f"{bounds['lower']['policy_metrics']['net_r']:.2f} to {bounds['upper']['policy_metrics']['net_r']:.2f}"
    )

    costed = apply_costs(records, CostModel(commission_per_side=0.25, slippage_per_side=0.25))
    gross = performance_summary(costed, value="realized_r")
    net = performance_summary(costed, value="net_r")
    print("\n                      gross R      net R")
    for key in ("trades", "total", "mean", "win_rate", "profit_factor", "max_drawdown", "max_consecutive_losses"):
        print(f"  {key:<20} {fmt(gross[key]):>9} {fmt(net[key]):>10}")
    standard_error = gross["std"] / gross["trades"] ** 0.5
    print(f"\nStandard error of the mean gross R: {standard_error:.3f} (random-walk data: expect noise)")

    if args.plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(9, 3.5))
        equity_curve(costed, "realized_r").plot(ax=ax, label="gross R")
        equity_curve(costed, "net_r").plot(ax=ax, label="net R (after costs)")
        ax.axhline(0, color="0.6", lw=0.8)
        ax.set_title("EMA crossover on synthetic data (demonstration only)")
        ax.set_ylabel("cumulative R")
        ax.legend()
        fig.tight_layout()
        args.plot.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.plot, dpi=120)
        print(f"\nEquity curve written to {args.plot}")


if __name__ == "__main__":
    main()
