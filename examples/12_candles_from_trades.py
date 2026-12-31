"""Build candles from a stream of trades, validate them and aggregate them.

python examples/12_candles_from_trades.py

Synthetic trades arrive one at a time; a CandleBuilder turns them into
one-minute candles as they complete. The candles are validated and then
combined into five-minute candles on the same epoch-aligned grid. Finally a
custom provider streams the candles to an indicator, as a live feed would.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import invstid
from invstid.data import BarProvider, CandleBuilder, FrameBarProvider, aggregate_bars, normalize_bars, validate_bars


def synthetic_trades(n: int = 30_000, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    seconds = np.cumsum(rng.exponential(1.2, n))
    prices = np.round((4_500 + np.cumsum(rng.standard_t(4, n) * 0.15)) / 0.25) * 0.25
    return pd.DataFrame(
        {
            "timestamp_utc": pd.Timestamp("2024-05-06 13:30:00", tz="UTC") + pd.to_timedelta(seconds, unit="s"),
            "price": prices,
            "size": rng.integers(1, 10, n),
        }
    )


def main() -> None:
    trades = synthetic_trades()
    builder = CandleBuilder(60)
    candles = []
    for trade in trades.itertuples(index=False):
        completed = builder.on_trade(trade.price, trade.size, trade.timestamp_utc)
        if completed is not None:
            candles.append(completed)
    one_minute = pd.DataFrame(candles)
    print(f"{len(trades):,} trades -> {len(one_minute)} complete one-minute candles (the last one is still open)")
    print(one_minute.head(3), "\n")

    issues = validate_bars(one_minute, 60, tick_size=0.25)
    print(f"Validation issues: {len(issues)}")
    clean = normalize_bars(one_minute, 60, tick_size=0.25)
    five_minute = aggregate_bars(clean, 300, sum_columns=("trades",))
    print(five_minute.head(3), "\n")

    broken = one_minute.copy()
    broken.loc[5, "low"] = broken.loc[5, "high"] + 1
    print("A corrupted candle is reported, not silently fixed:")
    print(validate_bars(broken, 60).to_string(index=False), "\n")

    provider: BarProvider = FrameBarProvider(clean)
    atr = invstid.ATR(invstid.ATRConfig(length=14))
    values = [atr.update(bar.high, bar.low, bar.close) for bar in provider.stream()]
    print(f"Streaming ATR(14) after {len(values)} candles: {values[-1]:.3f}")


if __name__ == "__main__":
    main()
