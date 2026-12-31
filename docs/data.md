# Data: providers, candles and bar hygiene

`invstid.data` holds the plumbing between a data source and the research
code: an interface for sources of bars, a builder that turns trades into
candles, and checks that bars are clean before they are used. INVSTID ships
**no** broker or vendor clients and **no** market data; you connect your own
source through the interface.

```python
from invstid.data import (
    BarProvider,
    CandleBuilder,
    SyntheticBarProvider,
    aggregate_bars,
    build_candles,
    normalize_bars,
    validate_bars,
)
```

## Providers

A `BarProvider` yields `Bar` records (`timestamp_utc`, `open`, `high`,
`low`, `close`, `volume`) oldest first from `stream()`, and collects them
with `to_frame()`. Research code written against the interface runs
unchanged on any source.

| Provider | Source |
| --- | --- |
| `FrameBarProvider(frame)` | A DataFrame with `timestamp_utc` and OHLCV columns (validated and sorted; rows with a missing price skipped) |
| `CSVBarProvider(path)` | A CSV file with the same columns |
| `SyntheticBarProvider(n, market=..., seed=...)` | `invstid.generate_ohlcv` |

To connect another source, subclass `BarProvider` and implement `stream()`:

```python
import pandas as pd

from invstid.data import Bar, BarProvider


class MyProvider(BarProvider):
    def __init__(self, rows):
        self.rows = rows  # e.g. records from your own database

    def stream(self):
        for row in self.rows:
            yield Bar(pd.Timestamp(row["t"], tz="UTC"), row["o"], row["h"], row["l"], row["c"], row["v"])


frame = MyProvider([{"t": "2024-01-02 14:30", "o": 1.0, "h": 1.2, "l": 0.9, "c": 1.1, "v": 10.0}]).to_frame()
```

## Candles from trades

`CandleBuilder(bar_seconds)` aggregates trades into candles on a fixed grid
measured from the Unix epoch: with `bar_seconds=120` every candle opens at a
whole multiple of two minutes since 1970-01-01 00:00 UTC.

```python
builder = CandleBuilder(60)
for price, size, ts in trades:  # in chronological order
    candle = builder.on_trade(price, size, ts)
    if candle is not None:
        ...  # a completed candle: dict with timestamp_utc, open, high, low, close, volume, trades
last = builder.flush()  # the open candle, possibly incomplete
```

- A candle is emitted when the first trade of a *later* candle arrives; only
  then is it known to be complete. `build_candles(trades, bar_seconds)` does
  the same for a frame of trades and omits the last candle unless
  `include_last=True`.
- Intervals without trades produce no candle.
- Trades with a missing timestamp, or a missing, NaN or infinite price, are
  ignored. Naive timestamps are taken to be UTC. Sub-second parts are
  discarded when the grid is computed.
- Trades must arrive in time order. A trade earlier than the open candle is
  added to it, as in the original implementation; the builder does not
  reorder or reject late trades.

## Validation and normalization

`validate_bars(bars, bar_seconds, now=None, tick_size=None)` returns every
rule each bar breaks, one row per issue (`row`, `timestamp_utc`, `issue`,
`detail`); an empty frame means the bars are clean.

| Issue | Rule |
| --- | --- |
| `timestamp` | The timestamp is present and parseable |
| `boundary` | The bar opens on its grid: a whole multiple of `bar_seconds` since the epoch |
| `duplicate` | No earlier bar has the same timestamp |
| `incomplete` | The interval has closed: open + `bar_seconds` ≤ `now` (only with `now`) |
| `volume` | Volume is present and non-negative |
| `ohlc` | All prices present, low ≤ open ≤ high and low ≤ close ≤ high |
| `off_grid` | Each price is a whole number of ticks within 1e-8 ticks (only with `tick_size`) |

`normalize_bars` returns a sorted, typed copy with a `close_time_utc`
column, or raises `BarValidationError` (with the issues in `.issues`). It
never repairs a bar: a corrupted bar is reported, not silently fixed.

## Aggregation

`aggregate_bars(bars, target_seconds, sum_columns=())` combines bars into
epoch-aligned longer bars: first open, highest high, lowest low, last close,
summed volume, the sum of each column in `sum_columns` (for example a trade
count) and `bar_count`, the number of bars combined. Intervals without bars
are omitted; an interval with only some of its bars is still produced, so
check `bar_count` if completeness matters.

## Validation

The candle builder, the 1-minute-to-2-minute aggregation and the bar rules
reproduce the original implementations exactly on synthetic trades and bars;
see [validation](validation.md).
