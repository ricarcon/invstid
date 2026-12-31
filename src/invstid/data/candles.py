"""Build OHLCV candles from a stream of trades (ticks).

Candles are aligned to a fixed grid measured from the Unix epoch: with
``bar_seconds=120`` every candle opens at a whole multiple of two minutes
since 1970-01-01 00:00 UTC. A trade belongs to the candle whose interval
``[open, open + bar_seconds)`` contains its timestamp.

A candle is emitted when the first trade of a *later* candle arrives, because
only then is it known to be complete. Intervals with no trades produce no
candle, and the last candle stays open until :meth:`CandleBuilder.flush` is
called. Trades with a missing timestamp or a missing, NaN or infinite price
are ignored. Trades must arrive in chronological order; a trade earlier than
the open candle is added to it, as in the original implementation.
"""

from __future__ import annotations

import math
from datetime import datetime

import pandas as pd

from invstid._validation import TIMESTAMP_COLUMN

__all__ = ["CandleBuilder", "build_candles", "floor_to_grid"]


def _as_utc(ts: datetime | pd.Timestamp | str) -> pd.Timestamp:
    value = pd.Timestamp(ts)
    return value.tz_localize("UTC") if value.tzinfo is None else value.tz_convert("UTC")


def floor_to_grid(ts: datetime | pd.Timestamp | str, step_seconds: int) -> pd.Timestamp:
    """The start of the epoch-aligned ``step_seconds`` interval containing ``ts`` (UTC).

    Naive timestamps are taken to be UTC. Sub-second parts are discarded
    before flooring, as in the original implementation.
    """
    step = int(step_seconds)
    if step < 1:
        raise ValueError("step_seconds must be >= 1")
    epoch = int(_as_utc(ts).timestamp())
    return pd.Timestamp(epoch // step * step, unit="s", tz="UTC")


class CandleBuilder:
    """Aggregate trades into epoch-aligned candles of ``bar_seconds``."""

    def __init__(self, bar_seconds: int = 120) -> None:
        if int(bar_seconds) != bar_seconds or bar_seconds < 1:
            raise ValueError("bar_seconds must be a positive integer")
        self.bar_seconds = int(bar_seconds)
        self.reset()

    def reset(self) -> None:
        """Discard the open candle."""
        self._start: pd.Timestamp | None = None
        self._open = self._high = self._low = self._close = math.nan
        self._volume = 0.0
        self._trades = 0

    @staticmethod
    def _bad_price(price: object) -> bool:
        if price is None:
            return True
        try:
            value = float(price)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return True
        return math.isnan(value) or math.isinf(value)

    def _candle(self) -> dict[str, object]:
        return {
            TIMESTAMP_COLUMN: self._start,
            "open": self._open,
            "high": self._high,
            "low": self._low,
            "close": self._close,
            "volume": self._volume,
            "trades": self._trades,
        }

    def _start_candle(self, ts: pd.Timestamp, price: float, size: float) -> None:
        self._start = floor_to_grid(ts, self.bar_seconds)
        self._open = self._high = self._low = self._close = price
        self._volume = size
        self._trades = 1

    def on_trade(self, price: float, size: float, timestamp: datetime | pd.Timestamp | str | None) -> dict | None:
        """Add one trade. Returns the previous candle when this trade starts a new one, else ``None``.

        A returned candle is a dict with ``timestamp_utc`` (the candle's
        opening time), ``open``, ``high``, ``low``, ``close``, ``volume`` and
        ``trades`` (the number of trades in it).
        """
        if timestamp is None or self._bad_price(price):
            return None
        ts = _as_utc(timestamp)
        p = float(price)
        s = float(size)
        if self._start is None:
            self._start_candle(ts, p, s)
            return None
        boundary = self._start + pd.Timedelta(seconds=self.bar_seconds)
        if ts >= boundary:
            out = self._candle()
            self._start_candle(ts, p, s)
            return out
        self._high = max(self._high, p)
        self._low = min(self._low, p)
        self._close = p
        self._volume += s
        self._trades += 1
        return None

    def flush(self) -> dict | None:
        """Return the open candle, which may be incomplete, and reset; ``None`` if there is none."""
        if self._start is None:
            return None
        out = self._candle()
        self.reset()
        return out


def build_candles(
    trades: pd.DataFrame,
    bar_seconds: int,
    *,
    price: str = "price",
    size: str = "size",
    include_last: bool = False,
) -> pd.DataFrame:
    """Candles for a frame of trades with ``timestamp_utc``, ``price`` and ``size`` columns.

    Trades are processed in row order, which should be chronological. The
    last candle is included only with ``include_last=True``, because it may be
    incomplete.
    """
    missing = sorted({TIMESTAMP_COLUMN, price, size} - set(trades.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    builder = CandleBuilder(bar_seconds)
    rows = []
    timestamps = pd.to_datetime(trades[TIMESTAMP_COLUMN], utc=True)
    for ts, p, s in zip(timestamps, trades[price], trades[size], strict=True):
        candle = builder.on_trade(p, s, None if pd.isna(ts) else ts)
        if candle is not None:
            rows.append(candle)
    if include_last:
        last = builder.flush()
        if last is not None:
            rows.append(last)
    columns = [TIMESTAMP_COLUMN, "open", "high", "low", "close", "volume", "trades"]
    out = pd.DataFrame(rows, columns=columns)
    out[TIMESTAMP_COLUMN] = pd.to_datetime(out[TIMESTAMP_COLUMN], utc=True)
    out["trades"] = out["trades"].astype("int64")
    return out
