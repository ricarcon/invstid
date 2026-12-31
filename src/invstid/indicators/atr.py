"""ATR (Average True Range): typical bar range including gaps.

Definitions (defaults in brackets)::

    tr_t     = high_t - low_t                                         (first bar)
    tr_t     = max(high_t - low_t, |high_t - close_{t-1}|, |low_t - close_{t-1}|)
    atr_t    = mean(tr over the first ``length`` bars)                [14]
    atr_t    = (atr_{t-1} * (length - 1) + tr_t) / length             (Wilder smoothing)

With ``wilder=False`` the ATR is the simple moving average of the last
``length`` true ranges instead. ATR is undefined until ``length`` true ranges
exist.

ATR is not one of the seven core indicators: it is a scale (in price units)
for normalizing other quantities, such as leg sizes in :mod:`invstid.legs`.

:class:`ATR` is a streaming implementation: call :meth:`ATR.update` once per
bar in chronological order. :func:`add_atr_features` applies it to a
DataFrame.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
import pandas as pd

from invstid._validation import prepare_ohlcv

__all__ = ["ATR", "ATRConfig", "add_atr_features"]


@dataclass(frozen=True)
class ATRConfig:
    """Parameters for :class:`ATR` and :func:`add_atr_features`."""

    length: int = 14
    wilder: bool = True

    def __post_init__(self) -> None:
        if int(self.length) != self.length or self.length < 1:
            raise ValueError("length must be a positive integer")


class ATR:
    """Streaming ATR. One instance per instrument and timeframe."""

    def __init__(self, config: ATRConfig | None = None) -> None:
        self.config = config or ATRConfig()
        self.reset()

    def reset(self) -> None:
        """Clear all state."""
        self._true_ranges: deque[float] = deque(maxlen=self.config.length)
        self._prev_close: float | None = None
        self._atr: float | None = None
        self.last_true_range: float | None = None

    @property
    def value(self) -> float | None:
        """The current ATR, or ``None`` during warm-up."""
        return self._atr

    def update(self, high: float, low: float, close: float) -> float | None:
        """Consume one bar and return the ATR, or ``None`` during warm-up."""
        length = self.config.length
        high, low, close = float(high), float(low), float(close)
        if self._prev_close is None:
            tr = high - low
        else:
            tr = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
        self._true_ranges.append(tr)
        self.last_true_range = tr
        if self.config.wilder:
            if self._atr is None:
                if len(self._true_ranges) == length:
                    self._atr = sum(self._true_ranges) / length
            else:
                self._atr = (self._atr * (length - 1) + tr) / length
        elif len(self._true_ranges) == length:
            self._atr = sum(self._true_ranges) / length
        self._prev_close = close
        return self._atr


def add_atr_features(df: pd.DataFrame, config: ATRConfig | None = None) -> pd.DataFrame:
    """Return a copy of ``df`` with ``atr_true_range`` and ``atr``.

    Required columns: ``timestamp_utc``, ``high``, ``low``, ``close``. A bar
    with a missing price is skipped (its outputs are NaN) and does not update
    the indicator state.
    """
    out = prepare_ohlcv(df, ["high", "low", "close"])
    indicator = ATR(config)
    n = len(out)
    true_range = np.full(n, np.nan)
    atr = np.full(n, np.nan)
    highs = out["high"].to_numpy()
    lows = out["low"].to_numpy()
    closes = out["close"].to_numpy()
    for i in range(n):
        if np.isnan(highs[i]) or np.isnan(lows[i]) or np.isnan(closes[i]):
            continue
        value = indicator.update(highs[i], lows[i], closes[i])
        true_range[i] = indicator.last_true_range
        if value is not None:
            atr[i] = value
    out["atr_true_range"] = true_range
    out["atr"] = atr
    return out
