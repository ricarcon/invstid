"""SESO (Slope Extremity Signal Oscillator): how unusual the trend EMA's slope is.

Definitions (defaults in brackets)::

    ema_t     = EMA(close, ema_length)                               [200, first-value seeded]
    slope_t   = least-squares slope of the last ``slope_length`` EMA values
                against 0, 1, ..., slope_length - 1                  [20]
    z_t       = (slope_t - mean_W(slope)) / popstd_W(slope)          [W = window_size = 50]
                (0 when the window is flat)

The slope is in price units per bar. SESO is undefined until
``slope_length + window_size - 1`` bars have been seen.

:class:`SESO` is a streaming implementation: call :meth:`SESO.update` once per
bar in chronological order. :func:`add_seso_features` applies it to a
DataFrame.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from statistics import mean, pstdev

import numpy as np
import pandas as pd

from invstid._validation import prepare_ohlcv

__all__ = ["SESO", "SESOConfig", "add_seso_features", "linear_regression_slope"]


@dataclass(frozen=True)
class SESOConfig:
    """Parameters for :class:`SESO` and :func:`add_seso_features`."""

    ema_length: int = 200
    slope_length: int = 20
    window_size: int = 50
    eps_std: float = 1e-12

    def __post_init__(self) -> None:
        if self.ema_length <= 0:
            raise ValueError("ema_length must be > 0")
        if self.slope_length <= 1:
            raise ValueError("slope_length must be > 1")
        if self.window_size <= 1:
            raise ValueError("window_size must be > 1")


def linear_regression_slope(values: list[float]) -> float | None:
    """Least-squares slope of ``values`` against their positions 0, 1, ..., n - 1.

    Returns ``None`` for fewer than two values.
    """
    n = len(values)
    if n < 2:
        return None
    mean_x = (n - 1) / 2.0
    mean_y = sum(values) / n
    num = 0.0
    den = 0.0
    for i, y in enumerate(values):
        dx = i - mean_x
        num += dx * (y - mean_y)
        den += dx * dx
    return num / den


class SESO:
    """Streaming SESO. One instance per instrument and timeframe."""

    def __init__(self, config: SESOConfig | None = None) -> None:
        self.config = config or SESOConfig()
        self.reset()

    def reset(self) -> None:
        """Clear all state."""
        cfg = self.config
        self._ema: float | None = None
        self._emas: deque[float] = deque(maxlen=cfg.slope_length)
        self._slopes: deque[float] = deque(maxlen=cfg.window_size)
        self.last_ema: float | None = None
        self.last_slope: float | None = None

    def update(self, close: float) -> float | None:
        """Consume one close and return the slope z-score, or ``None`` during warm-up."""
        if isinstance(close, bool) or not isinstance(close, (int, float, np.integer, np.floating)):
            raise TypeError("close must be numeric")
        cfg = self.config
        price = float(close)
        alpha = 2.0 / (cfg.ema_length + 1.0)
        self._ema = price if self._ema is None else alpha * price + (1.0 - alpha) * self._ema
        self._emas.append(self._ema)
        self.last_ema = self._ema
        self.last_slope = None
        if len(self._emas) < cfg.slope_length:
            return None
        slope = linear_regression_slope(list(self._emas))
        self.last_slope = slope
        self._slopes.append(slope)
        if len(self._slopes) < cfg.window_size:
            return None
        mu = mean(self._slopes)
        sigma = pstdev(self._slopes)
        if sigma < cfg.eps_std:
            return 0.0
        return (slope - mu) / sigma


def add_seso_features(df: pd.DataFrame, config: SESOConfig | None = None) -> pd.DataFrame:
    """Return a copy of ``df`` with ``seso_ema``, ``seso_slope`` and ``seso_z``.

    Required columns: ``timestamp_utc``, ``close``. A bar with a missing close
    is skipped (its outputs are NaN) and does not update the indicator state.
    """
    out = prepare_ohlcv(df, ["close"])
    indicator = SESO(config)
    n = len(out)
    ema = np.full(n, np.nan)
    slope = np.full(n, np.nan)
    z = np.full(n, np.nan)
    closes = out["close"].to_numpy()
    for i in range(n):
        if np.isnan(closes[i]):
            continue
        value = indicator.update(float(closes[i]))
        ema[i] = indicator.last_ema
        if indicator.last_slope is not None:
            slope[i] = indicator.last_slope
        if value is not None:
            z[i] = value
    out["seso_ema"] = ema
    out["seso_slope"] = slope
    out["seso_z"] = z
    return out
