"""Rolling-series primitives that mirror TradingView Pine Script built-ins.

The indicators in this package were first written in Pine Script and then
translated to Python. These helpers reproduce the semantics the translations
depend on, including warm-up and missing-value behaviour, so that every
indicator uses one audited definition of each primitive.

Two exponential moving average seeding conventions are used by the original
indicator definitions and are both kept:

* :func:`ema_first_value_seed` starts from the first non-missing input value.
* :func:`ema_sma_seed` starts from the simple average of the first ``length``
  non-missing input values and is undefined before that.

Changing the convention changes the early (warm-up) values of an indicator, so
each indicator documents which one it uses.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = [
    "ema_first_value_seed",
    "ema_sma_seed",
    "floor_max",
    "percent_rank",
    "rolling_mean",
    "rolling_population_std",
    "rolling_sum",
    "zscore",
]


def _check_length(length: int) -> None:
    if int(length) != length or length < 1:
        raise ValueError(f"length must be a positive integer, got {length!r}")


def rolling_mean(series: pd.Series, length: int) -> pd.Series:
    """Simple moving average; undefined until ``length`` observations exist."""
    _check_length(length)
    return series.astype(float).rolling(window=length, min_periods=length).mean()


def rolling_sum(series: pd.Series, length: int) -> pd.Series:
    """Rolling sum; undefined until ``length`` observations exist."""
    _check_length(length)
    return series.astype(float).rolling(window=length, min_periods=length).sum()


def rolling_population_std(series: pd.Series, length: int) -> pd.Series:
    """Rolling population standard deviation (``ddof=0``), as Pine ``ta.stdev``."""
    _check_length(length)
    return series.astype(float).rolling(window=length, min_periods=length).std(ddof=0)


def zscore(series: pd.Series, length: int) -> pd.Series:
    """Rolling z-score with population standard deviation.

    Returns NaN while the window is incomplete and where the standard
    deviation is zero.
    """
    mean = rolling_mean(series, length)
    std = rolling_population_std(series, length)
    values = np.where(
        std.notna() & (std != 0.0),
        (series.astype(float) - mean) / std,
        np.nan,
    )
    return pd.Series(values, index=series.index, dtype=float)


def floor_max(series: pd.Series, floor: float) -> pd.Series:
    """Element-wise ``max(series, floor)`` that keeps missing values missing."""
    values = series.astype(float)
    return pd.Series(
        np.where(values.notna(), np.maximum(values, floor), np.nan),
        index=series.index,
        dtype=float,
    )


def ema_first_value_seed(series: pd.Series, length: int) -> pd.Series:
    """Exponential moving average seeded with the first non-missing value.

    ``alpha = 2 / (length + 1)``. Before the first non-missing value the
    result is NaN; afterwards a missing input carries the previous value.
    """
    _check_length(length)
    values = series.astype(float).to_numpy()
    result = np.full(len(values), np.nan, dtype=float)
    alpha = 2.0 / (length + 1.0)
    ema: float | None = None
    for i, value in enumerate(values):
        if np.isnan(value):
            if ema is not None:
                result[i] = ema
            continue
        ema = float(value) if ema is None else alpha * float(value) + (1.0 - alpha) * ema
        result[i] = ema
    return pd.Series(result, index=series.index, dtype=float)


def ema_sma_seed(series: pd.Series, length: int) -> pd.Series:
    """Exponential moving average seeded with a simple average.

    The first defined value is the mean of the first ``length`` non-missing
    inputs, placed at the position of the ``length``-th non-missing input.
    Afterwards ``ema = alpha * x + (1 - alpha) * ema`` with
    ``alpha = 2 / (length + 1)``; a missing input carries the previous value.
    """
    _check_length(length)
    values = series.astype(float).to_numpy()
    result = np.full(len(values), np.nan, dtype=float)
    valid = np.flatnonzero(~np.isnan(values))
    if len(valid) < length:
        return pd.Series(result, index=series.index, dtype=float)

    seed_pos = int(valid[length - 1])
    ema = float(pd.Series(values[valid[:length]]).mean())
    result[seed_pos] = ema
    alpha = 2.0 / (length + 1.0)
    for i in range(seed_pos + 1, len(values)):
        value = values[i]
        if not np.isnan(value):
            ema = alpha * float(value) + (1.0 - alpha) * ema
        result[i] = ema
    return pd.Series(result, index=series.index, dtype=float)


def percent_rank(series: pd.Series, length: int) -> pd.Series:
    """Percentage of the trailing window that is less than or equal to the current value.

    The window holds the current value and up to ``length - 1`` previous
    values; missing values in the window are ignored. The result lies in
    ``(0, 100]`` and is NaN where the current value is missing.
    """
    _check_length(length)
    values = series.astype(float).to_numpy()
    output = np.full(len(values), np.nan, dtype=float)
    for i, source in enumerate(values):
        if np.isnan(source):
            continue
        history = values[max(0, i - length + 1) : i + 1]
        valid = history[~np.isnan(history)]
        output[i] = 100.0 * float(np.sum(source >= valid)) / len(valid)
    return pd.Series(output, index=series.index, dtype=float)
