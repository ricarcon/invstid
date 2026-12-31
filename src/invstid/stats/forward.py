"""Forward outcomes: what happened after each bar.

For a horizon of ``h`` bars and each bar ``t``:

    forward_return_h = close[t+h] / close[t] - 1
    forward_mfe_h    = max(high[t+1 .. t+h]) / close[t] - 1
    forward_mae_h    = min(low[t+1 .. t+h])  / close[t] - 1
    forward_label_h  = +1 if forward_return_h > threshold,
                       -1 if forward_return_h < -threshold, else 0

Excursions are measured from the close of bar ``t`` (the moment an indicator
value computed on that bar is known) over the next ``h`` bars, and are
expressed for a long position: MFE is the best and MAE the worst move
(usually negative). For a short position, negate and swap them.

The last ``h`` bars have no complete forward window and get missing values.
These columns use future data by construction. They are outcomes to study,
never inputs to a model or signal evaluated at bar ``t``.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from invstid._validation import prepare_ohlcv

__all__ = ["add_forward_outcomes", "forward_columns"]


def forward_columns(horizon: int) -> list[str]:
    """Column names written by :func:`add_forward_outcomes` for one horizon."""
    return [f"forward_return_{horizon}", f"forward_label_{horizon}", f"forward_mfe_{horizon}", f"forward_mae_{horizon}"]


def _check_horizon(h) -> int:
    if isinstance(h, bool) or not isinstance(h, (int, np.integer)) or h < 1:
        raise ValueError("horizons must be positive integers")
    return int(h)


def add_forward_outcomes(df: pd.DataFrame, horizons: int | Iterable[int] = 5, threshold: float = 0.0) -> pd.DataFrame:
    """Return a copy of ``df`` with forward return, label, MFE and MAE columns.

    Parameters
    ----------
    df:
        OHLC bars with ``timestamp_utc``, ``high``, ``low`` and ``close``.
        Rows are normalized as for the indicators (sorted, de-duplicated).
    horizons:
        One horizon or several, in bars.
    threshold:
        Non-negative return threshold for the three-way label.
    """
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError("threshold must be finite and non-negative")
    hs = [_check_horizon(horizons)] if not isinstance(horizons, Iterable) else [_check_horizon(h) for h in horizons]
    if not hs:
        raise ValueError("at least one horizon is required")
    out = prepare_ohlcv(df, ["high", "low", "close"])
    close, high, low = out["close"], out["high"], out["low"]
    for h in hs:
        ret_col, label_col, mfe_col, mae_col = forward_columns(h)
        ret = close.shift(-h) / close - 1.0
        out[ret_col] = ret
        label = pd.Series(np.where(ret > threshold, 1, np.where(ret < -threshold, -1, 0)), index=out.index)
        out[label_col] = label.where(ret.notna()).astype("Int8")
        out[mfe_col] = high.rolling(h).max().shift(-h) / close - 1.0
        out[mae_col] = low.rolling(h).min().shift(-h) / close - 1.0
    return out
