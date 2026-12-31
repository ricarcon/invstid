"""Fast time-window slicing on a sorted management-timeframe DataFrame.

Generic infrastructure, not tied to any strategy: any strategy driving off a
finer management timeframe (for example 1-minute bars) needs to repeatedly window-slice a large,
sorted timestamp column once per candidate. A naive boolean mask
(`df[(df.ts >= a) & (df.ts <= b)]`) rescans the *entire* frame on every
call; with thousands of candidates against a 700k+ row frame that is
the dominant cost. `np.searchsorted` on a precomputed sorted array turns
each window lookup into O(log n + k) instead of O(n).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def timestamp_values(df: pd.DataFrame, column: str = "timestamp_utc") -> np.ndarray:
    """Precompute once per run and pass to the slice_* helpers below.

    `DataFrame.to_numpy()` on a tz-aware datetime column yields an
    `object` array of tz-aware Timestamps (not a true datetime64[ns]
    array), which np.searchsorted cannot compare against a tz-naive
    numpy.datetime64. Since every timestamp column in this codebase is
    UTC, converting to UTC and dropping the tz label (the underlying
    instant is unchanged) gives a real, fast-to-compare datetime64[ns]
    array."""
    idx = pd.DatetimeIndex(df[column])
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    return idx.to_numpy()


def _as_datetime64(ts: pd.Timestamp) -> np.datetime64:
    """pd.Timestamp -> numpy.datetime64, matching the UTC-naive
    convention `timestamp_values()` uses for `ts_values`."""
    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
    return ts.to_datetime64()


def slice_from(df: pd.DataFrame, ts_values: np.ndarray, start: pd.Timestamp) -> pd.DataFrame:
    """Rows with timestamp >= start."""
    idx = int(np.searchsorted(ts_values, _as_datetime64(start), side="left"))
    return df.iloc[idx:]


def slice_after(df: pd.DataFrame, ts_values: np.ndarray, after: pd.Timestamp, count: int) -> pd.DataFrame:
    """The first `count` rows with timestamp strictly > after."""
    idx = int(np.searchsorted(ts_values, _as_datetime64(after), side="right"))
    return df.iloc[idx : idx + count]


def slice_between(
    df: pd.DataFrame,
    ts_values: np.ndarray,
    start: pd.Timestamp,
    end: pd.Timestamp | None,
    end_inclusive: bool,
) -> pd.DataFrame:
    """Rows with timestamp >= start and (<= end if end_inclusive else < end).
    end=None means no upper bound."""
    start_idx = int(np.searchsorted(ts_values, _as_datetime64(start), side="left"))
    if end is None:
        end_idx = len(ts_values)
    elif end_inclusive:
        end_idx = int(np.searchsorted(ts_values, _as_datetime64(end), side="right"))
    else:
        end_idx = int(np.searchsorted(ts_values, _as_datetime64(end), side="left"))
    return df.iloc[start_idx:end_idx]
