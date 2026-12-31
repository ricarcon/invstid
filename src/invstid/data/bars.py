"""Validate, normalize and aggregate OHLCV bars.

:func:`validate_bars` checks a frame of bars against the rules a clean bar
must satisfy, and :func:`normalize_bars` returns a clean, typed copy or raises
:class:`BarValidationError`. The rules (each reported under its name):

``timestamp``
    the timestamp is present and parseable;
``boundary``
    the bar opens on its interval's grid, a whole multiple of ``bar_seconds``
    since 1970-01-01 00:00 UTC;
``duplicate``
    no other bar has the same opening time;
``incomplete``
    the bar's interval has closed: ``open time + bar_seconds <= now``
    (checked only when ``now`` is given);
``volume``
    volume is present and non-negative;
``ohlc``
    every price is present and ``low <= open <= high`` and
    ``low <= close <= high``;
``off_grid``
    every price is a whole number of ticks (checked only when ``tick_size``
    is given; see :func:`price_on_grid`).

:func:`aggregate_bars` combines bars into longer epoch-aligned bars: the
first open, the highest high, the lowest low, the last close and the summed
volume of the bars in each interval.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from invstid._validation import TIMESTAMP_COLUMN

__all__ = [
    "BarValidationError",
    "aggregate_bars",
    "normalize_bars",
    "price_on_grid",
    "validate_bars",
]

_OHLC = ("open", "high", "low", "close")
_ISSUE_COLUMNS = ["row", TIMESTAMP_COLUMN, "issue", "detail"]


class BarValidationError(ValueError):
    """Raised by :func:`normalize_bars` when bars break a rule. ``issues`` lists them."""

    def __init__(self, issues: pd.DataFrame) -> None:
        self.issues = issues
        first = issues.iloc[0]
        super().__init__(f"{len(issues)} bar issue(s); first: row {first['row']} {first['issue']} ({first['detail']})")


def price_on_grid(price: float, tick_size: float, *, tolerance: float = 1e-8) -> bool:
    """Whether ``price`` is a whole number of ``tick_size`` ticks, within ``tolerance`` ticks.

    Any price is on the grid when ``tick_size <= 0``.
    """
    if tick_size <= 0:
        return True
    ticks = price / tick_size
    return math.isclose(ticks, round(ticks), rel_tol=0.0, abs_tol=tolerance)


def _check_seconds(bar_seconds: int, name: str = "bar_seconds") -> int:
    if int(bar_seconds) != bar_seconds or bar_seconds < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(bar_seconds)


def _epoch_seconds(timestamps: pd.Series) -> np.ndarray:
    """Whole seconds since the epoch; fractional seconds are kept as a fraction."""
    delta = timestamps - pd.Timestamp("1970-01-01", tz="UTC")
    return delta.dt.total_seconds().to_numpy()


def validate_bars(
    bars: pd.DataFrame,
    bar_seconds: int,
    *,
    now: pd.Timestamp | str | None = None,
    tick_size: float | None = None,
) -> pd.DataFrame:
    """Every rule each bar breaks, as a frame with ``row``, ``timestamp_utc``, ``issue`` and ``detail``.

    ``row`` is the position of the bar in ``bars``. An empty frame means all
    bars are clean. Naive timestamps are taken to be UTC.
    """
    step = _check_seconds(bar_seconds)
    missing = sorted({TIMESTAMP_COLUMN, *_OHLC, "volume"} - set(bars.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    issues: list[tuple[int, object, str, str]] = []
    timestamps = pd.to_datetime(bars[TIMESTAMP_COLUMN], utc=True, errors="coerce").reset_index(drop=True)
    prices = {c: pd.to_numeric(bars[c], errors="coerce").to_numpy(dtype=float) for c in (*_OHLC, "volume")}
    seconds = _epoch_seconds(timestamps)
    now_ts = None if now is None else pd.Timestamp(now)
    if now_ts is not None:
        now_ts = now_ts.tz_localize("UTC") if now_ts.tzinfo is None else now_ts.tz_convert("UTC")
    duplicated = timestamps.duplicated(keep="first").to_numpy()

    for i, ts in enumerate(timestamps):
        if pd.isna(ts):
            issues.append((i, ts, "timestamp", "missing or unparseable timestamp"))
        else:
            if seconds[i] % step != 0:
                issues.append((i, ts, "boundary", f"does not open on a {step}-second boundary"))
            if duplicated[i]:
                issues.append((i, ts, "duplicate", "an earlier bar has the same timestamp"))
            if now_ts is not None and ts + pd.Timedelta(seconds=step) > now_ts:
                issues.append((i, ts, "incomplete", f"interval closes after {now_ts}"))
        volume = float(prices["volume"][i])
        if math.isnan(volume) or volume < 0:
            issues.append((i, ts, "volume", f"volume {volume!r} is missing or negative"))
        o, h, low, c = (float(prices[k][i]) for k in _OHLC)
        if any(math.isnan(v) for v in (o, h, low, c)) or not (low <= o <= h and low <= c <= h):
            issues.append((i, ts, "ohlc", f"open {o!r}, high {h!r}, low {low!r}, close {c!r} are inconsistent"))
        elif tick_size is not None:
            off = [k for k, v in zip(_OHLC, (o, h, low, c), strict=True) if not price_on_grid(v, tick_size)]
            if off:
                issues.append((i, ts, "off_grid", f"{', '.join(off)} not on the {tick_size} tick grid"))
    return pd.DataFrame(issues, columns=_ISSUE_COLUMNS)


def normalize_bars(
    bars: pd.DataFrame,
    bar_seconds: int,
    *,
    now: pd.Timestamp | str | None = None,
    tick_size: float | None = None,
) -> pd.DataFrame:
    """A clean copy of ``bars``, sorted by time, with a ``close_time_utc`` column.

    Raises :class:`BarValidationError` if any bar breaks a rule of
    :func:`validate_bars`. Prices and volume become floats; other columns are
    kept.
    """
    issues = validate_bars(bars, bar_seconds, now=now, tick_size=tick_size)
    if len(issues):
        raise BarValidationError(issues)
    out = bars.copy()
    out[TIMESTAMP_COLUMN] = pd.to_datetime(out[TIMESTAMP_COLUMN], utc=True)
    for column in (*_OHLC, "volume"):
        out[column] = pd.to_numeric(out[column]).astype(float)
    out = out.sort_values(TIMESTAMP_COLUMN, kind="mergesort").reset_index(drop=True)
    position = out.columns.get_loc(TIMESTAMP_COLUMN) + 1
    out.insert(position, "close_time_utc", out[TIMESTAMP_COLUMN] + pd.Timedelta(seconds=int(bar_seconds)))
    return out


def aggregate_bars(bars: pd.DataFrame, target_seconds: int, *, sum_columns: tuple[str, ...] = ()) -> pd.DataFrame:
    """Combine bars into epoch-aligned bars of ``target_seconds``.

    Each output bar covers ``[open, open + target_seconds)`` with ``open`` a
    whole multiple of ``target_seconds`` since the epoch, and contains every
    input bar that opens in that interval: first open, highest high, lowest
    low, last close (by time), summed volume, and the sum of each column in
    ``sum_columns`` (for example a trade count). ``bar_count`` is the number of
    input bars combined; intervals without bars are omitted. Input bars
    should already be clean (see :func:`normalize_bars`) and no longer than
    ``target_seconds``.
    """
    step = _check_seconds(target_seconds, "target_seconds")
    missing = sorted({TIMESTAMP_COLUMN, *_OHLC, "volume", *sum_columns} - set(bars.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    frame = bars.copy()
    frame[TIMESTAMP_COLUMN] = pd.to_datetime(frame[TIMESTAMP_COLUMN], utc=True)
    frame = frame.sort_values(TIMESTAMP_COLUMN, kind="mergesort").reset_index(drop=True)
    bucket_seconds = np.floor(_epoch_seconds(frame[TIMESTAMP_COLUMN]) / step).astype("int64") * step
    frame["_bucket"] = pd.to_datetime(bucket_seconds, unit="s", utc=True)
    grouped = frame.groupby("_bucket", sort=True)
    out = pd.DataFrame(
        {
            "open": grouped["open"].first(),
            "high": grouped["high"].max(),
            "low": grouped["low"].min(),
            "close": grouped["close"].last(),
            "volume": grouped["volume"].sum(),
            **{column: grouped[column].sum() for column in sum_columns},
            "bar_count": grouped.size(),
        }
    )
    out.index.name = TIMESTAMP_COLUMN
    return out.reset_index()
