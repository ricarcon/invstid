"""Impulse: how large a candle's body is compared with recent bodies of the same colour at the same time of day.

Definitions (defaults in brackets)::

    body_t       = |close_t - open_t|
    colour_t     = green if close_t > open_t, red if close_t < open_t, otherwise doji
    bucket_t     = the time-of-day bucket of bar t (see IMPULSE_BUCKETS)
    up_thr_t     = linear-interpolated percentile p of the last L green bodies in bucket_t
    down_thr_t   = linear-interpolated percentile p of the last L red bodies in bucket_t
                                                    [L = lookback = 100, p = percentile = 95]
    stress_t     =  100 * body_t / up_thr_t     for a green bar
                 = -100 * body_t / down_thr_t   for a red bar
                 =  0                           for a doji (when doji_as_zero) [True]
    extreme up   = stress_t >= 100;   extreme down = stress_t <= -100

Each bar is scored against the history that existed *before* it, and only
then is its body added to the history of its bucket and colour, so the
indicator never looks ahead. A threshold is undefined (NaN) until its bucket
and colour have ``lookback`` bodies; the stress of a bar is undefined while the
threshold for its colour is undefined or zero. Bars whose local time falls
outside every bucket (17:00-18:00 by default) are not scored and do not
update any history; their bucket is 0.

The percentile uses linear interpolation between the closest ranks, as
TradingView's ``array.percentile_linear_interpolation`` does.

Buckets are defined in local time (``America/New_York`` by default) and
cover the US equity and equity-index futures day:

==  ==================  ===============
 1  Evening             18:00-24:00
 2  Overnight           00:00-03:00
 3  Europe / early pre  03:00-08:30
 4  Late pre-market     08:30-09:30
 5  Opening hour        09:30-10:30
 6  Morning             10:30-12:00
 7  Midday              12:00-14:00
 8  Afternoon           14:00-16:00
 9  After hours         16:00-17:00
==  ==================  ===============

:class:`Impulse` is a streaming implementation: call :meth:`Impulse.update`
once per bar in chronological order. :func:`add_impulse_features` applies it
to a DataFrame.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from invstid._validation import TIMESTAMP_COLUMN, prepare_ohlcv

__all__ = ["IMPULSE_BUCKETS", "Impulse", "ImpulseConfig", "ImpulseValue", "add_impulse_features"]

#: Time-of-day buckets as ``(number, name, start minute, end minute)`` in local time; the end is exclusive.
IMPULSE_BUCKETS: tuple[tuple[int, str, int, int], ...] = (
    (1, "Evening", 18 * 60, 24 * 60),
    (2, "Overnight", 0, 3 * 60),
    (3, "Europe / early pre-market", 3 * 60, 8 * 60 + 30),
    (4, "Late pre-market", 8 * 60 + 30, 9 * 60 + 30),
    (5, "Opening hour", 9 * 60 + 30, 10 * 60 + 30),
    (6, "Morning", 10 * 60 + 30, 12 * 60),
    (7, "Midday", 12 * 60, 14 * 60),
    (8, "Afternoon", 14 * 60, 16 * 60),
    (9, "After hours", 16 * 60, 17 * 60),
)

OUTSIDE_BUCKETS = "Outside defined buckets"
_BUCKET_NAMES = {number: name for number, name, _, _ in IMPULSE_BUCKETS}


@dataclass(frozen=True)
class ImpulseConfig:
    """Parameters for :class:`Impulse` and :func:`add_impulse_features`."""

    lookback: int = 100
    percentile: float = 95.0
    doji_as_zero: bool = True
    timezone: str = "America/New_York"

    def __post_init__(self) -> None:
        if self.lookback < 20:
            raise ValueError("lookback must be >= 20")
        if not 50.0 <= self.percentile <= 99.9:
            raise ValueError("percentile must be between 50 and 99.9")
        ZoneInfo(self.timezone)  # raises for an unknown zone


@dataclass(frozen=True)
class ImpulseValue:
    """The Impulse outputs for one bar. Undefined values are NaN."""

    body_stress: float
    upside_threshold: float
    downside_threshold: float
    bucket: int

    @property
    def bucket_name(self) -> str:
        """The bucket's name, or ``"Outside defined buckets"``."""
        return _BUCKET_NAMES.get(self.bucket, OUTSIDE_BUCKETS)

    @property
    def extreme_upside(self) -> bool:
        """True when a green body reaches the upside threshold."""
        return self.body_stress >= 100.0

    @property
    def extreme_downside(self) -> bool:
        """True when a red body reaches the downside threshold."""
        return self.body_stress <= -100.0


def bucket_of(minute_of_day: int) -> int:
    """Return the bucket number for a local minute of the day (0-1439), or 0 outside every bucket."""
    for number, _, start, end in IMPULSE_BUCKETS:
        if start <= minute_of_day < end:
            return number
    return 0


def percentile_linear(values: list[float], percentile: float) -> float:
    """Linear-interpolated percentile of ``values`` (NaN when empty)."""
    ordered = sorted(values)
    if not ordered:
        return math.nan
    position = (len(ordered) - 1) * percentile / 100.0
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (position - lower) * (ordered[upper] - ordered[lower])


class Impulse:
    """Streaming Impulse. One instance per instrument and timeframe."""

    def __init__(self, config: ImpulseConfig | None = None) -> None:
        self.config = config or ImpulseConfig()
        self._zone = ZoneInfo(self.config.timezone)
        self.reset()

    def reset(self) -> None:
        """Clear all state."""
        self._histories: dict[tuple[int, str], deque[float]] = {}

    def _history(self, bucket: int, colour: str) -> deque[float]:
        key = (bucket, colour)
        if key not in self._histories:
            self._histories[key] = deque(maxlen=self.config.lookback)
        return self._histories[key]

    def update(self, timestamp: datetime | pd.Timestamp | str, open: float, close: float) -> ImpulseValue:
        """Score one bar, then add its body to the history of its bucket and colour.

        ``timestamp`` may be a datetime, pandas Timestamp or ISO string; naive
        values are taken to be UTC. A bar with a missing open or close is not
        scored and leaves the state unchanged.
        """
        ts = pd.Timestamp(timestamp)
        ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts
        local = ts.tz_convert(self._zone)
        return self._update(bucket_of(local.hour * 60 + local.minute), float(open), float(close))

    def _update(self, bucket: int, opening: float, closing: float) -> ImpulseValue:
        nan = math.nan
        if bucket == 0 or math.isnan(opening) or math.isnan(closing):
            return ImpulseValue(nan, nan, nan, bucket)
        cfg = self.config
        body = abs(closing - opening)
        colour = "green" if closing > opening else "red" if closing < opening else "doji"
        green = self._history(bucket, "green")
        red = self._history(bucket, "red")
        up = percentile_linear(list(green), cfg.percentile) if len(green) >= cfg.lookback else nan
        down = percentile_linear(list(red), cfg.percentile) if len(red) >= cfg.lookback else nan

        stress = nan
        if colour == "green":
            if math.isfinite(up) and up != 0:
                stress = body / up * 100.0
            green.append(body)
        elif colour == "red":
            if math.isfinite(down) and down != 0:
                stress = -body / down * 100.0
            red.append(body)
        elif cfg.doji_as_zero:
            stress = 0.0
        return ImpulseValue(stress, up, down, bucket)


def add_impulse_features(df: pd.DataFrame, config: ImpulseConfig | None = None) -> pd.DataFrame:
    """Return a copy of ``df`` with the Impulse columns.

    Required columns: ``timestamp_utc``, ``open``, ``close``. Added columns:
    ``impulse_body_stress``, ``impulse_upside_threshold``,
    ``impulse_downside_threshold``, ``impulse_bucket`` (0 outside every
    bucket), ``impulse_bucket_name``, ``impulse_extreme_upside`` and
    ``impulse_extreme_downside``.
    """
    indicator = Impulse(config)
    out = prepare_ohlcv(df, ["open", "close"])
    local = out[TIMESTAMP_COLUMN].dt.tz_convert(indicator.config.timezone)
    minutes = (local.dt.hour * 60 + local.dt.minute).to_numpy()
    buckets = np.array([bucket_of(int(m)) for m in minutes], dtype="int64")

    n = len(out)
    stress = np.full(n, np.nan)
    up = np.full(n, np.nan)
    down = np.full(n, np.nan)
    opens = out["open"].to_numpy()
    closes = out["close"].to_numpy()
    for i in range(n):
        value = indicator._update(int(buckets[i]), float(opens[i]), float(closes[i]))
        stress[i], up[i], down[i] = value.body_stress, value.upside_threshold, value.downside_threshold

    out["impulse_body_stress"] = stress
    out["impulse_upside_threshold"] = up
    out["impulse_downside_threshold"] = down
    out["impulse_bucket"] = buckets
    out["impulse_bucket_name"] = [_BUCKET_NAMES.get(int(b), OUTSIDE_BUCKETS) for b in buckets]
    out["impulse_extreme_upside"] = stress >= 100.0
    out["impulse_extreme_downside"] = stress <= -100.0
    return out
