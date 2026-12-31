"""ESZS (EMA Spread Z-Score): unusual separation between a fast and a slow EMA.

Definitions (defaults in brackets)::

    fast_t     = EMA(close, short_length)    [9,  first-value seeded]
    slow_t     = EMA(close, long_length)     [50, first-value seeded]
    spread_t   = fast_t - slow_t
    z_raw_t    = (spread_t - mean_W(spread)) / popstd_W(spread)        [W = window_size = 200]
                 (0 when the window is flat, undefined until W spreads exist)

Gap normalization (when ``use_gap_norm``) follows the same idea as Stretch.
At the first bar of each new day, ``gap = ln(open / previous day's last
close)`` is recorded. Once ``gap_lookback`` gaps exist::

    gap_z      = (latest gap - mean(gaps)) / popstd(gaps)
    adj_t      = gap_alpha * clip(gap_z, -gap_cap, gap_cap) * 0.5 ** (bars_from_open / gap_half_life)
                 if gap_z and z_raw_t have the same sign, else 0
    z_adj_t    = z_raw_t - adj_t

By default a "day" is the UTC calendar date of the bar timestamp, which is
the behaviour of the original implementation. Pass a
:class:`~invstid.sessions.Session` to use exchange sessions instead (for
example :data:`~invstid.sessions.CME_EQUITY_FUTURES` for futures data).

:class:`ESZS` is a streaming implementation: call :meth:`ESZS.update` once
per bar in chronological order. :func:`add_eszs_features` applies it to a
DataFrame.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import date, datetime
from math import log
from statistics import mean, pstdev

import numpy as np
import pandas as pd

from invstid._validation import TIMESTAMP_COLUMN, prepare_ohlcv
from invstid.sessions import Session

__all__ = ["ESZS", "ESZSConfig", "add_eszs_features"]


@dataclass(frozen=True)
class ESZSConfig:
    """Parameters for :class:`ESZS` and :func:`add_eszs_features`."""

    short_length: int = 9
    long_length: int = 50
    window_size: int = 200
    use_gap_norm: bool = True
    gap_lookback: int = 20
    gap_half_life: float = 5.0
    gap_cap: float = 3.0
    gap_alpha: float = 0.8
    session: Session | None = None
    eps_std: float = 1e-12

    def __post_init__(self) -> None:
        if self.short_length <= 0 or self.long_length <= 0:
            raise ValueError("short_length and long_length must be > 0")
        if self.window_size < 2:
            raise ValueError("window_size must be >= 2")
        if self.gap_lookback < 2:
            raise ValueError("gap_lookback must be >= 2")
        if self.gap_half_life <= 0:
            raise ValueError("gap_half_life must be > 0")
        if self.gap_cap <= 0:
            raise ValueError("gap_cap must be > 0")


def _to_utc(timestamp: datetime | pd.Timestamp | str) -> pd.Timestamp:
    ts = pd.Timestamp(timestamp)
    if ts is pd.NaT:
        raise ValueError("timestamp must not be missing")
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


class ESZS:
    """Streaming ESZS. One instance per instrument and timeframe."""

    def __init__(self, config: ESZSConfig | None = None) -> None:
        self.config = config or ESZSConfig()
        self.reset()

    def reset(self) -> None:
        """Clear all state."""
        cfg = self.config
        self._ema_short: float | None = None
        self._ema_long: float | None = None
        self._spreads: deque[float] = deque(maxlen=cfg.window_size)
        self._daily_gaps: deque[float] = deque(maxlen=cfg.gap_lookback)
        self._current_day: date | pd.Timestamp | None = None
        self._bars_from_open: int | None = None
        self._last_close_of_day: float | None = None
        self._prev_day_close: float | None = None
        self.last_spread: float | None = None
        self.last_z_raw: float | None = None
        self.last_gap_adjustment: float | None = None

    def _day_key(self, ts: pd.Timestamp) -> date | pd.Timestamp:
        if self.config.session is None:
            return ts.date()
        return self.config.session.session_date(ts)

    @staticmethod
    def _ema(prev: float | None, price: float, length: int) -> float:
        alpha = 2.0 / (length + 1.0)
        return price if prev is None else (alpha * price + (1.0 - alpha) * prev)

    def update(self, timestamp: datetime | pd.Timestamp | str, open_price: float, close_price: float) -> float | None:
        """Consume one bar and return the gap-adjusted z-score, or ``None`` during warm-up.

        ``timestamp`` may be a datetime, pandas Timestamp or ISO string; naive
        values are taken to be UTC. Bars must arrive in chronological order.
        """
        if isinstance(open_price, bool) or isinstance(close_price, bool):
            raise TypeError("open_price and close_price must be numeric")
        if not isinstance(open_price, (int, float, np.integer, np.floating)) or not isinstance(
            close_price, (int, float, np.integer, np.floating)
        ):
            raise TypeError("open_price and close_price must be numeric")

        return self._update(self._day_key(_to_utc(timestamp)), float(open_price), float(close_price))

    def _update(self, day: date | pd.Timestamp, o: float, c: float) -> float | None:
        cfg = self.config

        if self._current_day is None:
            self._current_day = day
            self._bars_from_open = 0
        elif day != self._current_day:
            if self._last_close_of_day is not None:
                self._prev_day_close = self._last_close_of_day
            self._current_day = day
            self._bars_from_open = 0
        else:
            self._bars_from_open = 0 if self._bars_from_open is None else self._bars_from_open + 1

        if self._bars_from_open == 0 and self._prev_day_close is not None and self._prev_day_close > 0:
            self._daily_gaps.append(log(o / self._prev_day_close))

        self._last_close_of_day = c

        self._ema_short = self._ema(self._ema_short, c, cfg.short_length)
        self._ema_long = self._ema(self._ema_long, c, cfg.long_length)
        spread = self._ema_short - self._ema_long
        self._spreads.append(spread)
        self.last_spread = spread
        self.last_z_raw = None
        self.last_gap_adjustment = None

        if len(self._spreads) < cfg.window_size:
            return None

        spread_mu = mean(self._spreads)
        spread_sigma = pstdev(self._spreads)
        z_raw = 0.0 if spread_sigma < cfg.eps_std else (spread - spread_mu) / spread_sigma

        gap_adj = 0.0
        if cfg.use_gap_norm and len(self._daily_gaps) >= cfg.gap_lookback:
            gap_mu = mean(self._daily_gaps)
            gap_sigma = pstdev(self._daily_gaps)
            gap_z = 0.0 if gap_sigma < cfg.eps_std else (self._daily_gaps[-1] - gap_mu) / gap_sigma
            same_direction = (gap_z != 0.0) and (z_raw != 0.0) and ((gap_z > 0) == (z_raw > 0))
            if same_direction:
                capped = max(-cfg.gap_cap, min(gap_z, cfg.gap_cap))
                k = float(self._bars_from_open or 0)
                gap_adj = cfg.gap_alpha * capped * (0.5 ** (k / float(cfg.gap_half_life)))

        self.last_z_raw = z_raw
        self.last_gap_adjustment = gap_adj
        return z_raw - gap_adj


def add_eszs_features(df: pd.DataFrame, config: ESZSConfig | None = None) -> pd.DataFrame:
    """Return a copy of ``df`` with ``eszs_spread``, ``eszs_z_raw``, ``eszs_gap_adjustment`` and ``eszs_z_adjusted``.

    Required columns: ``timestamp_utc``, ``open``, ``close``. A bar with a
    missing open or close is skipped (its outputs are NaN) and does not update
    the indicator state.
    """
    out = prepare_ohlcv(df, ["open", "close"])
    indicator = ESZS(config)
    n = len(out)
    spread = np.full(n, np.nan)
    z_raw = np.full(n, np.nan)
    gap_adj = np.full(n, np.nan)
    z_adj = np.full(n, np.nan)
    if indicator.config.session is None:
        days = list(out[TIMESTAMP_COLUMN].dt.date)
    else:
        days = list(indicator.config.session.session_dates(out[TIMESTAMP_COLUMN]))
    opens = out["open"].to_numpy()
    closes = out["close"].to_numpy()
    for i in range(n):
        if np.isnan(opens[i]) or np.isnan(closes[i]):
            continue
        value = indicator._update(days[i], float(opens[i]), float(closes[i]))
        spread[i] = indicator.last_spread
        if value is not None:
            z_raw[i] = indicator.last_z_raw
            gap_adj[i] = indicator.last_gap_adjustment
            z_adj[i] = value
    out["eszs_spread"] = spread
    out["eszs_z_raw"] = z_raw
    out["eszs_gap_adjustment"] = gap_adj
    out["eszs_z_adjusted"] = z_adj
    return out
