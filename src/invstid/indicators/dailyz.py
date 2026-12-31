"""DailyZ: how unusual today's move so far is, compared with recent daily moves.

Definitions (defaults in brackets)::

    change_t   = 100 * (close_t / close of the previous session - 1)
    cc_s       = 100 * (close of session s / close of session s-1 - 1)
    z_t        = (change_t - mean(cc)) / popstd(cc)       over the last ``window`` completed sessions [20]
                 (0 when those changes are all equal)

A session's close is the close of its last bar. By default sessions end at
16:00 New York time, the US equity close, so every bar from 16:00 one day to
16:00 the next belongs to one session (daylight-saving changes are handled by
the time zone). Pass another :class:`~invstid.sessions.Session` to change
the boundary.

``change_t`` exists from the first bar of the second session. ``z_t`` needs
``window`` completed close-to-close changes, i.e. ``window + 2`` sessions.

:class:`DailyZ` is a streaming implementation: call :meth:`DailyZ.update` once
per bar in chronological order. :func:`add_dailyz_features` applies it to a
DataFrame.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from statistics import mean, pstdev

import numpy as np
import pandas as pd

from invstid._validation import TIMESTAMP_COLUMN, prepare_ohlcv
from invstid.sessions import Session

__all__ = ["DailyZ", "DailyZConfig", "add_dailyz_features"]


@dataclass(frozen=True)
class DailyZConfig:
    """Parameters for :class:`DailyZ` and :func:`add_dailyz_features`."""

    window: int = 20
    session: Session = field(default_factory=lambda: Session("America/New_York", 16, 0))
    eps_std: float = 1e-12

    def __post_init__(self) -> None:
        if self.window <= 1:
            raise ValueError("window must be > 1")


class DailyZ:
    """Streaming DailyZ. One instance per instrument and timeframe."""

    def __init__(self, config: DailyZConfig | None = None) -> None:
        self.config = config or DailyZConfig()
        self.reset()

    def reset(self) -> None:
        """Clear all state."""
        self._daily_changes: deque[float] = deque(maxlen=self.config.window)
        self._current_session: pd.Timestamp | None = None
        self._last_price: float | None = None
        self._prev_session_close: float | None = None
        self.last_change_pct: float | None = None

    def update(self, timestamp: datetime | pd.Timestamp | str, close: float) -> float | None:
        """Consume one bar and return the z-score, or ``None`` during warm-up.

        ``timestamp`` may be a datetime, pandas Timestamp or ISO string; naive
        values are taken to be UTC.
        """
        if isinstance(close, bool) or not isinstance(close, (int, float, np.integer, np.floating)):
            raise TypeError("close must be numeric")
        return self._update(self.config.session.session_date(timestamp), float(close))

    def _update(self, session: pd.Timestamp, price: float) -> float | None:
        self.last_change_pct = None
        if self._current_session is None:
            self._current_session = session
            self._last_price = price
            return None
        if session != self._current_session:
            previous_close = self._last_price
            if previous_close is not None and self._prev_session_close is not None:
                self._daily_changes.append((previous_close / self._prev_session_close - 1.0) * 100.0)
            if previous_close is not None:
                self._prev_session_close = previous_close
            self._current_session = session
        self._last_price = price

        if self._prev_session_close is None:
            return None
        change = (price / self._prev_session_close - 1.0) * 100.0
        self.last_change_pct = change
        if len(self._daily_changes) < self.config.window:
            return None
        mu = mean(self._daily_changes)
        sigma = pstdev(self._daily_changes)
        if sigma < self.config.eps_std:
            return 0.0
        return (change - mu) / sigma


def add_dailyz_features(df: pd.DataFrame, config: DailyZConfig | None = None) -> pd.DataFrame:
    """Return a copy of ``df`` with ``dailyz_change_pct`` and ``dailyz_z``.

    Required columns: ``timestamp_utc``, ``close``. A bar with a missing close
    is skipped (its outputs are NaN) and does not update the indicator state.
    """
    out = prepare_ohlcv(df, ["close"])
    indicator = DailyZ(config)
    n = len(out)
    change = np.full(n, np.nan)
    z = np.full(n, np.nan)
    sessions = list(indicator.config.session.session_dates(out[TIMESTAMP_COLUMN]))
    closes = out["close"].to_numpy()
    for i in range(n):
        if np.isnan(closes[i]):
            continue
        value = indicator._update(sessions[i], float(closes[i]))
        if indicator.last_change_pct is not None:
            change[i] = indicator.last_change_pct
        if value is not None:
            z[i] = value
    out["dailyz_change_pct"] = change
    out["dailyz_z"] = z
    return out
