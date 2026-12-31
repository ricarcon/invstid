"""Trading-session calendars used for overnight gap normalization.

A :class:`Session` is defined by a time zone and a daily opening time. Each
session runs from one opening time to the next, so every bar belongs to
exactly one session. Weekend and holiday closures need no special handling:
a session simply contains no bars while the market is closed, and the first
bar after a closure opens the next session.

Two presets are provided:

* :data:`CME_EQUITY_FUTURES` opens at 18:00 New York time, the start of the CME
  Globex trading day for equity-index futures such as MNQ and ES. This is the
  default for Stretch and Cumulative Stretch.
* :data:`US_EQUITY_RTH` opens at 09:30 New York time, for regular-hours US
  equity data.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

__all__ = ["CME_EQUITY_FUTURES", "US_EQUITY_RTH", "Session"]


@dataclass(frozen=True)
class Session:
    """A daily trading session that starts at ``open_hour:open_minute`` local time."""

    timezone: str = "America/New_York"
    open_hour: int = 18
    open_minute: int = 0

    def __post_init__(self) -> None:
        if not 0 <= self.open_hour <= 23:
            raise ValueError("open_hour must be between 0 and 23")
        if not 0 <= self.open_minute <= 59:
            raise ValueError("open_minute must be between 0 and 59")
        ZoneInfo(self.timezone)  # raises for an unknown time zone

    @property
    def open_minutes(self) -> int:
        """Opening time as minutes after local midnight."""
        return self.open_hour * 60 + self.open_minute

    def session_dates(self, timestamps_utc: pd.Series) -> pd.Series:
        """Label each timestamp with its session.

        Bars at or after the opening time are labelled with the next local
        calendar date; earlier bars keep their local date. For an evening
        opening this is the conventional trading date (a Sunday 18:00 bar
        belongs to Monday's session). The labels are naive midnight
        timestamps and are intended for grouping.
        """
        ts = pd.to_datetime(timestamps_utc, utc=True)
        local = ts.dt.tz_convert(self.timezone)
        minute_of_day = local.dt.hour * 60 + local.dt.minute
        local_date = local.dt.tz_localize(None).dt.normalize()
        after_open = (minute_of_day >= self.open_minutes).to_numpy()
        shifted = local_date + pd.to_timedelta(np.where(after_open, 1, 0), unit="D")
        return pd.Series(shifted.to_numpy(), index=timestamps_utc.index, name="session_date")

    def session_date(self, timestamp: datetime | pd.Timestamp) -> pd.Timestamp:
        """Session label for a single timestamp. Naive timestamps are taken to be UTC."""
        ts = pd.Timestamp(timestamp)
        ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
        return self.session_dates(pd.Series([ts])).iloc[0]

    def bars_from_open(self, timestamps_utc: pd.Series) -> pd.Series:
        """Number of bars since the first bar of each session (0 on that bar).

        ``timestamps_utc`` must be in chronological order.
        """
        labels = self.session_dates(timestamps_utc)
        return labels.groupby(labels, sort=False).cumcount().astype(float)


CME_EQUITY_FUTURES = Session("America/New_York", 18, 0)
US_EQUITY_RTH = Session("America/New_York", 9, 30)
