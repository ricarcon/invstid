from __future__ import annotations

import pandas as pd
import pytest

from invstid.sessions import CME_EQUITY_FUTURES, US_EQUITY_RTH, Session


def _utc(*local_times: str, tz: str = "America/New_York") -> pd.Series:
    return pd.Series(pd.DatetimeIndex(local_times).tz_localize(tz).tz_convert("UTC"))


def test_cme_evening_bars_belong_to_next_trading_day():
    ts = _utc("2024-03-03 17:59", "2024-03-03 18:00", "2024-03-04 09:30", "2024-03-04 16:59")
    labels = CME_EQUITY_FUTURES.session_dates(ts)
    assert list(labels.dt.strftime("%Y-%m-%d")) == ["2024-03-03", "2024-03-04", "2024-03-04", "2024-03-04"]


def test_cme_session_respects_daylight_saving_change():
    # US clocks change on 2024-03-10; 18:00 New York is 23:00 UTC before and 22:00 UTC after.
    ts = pd.Series(
        pd.to_datetime(["2024-03-08 22:59", "2024-03-08 23:00", "2024-03-11 21:59", "2024-03-11 22:00"], utc=True)
    )
    labels = CME_EQUITY_FUTURES.session_dates(ts)
    assert list(labels.dt.strftime("%Y-%m-%d")) == ["2024-03-08", "2024-03-09", "2024-03-11", "2024-03-12"]


def test_bars_from_open_resets_each_session():
    ts = _utc("2024-03-04 15:30", "2024-03-04 15:45", "2024-03-04 16:45", "2024-03-04 18:00", "2024-03-04 18:15")
    assert list(CME_EQUITY_FUTURES.bars_from_open(ts)) == [0.0, 1.0, 2.0, 0.0, 1.0]


def test_rth_session_boundary_at_open():
    ts = _utc("2024-03-04 09:30", "2024-03-04 15:55", "2024-03-05 09:30")
    assert list(US_EQUITY_RTH.bars_from_open(ts)) == [0.0, 1.0, 0.0]


def test_single_timestamp_helper_accepts_naive_utc():
    assert CME_EQUITY_FUTURES.session_date(pd.Timestamp("2024-03-04 23:30")) == pd.Timestamp("2024-03-05")


@pytest.mark.parametrize("kwargs", [{"open_hour": 24}, {"open_minute": 60}, {"timezone": "Not/AZone"}])
def test_invalid_session_rejected(kwargs):
    with pytest.raises(Exception):  # noqa: B017 - ValueError or ZoneInfoNotFoundError
        Session(**kwargs)
