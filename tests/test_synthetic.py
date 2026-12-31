from __future__ import annotations

from datetime import time

import numpy as np
import pandas as pd
import pytest

from invstid import SyntheticMarket, generate_ohlcv


def test_same_seed_is_identical_and_different_seed_differs():
    a = generate_ohlcv(1_500, seed=3)
    b = generate_ohlcv(1_500, seed=3)
    c = generate_ohlcv(1_500, seed=4)
    pd.testing.assert_frame_equal(a, b)
    assert not a["close"].equals(c["close"])
    pd.testing.assert_series_equal(a["timestamp_utc"], c["timestamp_utc"])


@pytest.mark.parametrize("market", [SyntheticMarket(), SyntheticMarket.us_equity_rth()])
def test_ohlc_invariants_and_tick_grid(market):
    bars = generate_ohlcv(3_000, market=market, seed=1)
    assert len(bars) == 3_000
    assert list(bars.columns) == ["timestamp_utc", "open", "high", "low", "close", "volume"]
    assert (bars["high"] >= bars[["open", "close"]].max(axis=1)).all()
    assert (bars["low"] <= bars[["open", "close"]].min(axis=1)).all()
    assert (bars[["open", "high", "low", "close"]] > 0).all().all()
    ticks = bars[["open", "high", "low", "close"]] / market.tick_size
    assert np.allclose(ticks, ticks.round(), atol=1e-6)
    assert (bars["volume"] >= 1).all() and bars["volume"].dtype.kind == "i"
    assert bars["timestamp_utc"].is_monotonic_increasing and bars["timestamp_utc"].is_unique
    assert str(bars["timestamp_utc"].dt.tz) == "UTC"


def test_futures_sessions_open_sunday_to_thursday_evening():
    bars = generate_ohlcv(4_000, seed=2)
    local = bars["timestamp_utc"].dt.tz_convert("America/New_York")
    opens = local[local.diff() != pd.Timedelta(minutes=5)]
    assert set(opens.dt.strftime("%H:%M")) == {"18:00"}
    assert set(opens.dt.day_of_week) <= {6, 0, 1, 2, 3}
    minutes = local.dt.hour * 60 + local.dt.minute
    assert not ((minutes >= 17 * 60) & (minutes < 18 * 60)).any(), "daily maintenance break must be empty"


def test_equity_preset_regular_hours_only():
    bars = generate_ohlcv(2_000, market=SyntheticMarket.us_equity_rth(), seed=2)
    local = bars["timestamp_utc"].dt.tz_convert("America/New_York")
    minutes = local.dt.hour * 60 + local.dt.minute
    assert minutes.min() == 9 * 60 + 30 and minutes.max() == 15 * 60 + 55
    assert set(local.dt.day_of_week) <= {0, 1, 2, 3, 4}


def test_gaps_only_at_session_open():
    market = SyntheticMarket(gap_volatility=0.0)
    bars = generate_ohlcv(1_000, market=market, seed=5)
    assert (bars["open"].iloc[1:].to_numpy() == bars["close"].iloc[:-1].to_numpy()).all()
    gapped = generate_ohlcv(1_000, seed=5)
    jumps = gapped["open"].iloc[1:].to_numpy() != gapped["close"].iloc[:-1].to_numpy()
    local = gapped["timestamp_utc"].dt.tz_convert("America/New_York").iloc[1:]
    assert set(local[jumps].dt.strftime("%H:%M")) <= {"18:00"}


def test_start_and_normal_returns_options():
    market = SyntheticMarket(tail_df=None, session_open=time(9, 0), session_minutes=60, bar_minutes=15)
    bars = generate_ohlcv(10, market=market, start="2024-06-03", seed=0)
    assert bars["timestamp_utc"].iloc[0] == pd.Timestamp("2024-06-03 13:00", tz="UTC")
    assert bars["open"].iloc[0] == market.start_price


@pytest.mark.parametrize(
    "kwargs",
    [
        {"bar_minutes": 0},
        {"session_weekdays": (7,)},
        {"tick_size": 0},
        {"volatility_regimes": ()},
        {"regime_persistence": 1.5},
        {"tail_df": 2.0},
        {"mean_volume": 0},
    ],
)
def test_invalid_market(kwargs):
    with pytest.raises(ValueError):
        SyntheticMarket(**kwargs)


@pytest.mark.parametrize("n", [0, -5, 2.5])
def test_invalid_bar_count(n):
    with pytest.raises(ValueError):
        generate_ohlcv(n)
