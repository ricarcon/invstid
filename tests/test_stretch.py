"""Stretch and Cumulative Stretch, checked against an independent plain-Python calculation."""

from __future__ import annotations

import itertools
import math
import statistics
from datetime import timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from invstid import (
    CumulativeStretchConfig,
    StretchConfig,
    add_cumulative_stretch_features,
    add_stretch_features,
    generate_ohlcv,
)
from invstid.indicators.cumulative_stretch import rolling_accumulation
from invstid.sessions import US_EQUITY_RTH

NY = ZoneInfo("America/New_York")


def independent_stretch(bars: pd.DataFrame, ema_len=50, window=20, lookback=20, half_life=5.0, cap=3.0, alpha=0.8):
    closes = list(bars["close"])
    opens = list(bars["open"])
    # EMA seeded with the SMA of the first `ema_len` closes
    ema = [math.nan] * len(closes)
    ema[ema_len - 1] = sum(closes[:ema_len]) / ema_len
    k = 2 / (ema_len + 1)
    for i in range(ema_len, len(closes)):
        ema[i] = k * closes[i] + (1 - k) * ema[i - 1]
    dist = [(c - e) / e if not math.isnan(e) else math.nan for c, e in zip(closes, ema, strict=True)]
    z_raw = []
    for i in range(len(dist)):
        w = dist[i - window + 1 : i + 1] if i >= window - 1 else []
        if len(w) < window or any(math.isnan(x) for x in w):
            z_raw.append(math.nan)
            continue
        sd = statistics.pstdev(w)
        z_raw.append(0.0 if sd == 0 else (dist[i] - statistics.fmean(w)) / sd)

    # Sessions open 18:00 New York; a bar at/after 18:00 belongs to the next date.
    labels = []
    for ts in bars["timestamp_utc"]:
        local = ts.to_pydatetime().astimezone(NY)
        d = local.date() + (timedelta(days=1) if local.hour * 60 + local.minute >= 18 * 60 else timedelta(0))
        labels.append(d)
    order = sorted(set(labels))
    first = {d: labels.index(d) for d in order}
    last = {d: len(labels) - 1 - labels[::-1].index(d) for d in order}
    gaps = [math.nan] + [math.log(opens[first[d]] / closes[last[p]]) for p, d in itertools.pairwise(order)]
    gap_z = {}
    for j, d in enumerate(order):
        w = gaps[j - lookback + 1 : j + 1] if j >= lookback - 1 else []
        if len(w) < lookback or any(math.isnan(x) for x in w):
            gap_z[d] = math.nan
            continue
        sd = statistics.pstdev(w)
        gap_z[d] = 0.0 if sd == 0 else (gaps[j] - statistics.fmean(w)) / sd

    z_adj, bars_from_open = [], []
    for i, d in enumerate(labels):
        n = i - first[d]
        bars_from_open.append(n)
        g, z = gap_z[d], z_raw[i]
        same = not math.isnan(g) and not math.isnan(z) and g != 0 and z != 0 and (g > 0) == (z > 0)
        adj = alpha * max(-cap, min(cap, g)) * 0.5 ** (n / half_life) if same else 0.0
        z_adj.append(z - adj)
    return np.array(z_raw), np.array(z_adj), np.array(bars_from_open, dtype=float)


@pytest.fixture(scope="module")
def futures_bars() -> pd.DataFrame:
    from dataclasses import replace

    from invstid import SyntheticMarket

    return generate_ohlcv(1_400, market=replace(SyntheticMarket(), bar_minutes=30), seed=5)


def test_stretch_matches_independent_calculation(futures_bars):
    result = add_stretch_features(futures_bars)
    z_raw, z_adj, bars_from_open = independent_stretch(futures_bars)
    np.testing.assert_allclose(result["stretch_z_raw"], z_raw, rtol=1e-9, atol=1e-9, equal_nan=True)
    np.testing.assert_allclose(result["stretch_z_adjusted"], z_adj, rtol=1e-9, atol=1e-9, equal_nan=True)
    np.testing.assert_array_equal(result["stretch_bars_from_open"], bars_from_open)
    assert (result["stretch_gap_adjustment"] != 0).sum() > 50, "fixture must exercise gap normalization"


def test_warm_up_length(futures_bars):
    result = add_stretch_features(futures_bars)
    first_valid = result["stretch_z_raw"].first_valid_index()
    assert first_valid == 50 - 1 + 20 - 1


def test_gap_norm_off_equals_raw(futures_bars):
    result = add_stretch_features(futures_bars, StretchConfig(use_gap_norm=False))
    np.testing.assert_array_equal(result["stretch_z_adjusted"].to_numpy(), result["stretch_z_raw"].to_numpy())


def test_gap_adjustment_only_reduces_magnitude_in_gap_direction(futures_bars):
    result = add_stretch_features(futures_bars)
    adj = result["stretch_gap_adjustment"]
    active = adj != 0
    assert (np.sign(adj[active]) == np.sign(result.loc[active, "stretch_z_raw"])).all()
    assert (adj.abs() <= 0.8 * 3.0 + 1e-12).all()


def test_extreme_flags_follow_threshold(futures_bars):
    result = add_stretch_features(futures_bars, StretchConfig(extreme_threshold=1.0))
    z = result["stretch_z_adjusted"]
    assert (result["stretch_extreme_up"] == (z > 1.0)).all()
    assert (result["stretch_extreme_down"] == (z < -1.0)).all()


def test_session_choice_changes_gap_boundaries(futures_bars):
    cme = add_stretch_features(futures_bars)
    rth = add_stretch_features(futures_bars, StretchConfig(session=US_EQUITY_RTH))
    assert not np.array_equal(cme["stretch_bars_from_open"], rth["stretch_bars_from_open"])
    np.testing.assert_array_equal(cme["stretch_z_raw"].to_numpy(), rth["stretch_z_raw"].to_numpy())


def test_input_is_sorted_deduplicated_and_not_mutated(futures_bars):
    shuffled = pd.concat([futures_bars.iloc[::-1], futures_bars.iloc[:5]], ignore_index=True)
    before = shuffled.copy()
    result = add_stretch_features(shuffled)
    pd.testing.assert_frame_equal(shuffled, before)
    expected = add_stretch_features(futures_bars)
    pd.testing.assert_series_equal(result["stretch_z_adjusted"], expected["stretch_z_adjusted"])


def test_missing_close_propagates_without_crashing(futures_bars):
    bars = futures_bars.copy()
    bars.loc[300, "close"] = np.nan
    result = add_stretch_features(bars)
    assert np.isnan(result.loc[300, "stretch_dist"])
    assert result["stretch_z_adjusted"].iloc[-1] == pytest.approx(result["stretch_z_adjusted"].iloc[-1])


def test_missing_columns_and_bad_types():
    with pytest.raises(ValueError, match="Missing required columns"):
        add_stretch_features(pd.DataFrame({"timestamp_utc": [], "close": []}))
    with pytest.raises(TypeError):
        add_stretch_features([1, 2, 3])


@pytest.mark.parametrize(
    "kwargs", [{"ema_length": 0}, {"window_size": 0}, {"gap_lookback": 0}, {"gap_half_life": -1}, {"gap_cap": -1}]
)
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        StretchConfig(**kwargs)


def test_rolling_accumulation_hand_calculated():
    base = pd.Series([1.0, 2.0, np.nan, 3.0, 4.0, 5.0])
    result = rolling_accumulation(base, 2)
    np.testing.assert_allclose(result["cumulative_stretch"], [np.nan, 3.0, np.nan, np.nan, 7.0, 9.0], equal_nan=True)
    np.testing.assert_allclose(result["average_stretch"], result["cumulative_stretch"] / 2, equal_nan=True)


def test_cumulative_stretch_uses_200_bar_stretch_and_keeps_columns_separate(futures_bars):
    cs = add_cumulative_stretch_features(futures_bars)
    base = add_stretch_features(futures_bars, StretchConfig(window_size=200))["stretch_z_adjusted"]
    pd.testing.assert_series_equal(cs["cumulative_stretch_base_z"], base, check_names=False)
    expected = base.rolling(10, min_periods=10).sum()
    pd.testing.assert_series_equal(cs["cumulative_stretch"], expected, check_names=False)
    assert not any(c.startswith("stretch_") for c in cs.columns)
    both = add_cumulative_stretch_features(add_stretch_features(futures_bars))
    assert {"stretch_z_adjusted", "cumulative_stretch"} <= set(both.columns)


def test_cumulative_window_validation():
    with pytest.raises(ValueError):
        CumulativeStretchConfig(cumulative_window=0)
