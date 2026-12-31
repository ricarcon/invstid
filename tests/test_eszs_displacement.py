"""ESZS and Displacement: streaming/batch consistency and independent checks."""

from __future__ import annotations

import statistics
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from invstid import (
    CME_EQUITY_FUTURES,
    ESZS,
    Displacement,
    DisplacementConfig,
    ESZSConfig,
    SyntheticMarket,
    add_displacement_features,
    add_eszs_features,
    generate_ohlcv,
)


def test_eszs_streaming_equals_batch(bars):
    batch = add_eszs_features(bars)
    indicator = ESZS()
    streamed = [
        indicator.update(t, o, c) for t, o, c in zip(bars["timestamp_utc"], bars["open"], bars["close"], strict=True)
    ]
    np.testing.assert_allclose(
        batch["eszs_z_adjusted"], [np.nan if v is None else v for v in streamed], rtol=0, atol=0, equal_nan=True
    )


def test_eszs_warm_up_and_raw_spread_z(bars):
    result = add_eszs_features(bars, ESZSConfig(use_gap_norm=False))
    assert result["eszs_z_adjusted"].first_valid_index() == 199
    closes = bars["close"].tolist()
    fast = slow = None
    spreads = []
    for c in closes:
        fast = c if fast is None else 0.2 * c + 0.8 * fast
        slow = c if slow is None else (2 / 51) * c + (1 - 2 / 51) * slow
        spreads.append(fast - slow)
    i = 500
    window = spreads[i - 199 : i + 1]
    expected = (spreads[i] - statistics.fmean(window)) / statistics.pstdev(window)
    assert result["eszs_z_adjusted"].iloc[i] == pytest.approx(expected, rel=1e-9)
    assert result["eszs_spread"].iloc[i] == pytest.approx(spreads[i], rel=1e-12)


def test_eszs_accepts_naive_strings_and_aware_timestamps_equally(bars):
    a, b = ESZS(), ESZS()
    for t, o, c in zip(bars["timestamp_utc"][:400], bars["open"][:400], bars["close"][:400], strict=True):
        va = a.update(t, o, c)
        vb = b.update(t.strftime("%Y-%m-%d %H:%M:%S"), o, c)
        assert va == vb


def test_eszs_session_option_changes_day_boundaries():
    # 30-minute bars over ~7 weeks, so the 20-day gap window fills.
    bars = generate_ohlcv(1_600, market=replace(SyntheticMarket(), bar_minutes=30), seed=8)
    utc_days = add_eszs_features(bars)
    sessions = add_eszs_features(bars, ESZSConfig(session=CME_EQUITY_FUTURES))
    assert (sessions["eszs_gap_adjustment"].fillna(0) != 0).sum() > 20
    pd.testing.assert_series_equal(utc_days["eszs_z_raw"], sessions["eszs_z_raw"])
    assert not np.allclose(utc_days["eszs_gap_adjustment"].fillna(0), sessions["eszs_gap_adjustment"].fillna(0)), (
        "different day boundaries should change the gap adjustment"
    )


def test_eszs_rejects_non_numeric_prices():
    with pytest.raises(TypeError):
        ESZS().update("2024-01-02 00:00:00", "1.0", 2.0)
    with pytest.raises(TypeError):
        ESZS().update("2024-01-02 00:00:00", True, 2.0)


@pytest.mark.parametrize("kwargs", [{"short_length": 0}, {"window_size": 1}, {"gap_lookback": 1}, {"gap_half_life": 0}])
def test_eszs_invalid_config(kwargs):
    with pytest.raises(ValueError):
        ESZSConfig(**kwargs)


def test_eszs_skips_missing_prices(bars):
    gappy = bars.copy()
    gappy.loc[100, "close"] = np.nan
    result = add_eszs_features(gappy)
    assert np.isnan(result.loc[100, "eszs_spread"])
    expected = add_eszs_features(bars.drop(index=100))
    np.testing.assert_allclose(
        result["eszs_z_adjusted"].drop(index=100).to_numpy(), expected["eszs_z_adjusted"].to_numpy(), equal_nan=True
    )


def test_displacement_docstring_example():
    d = Displacement()
    values = [d.update(c) for c in (101.25, 101.35, 101.82, 101.78)]
    assert [v.direction for v in values] == [0, 1, 1, -1]
    assert values[2].displacement == pytest.approx(0.57)
    assert values[3].displacement == 0.0
    assert values[0].z_abs is None


def test_displacement_z_matches_window_statistics():
    closes = [10, 11, 12, 11, 10, 9, 9, 10, 12, 15]
    d = Displacement(DisplacementConfig(window=4))
    history, last = [], None
    for c in closes:
        last = d.update(c)
        history.append(abs(last.displacement))
    window = history[-4:]
    expected = (abs(last.displacement) - statistics.fmean(window)) / statistics.pstdev(window)
    assert last.z_abs == pytest.approx(expected)
    assert last.z_signed == pytest.approx(expected)


def test_displacement_flat_run_has_zero_signed_z():
    d = Displacement()
    for c in (1.0, 2.0, 3.0, 3.0):
        value = d.update(c)
    assert value.direction == 0
    assert value.z_signed == 0.0


def test_displacement_batch_equals_streaming_and_skips_missing(bars):
    gappy = bars.copy()
    gappy.loc[10, "close"] = np.nan
    result = add_displacement_features(gappy)
    assert np.isnan(result.loc[10, "displacement"])
    d = Displacement()
    expected = [d.update(c).z_signed for c in gappy["close"].drop(index=10)]
    np.testing.assert_allclose(
        result["displacement_z_signed"].drop(index=10).to_numpy(),
        [np.nan if v is None else v for v in expected],
        equal_nan=True,
    )


def test_displacement_rejects_nan_and_bad_window():
    with pytest.raises(ValueError):
        Displacement().update(float("nan"))
    with pytest.raises(ValueError):
        DisplacementConfig(window=0)
