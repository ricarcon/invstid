"""Vector, Energy and Crowding checked against independent calculations."""

from __future__ import annotations

import statistics

import numpy as np
import pandas as pd
import pytest

from invstid import (
    CrowdingConfig,
    EnergyConfig,
    VectorConfig,
    add_crowding_features,
    add_energy_features,
    add_vector_features,
)


def _ema_first(values, length):
    alpha, out, ema = 2 / (length + 1), [], None
    for v in values:
        if np.isnan(v):
            out.append(np.nan if ema is None else ema)
            continue
        ema = v if ema is None else alpha * v + (1 - alpha) * ema
        out.append(ema)
    return np.array(out)


# --- Vector -----------------------------------------------------------------


def test_vector_velocity_and_acceleration_independent(bars):
    result = add_vector_features(bars)
    ema = _ema_first(bars["close"].to_numpy(float), 20)
    raw = np.r_[np.nan, (ema[1:] - ema[:-1]) / ema[:-1] * 10_000]
    velocity = _ema_first(raw, 5)
    accel = _ema_first(np.r_[np.nan, velocity[1:] - velocity[:-1]], 3)
    np.testing.assert_allclose(result["vector_velocity_bps"], velocity, rtol=1e-10, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(result["vector_acceleration_bps"], accel, rtol=1e-10, atol=1e-12, equal_nan=True)
    i = 400
    window = np.abs(accel[i - 49 : i + 1])
    expected_force = (abs(accel[i]) - window.mean()) / window.std()
    assert result["vector_force_z"].iloc[i] == pytest.approx(expected_force, rel=1e-9)


def test_vector_unsmoothed_velocity_is_ema_slope(bars):
    result = add_vector_features(bars, VectorConfig(smooth_velocity=False, smooth_acceleration=False))
    pd.testing.assert_series_equal(result["vector_velocity_bps"], result["vector_velocity_bps_raw"], check_names=False)


def test_vector_labels_are_consistent(bars):
    r = add_vector_features(bars).dropna(subset=["vector_force_z"])
    v = r["vector_velocity_bps"].abs()
    assert (r.loc[v >= 0.35, "vector_motion"] == "Established").all()
    assert (r.loc[(v >= 0.15) & (v < 0.35), "vector_motion"] == "Moderate").all()
    assert (r.loc[v < 0.15, "vector_motion"] == "Near Zero").all()
    strengthening = r["vector_bullish_strengthening"] | r["vector_bearish_strengthening"]
    assert (r.loc[strengthening, "vector_thrust"] == "Strengthening").all()
    assert set(r["vector_state"]) <= {
        "Neutral",
        "Bullish Exhaustion Risk",
        "Developing Bullish",
        "Bullish Continuation",
        "Bullish Stall",
        "Bullish Fade",
        "Bearish Exhaustion Risk",
        "Developing Bearish",
        "Bearish Continuation",
        "Bearish Stall",
        "Bearish Fade",
    }


def test_vector_defaults_are_website_defaults():
    cfg = VectorConfig()
    assert (cfg.ema_length, cfg.velocity_smoothing_length, cfg.acceleration_smoothing_length) == (20, 5, 3)
    assert (cfg.moderate_velocity_threshold, cfg.established_velocity_threshold) == (0.15, 0.35)


@pytest.mark.parametrize("kwargs", [{"ema_length": 0}, {"force_z_window": 9}, {"high_force_threshold": -1}])
def test_vector_invalid_config(kwargs):
    with pytest.raises(ValueError):
        VectorConfig(**kwargs)


# --- Energy -----------------------------------------------------------------


def test_energy_core_independent(bars):
    result = add_energy_features(bars)
    h, lo, c, v = (bars[k].to_numpy(float) for k in ("high", "low", "close", "volume"))
    rng = np.maximum(h - lo, 0.25)
    pressure_all = v * ((c - lo) - (h - c)) / rng
    i = 600
    vol_norm = max(v[i - 49 : i + 1].mean(), 1.0)
    assert result["energy_volume_norm"].iloc[i] == pytest.approx(vol_norm)
    pressure = pressure_all / pd.Series(v).rolling(50).mean().clip(lower=1.0).to_numpy()
    window = pressure[i - 49 : i + 1]
    impulse = (pressure[i] - window.mean()) / max(window.std(), 1e-6)
    assert result["energy_impulse_z"].iloc[i] == pytest.approx(impulse, rel=1e-9)

    z = result["energy_impulse_z"].to_numpy()
    net = pd.Series(np.clip(z, 0, None) - np.clip(-z, 0, None)).rolling(20).sum().to_numpy()
    window = net[i - 99 : i + 1]
    expected = (net[i] - window.mean()) / max(window.std(), 1e-6)
    assert result["energy_net"].iloc[i] == pytest.approx(net[i], rel=1e-9, abs=1e-9)
    assert result["energy_z"].iloc[i] == pytest.approx(expected, rel=1e-9)


def test_energy_zero_range_bar_uses_tick_size(bars):
    flat = bars.copy()
    flat.loc[5, ["open", "high", "low", "close"]] = 100.0
    result = add_energy_features(flat, EnergyConfig(tick_size=0.5))
    assert result.loc[5, "energy_bar_range"] == 0.5
    assert result.loc[5, "energy_close_location"] == 0.0


@pytest.mark.parametrize("mode", ["Up/down close", "Candle body"])
def test_energy_delta_modes(bars, mode):
    result = add_energy_features(bars, EnergyConfig(delta_mode=mode))
    reference = bars["close"].shift(1) if mode == "Up/down close" else bars["open"]
    sign = np.sign(bars["close"] - reference).fillna(0)
    np.testing.assert_allclose(result["energy_delta_volume"], sign * bars["volume"])


def test_energy_exposes_only_core_columns(bars):
    added = set(add_energy_features(bars).columns) - set(bars.columns)
    assert all(c.startswith("energy_") for c in added)
    banned = ("hook", "exhaust", "tiring", "ineff", "regime", "efficiency", "atr")
    assert not [c for c in added if any(b in c for b in banned)]


@pytest.mark.parametrize("kwargs", [{"delta_mode": "x"}, {"z_len": 5}, {"tick_size": 0}, {"energy_smooth_len": 1}])
def test_energy_invalid_config(kwargs):
    with pytest.raises(ValueError):
        EnergyConfig(**kwargs)


def test_energy_requires_volume(bars):
    with pytest.raises(ValueError, match="volume"):
        add_energy_features(bars.drop(columns="volume"))


# --- Crowding ---------------------------------------------------------------


def test_crowding_percentile_independent(bars):
    result = add_crowding_features(bars)
    delta = np.where(
        bars["close"] > bars["open"], bars["volume"], np.where(bars["close"] < bars["open"], -bars["volume"], 0)
    )
    cvd = pd.Series(delta, dtype=float).rolling(100).sum().to_numpy()
    smoothed = _ema_first(cvd, 5)
    i = 900
    window = smoothed[i - 251 : i + 1]
    expected = 100.0 * np.sum(smoothed[i] >= window) / len(window)
    assert result["crowding_percentile"].iloc[i] == pytest.approx(expected)
    z = (smoothed[i] - statistics.fmean(window)) / statistics.pstdev(window)
    assert result["crowding_zscore"].iloc[i] == pytest.approx(z, rel=1e-9)


def test_crowding_zones_partition_percentile(bars):
    r = add_crowding_features(bars).dropna(subset=["crowding_percentile"])
    p = r["crowding_percentile"]
    assert (r["crowding_extreme_long"] == (p >= 95)).all()
    assert (r["crowding_crowded_long"] == ((p >= 80) & (p < 95))).all()
    assert (r["crowding_short_zone"] == (p <= 20)).all()
    state_counts = r["crowding_state"].value_counts()
    assert state_counts.sum() == len(r)


def test_crowding_custom_thresholds(bars):
    r = add_crowding_features(bars, CrowdingConfig(crowded_threshold=70, extreme_threshold=90))
    p = r["crowding_percentile"]
    assert (r["crowding_long_zone"] == (p >= 70)).all()
    assert (r["crowding_extreme_short"] == (p <= 10)).all()


@pytest.mark.parametrize("kwargs", [{"delta_window": 0}, {"roc_dead_zone": -1}, {"crowded_threshold": 40}])
def test_crowding_invalid_config(kwargs):
    with pytest.raises(ValueError):
        CrowdingConfig(**kwargs)
