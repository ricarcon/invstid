"""Crowding: how one-sided recent volume has been, as a historical rank.

Definitions (defaults in brackets)::

    bar_delta_t   = +volume if close > open, -volume if close < open, else 0
    rolling_cvd_t = sum of bar_delta over delta_window bars                 [100]
    smoothed_t    = EMA(rolling_cvd, smooth_length)                          [5, first-value seeded]
    percentile_t  = percent rank of smoothed_t within the last percentile_window values  [252]
    zscore_t      = rolling z-score of smoothed over percentile_window       (NaN when flat)
    roc_t         = EMA(percentile_t - percentile_{t-roc_length}, roc_smooth_length)       [3, 3]
    accel_t       = roc_t - roc_{t-1}
    accel_slope_t = EMA(accel_t - accel_{t-accel_slope_length}, accel_slope_smooth)        [1, 2]

``crowding_percentile`` (0–100) is the indicator value. Zones:
``crowded`` at or beyond ``crowded_threshold`` [80 / 20] and ``extreme``
at or beyond ``extreme_threshold`` [95 / 5].

"Long" and "short" crowding mean that buying or selling volume has been
unusually dominant relative to the trailing history. They describe
participation, not positions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from invstid._pine import ema_first_value_seed, percent_rank, rolling_mean, rolling_population_std, rolling_sum
from invstid._validation import prepare_ohlcv

__all__ = ["CrowdingConfig", "add_crowding_features"]


@dataclass(frozen=True)
class CrowdingConfig:
    """Parameters for :func:`add_crowding_features`."""

    delta_window: int = 100
    percentile_window: int = 252
    smooth_length: int = 5
    roc_length: int = 3
    roc_smooth_length: int = 3
    roc_dead_zone: float = 0.25
    accel_slope_length: int = 1
    accel_slope_smooth: int = 2
    accel_dead_zone: float = 0.0
    accel_slope_dead_zone: float = 0.0
    crowded_threshold: float = 80.0
    extreme_threshold: float = 95.0

    def __post_init__(self) -> None:
        for name in (
            "delta_window",
            "percentile_window",
            "smooth_length",
            "roc_length",
            "roc_smooth_length",
            "accel_slope_length",
            "accel_slope_smooth",
        ):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1")
        if self.roc_dead_zone < 0 or self.accel_dead_zone < 0 or self.accel_slope_dead_zone < 0:
            raise ValueError("dead zones must be >= 0")
        if not 50.0 < self.crowded_threshold <= self.extreme_threshold <= 100.0:
            raise ValueError("thresholds must satisfy 50 < crowded_threshold <= extreme_threshold <= 100")


def add_crowding_features(df: pd.DataFrame, config: CrowdingConfig | None = None) -> pd.DataFrame:
    """Return a copy of ``df`` with the Crowding columns added.

    Required columns: ``timestamp_utc``, ``open``, ``close``, ``volume``.
    """
    config = config or CrowdingConfig()
    out = prepare_ohlcv(df, ["open", "close", "volume"])

    out["crowding_bar_delta"] = np.select(
        [out["close"] > out["open"], out["close"] < out["open"]],
        [out["volume"], -out["volume"]],
        default=0.0,
    )
    out["crowding_rolling_cvd"] = rolling_sum(out["crowding_bar_delta"], config.delta_window)
    out["crowding_smoothed_cvd"] = ema_first_value_seed(out["crowding_rolling_cvd"], config.smooth_length)
    out["crowding_percentile"] = percent_rank(out["crowding_smoothed_cvd"], config.percentile_window)

    mean_cvd = rolling_mean(out["crowding_smoothed_cvd"], config.percentile_window)
    std_cvd = rolling_population_std(out["crowding_smoothed_cvd"], config.percentile_window)
    out["crowding_zscore"] = np.where(
        std_cvd.notna() & (std_cvd != 0), (out["crowding_smoothed_cvd"] - mean_cvd) / std_cvd, np.nan
    )

    percentile = out["crowding_percentile"]
    out["crowding_roc_raw"] = percentile - percentile.shift(config.roc_length)
    out["crowding_roc"] = ema_first_value_seed(out["crowding_roc_raw"], config.roc_smooth_length)
    out["crowding_accel"] = out["crowding_roc"] - out["crowding_roc"].shift(1)
    out["crowding_accel_slope_raw"] = out["crowding_accel"] - out["crowding_accel"].shift(config.accel_slope_length)
    out["crowding_accel_slope"] = ema_first_value_seed(out["crowding_accel_slope_raw"], config.accel_slope_smooth)

    roc, accel, slope = out["crowding_roc"], out["crowding_accel"], out["crowding_accel_slope"]
    out["crowding_roc_rising"] = roc > config.roc_dead_zone
    out["crowding_roc_falling"] = roc < -config.roc_dead_zone
    out["crowding_roc_flat"] = ~out["crowding_roc_rising"] & ~out["crowding_roc_falling"]
    out["crowding_accel_positive"] = accel > config.accel_dead_zone
    out["crowding_accel_negative"] = accel < -config.accel_dead_zone
    out["crowding_accel_neutral"] = ~out["crowding_accel_positive"] & ~out["crowding_accel_negative"]
    out["crowding_accel_pointing_up"] = slope > config.accel_slope_dead_zone
    out["crowding_accel_pointing_down"] = slope < -config.accel_slope_dead_zone
    out["crowding_accel_slope_flat"] = ~out["crowding_accel_pointing_up"] & ~out["crowding_accel_pointing_down"]
    out["crowding_positive_accel_strengthening"] = out["crowding_accel_positive"] & out["crowding_accel_pointing_up"]
    out["crowding_positive_accel_weakening"] = out["crowding_accel_positive"] & out["crowding_accel_pointing_down"]
    out["crowding_negative_accel_strengthening"] = out["crowding_accel_negative"] & out["crowding_accel_pointing_down"]
    out["crowding_negative_accel_weakening"] = out["crowding_accel_negative"] & out["crowding_accel_pointing_up"]

    high, low = config.crowded_threshold, 100.0 - config.crowded_threshold
    extreme_high, extreme_low = config.extreme_threshold, 100.0 - config.extreme_threshold
    out["crowding_extreme_long"] = percentile >= extreme_high
    out["crowding_crowded_long"] = (percentile >= high) & (percentile < extreme_high)
    out["crowding_extreme_short"] = percentile <= extreme_low
    out["crowding_crowded_short"] = (percentile <= low) & (percentile > extreme_low)
    out["crowding_long_zone"] = percentile >= high
    out["crowding_short_zone"] = percentile <= low
    out["crowding_state"] = pd.Series(
        np.select(
            [
                out["crowding_extreme_long"],
                out["crowding_crowded_long"],
                out["crowding_extreme_short"],
                out["crowding_crowded_short"],
            ],
            ["Extreme long crowding", "Crowded long", "Extreme short crowding", "Crowded short"],
            default="Neutral",
        ),
        index=out.index,
        dtype=object,
    )
    return out
