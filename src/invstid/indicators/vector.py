"""Vector: direction, speed and acceleration of the trend EMA.

Definitions (defaults in brackets)::

    ema_t          = EMA(close, ema_length)                                [20, first-value seeded]
    velocity_raw_t = 10_000 * (ema_t - ema_{t-1}) / ema_{t-1}              (basis points per bar)
    velocity_t     = EMA(velocity_raw, velocity_smoothing_length)          [5, if smooth_velocity]
    accel_raw_t    = velocity_t - velocity_{t-1}
    accel_t        = EMA(accel_raw, acceleration_smoothing_length)         [3, if smooth_acceleration]
    force_z_t      = rolling z-score of |accel_t| over force_z_window bars [50]

``vector_velocity_bps`` is the indicator value. Positive and negative
readings are opposite directions; the magnitude is the speed.

Descriptive labels are derived from fixed thresholds:

* motion: ``Near Zero`` below ``moderate_velocity_threshold`` [0.15],
  ``Moderate``, then ``Established`` from ``established_velocity_threshold`` [0.35];
* thrust: ``Strengthening`` when velocity and acceleration share a sign,
  ``Weakening`` when they differ, otherwise ``Stable``;
* stress: ``Elevated`` from ``elevated_force_threshold`` [0.5] and ``High``
  from ``high_force_threshold`` [1.5] of ``force_z``;
* state: a combined label such as ``Bullish Continuation`` or ``Bearish Fade``.

The labels describe the current bar only; they are not trading signals.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from invstid._pine import ema_first_value_seed, zscore
from invstid._validation import prepare_ohlcv

__all__ = ["VectorConfig", "add_vector_features"]


@dataclass(frozen=True)
class VectorConfig:
    """Parameters for :func:`add_vector_features`."""

    ema_length: int = 20
    smooth_velocity: bool = True
    velocity_smoothing_length: int = 5
    smooth_acceleration: bool = True
    acceleration_smoothing_length: int = 3
    flat_velocity_threshold: float = 0.0
    flat_acceleration_threshold: float = 0.0
    moderate_velocity_threshold: float = 0.15
    established_velocity_threshold: float = 0.35
    force_z_window: int = 50
    elevated_force_threshold: float = 0.50
    high_force_threshold: float = 1.50

    def __post_init__(self) -> None:
        for name in ("ema_length", "velocity_smoothing_length", "acceleration_smoothing_length"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1")
        for name in (
            "flat_velocity_threshold",
            "flat_acceleration_threshold",
            "moderate_velocity_threshold",
            "established_velocity_threshold",
            "elevated_force_threshold",
            "high_force_threshold",
        ):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0")
        if self.force_z_window < 10:
            raise ValueError("force_z_window must be >= 10")


def _labels(conditions: list[pd.Series], choices: list[str], default: str, index: pd.Index) -> pd.Series:
    return pd.Series(np.select(conditions, choices, default=default), index=index, dtype=object)


def _state(
    velocity_flat: pd.Series,
    velocity_near_zero: pd.Series,
    force_high: pd.Series,
    bullish_strengthening: pd.Series,
    bullish_weakening: pd.Series,
    bearish_strengthening: pd.Series,
    bearish_weakening: pd.Series,
) -> pd.Series:
    state = pd.Series("Neutral", index=velocity_flat.index, dtype=object)

    mask = (~velocity_flat) & bullish_strengthening
    state.loc[mask & force_high] = "Bullish Exhaustion Risk"
    state.loc[mask & ~force_high & velocity_near_zero] = "Developing Bullish"
    state.loc[mask & ~force_high & ~velocity_near_zero] = "Bullish Continuation"

    mask = (~velocity_flat) & bullish_weakening
    state.loc[mask & velocity_near_zero] = "Bullish Stall"
    state.loc[mask & ~velocity_near_zero] = "Bullish Fade"

    mask = (~velocity_flat) & bearish_strengthening
    state.loc[mask & force_high] = "Bearish Exhaustion Risk"
    state.loc[mask & ~force_high & velocity_near_zero] = "Developing Bearish"
    state.loc[mask & ~force_high & ~velocity_near_zero] = "Bearish Continuation"

    mask = (~velocity_flat) & bearish_weakening
    state.loc[mask & velocity_near_zero] = "Bearish Stall"
    state.loc[mask & ~velocity_near_zero] = "Bearish Fade"
    return state


def add_vector_features(df: pd.DataFrame, config: VectorConfig | None = None) -> pd.DataFrame:
    """Return a copy of ``df`` with the Vector columns added.

    Required columns: ``timestamp_utc``, ``close``.
    """
    config = config or VectorConfig()
    out = prepare_ohlcv(df, ["close"])
    close = out["close"]

    out["vector_ema"] = ema_first_value_seed(close, config.ema_length)
    prev_ema = out["vector_ema"].shift(1)
    out["vector_velocity_bps_raw"] = np.where(
        prev_ema.notna() & (prev_ema != 0.0),
        ((out["vector_ema"] - prev_ema) / prev_ema) * 10000.0,
        np.nan,
    )
    if config.smooth_velocity:
        out["vector_velocity_bps"] = ema_first_value_seed(
            out["vector_velocity_bps_raw"], config.velocity_smoothing_length
        )
    else:
        out["vector_velocity_bps"] = out["vector_velocity_bps_raw"]

    out["vector_acceleration_bps_raw"] = out["vector_velocity_bps"] - out["vector_velocity_bps"].shift(1)
    if config.smooth_acceleration:
        out["vector_acceleration_bps"] = ema_first_value_seed(
            out["vector_acceleration_bps_raw"], config.acceleration_smoothing_length
        )
    else:
        out["vector_acceleration_bps"] = out["vector_acceleration_bps_raw"]

    out["vector_acceleration_magnitude"] = out["vector_acceleration_bps"].abs()
    out["vector_force_z"] = zscore(out["vector_acceleration_magnitude"], config.force_z_window)

    velocity = out["vector_velocity_bps"]
    acceleration = out["vector_acceleration_bps"]
    abs_velocity = velocity.abs()

    velocity_positive = velocity > config.flat_velocity_threshold
    velocity_negative = velocity < -config.flat_velocity_threshold
    velocity_flat = abs_velocity <= config.flat_velocity_threshold
    velocity_near_zero = abs_velocity < config.moderate_velocity_threshold
    velocity_moderate = (abs_velocity >= config.moderate_velocity_threshold) & (
        abs_velocity < config.established_velocity_threshold
    )
    velocity_established = abs_velocity >= config.established_velocity_threshold

    acceleration_positive = acceleration > config.flat_acceleration_threshold
    acceleration_negative = acceleration < -config.flat_acceleration_threshold
    acceleration_flat = acceleration.abs() <= config.flat_acceleration_threshold

    bullish_strengthening = velocity_positive & acceleration_positive
    bullish_weakening = velocity_positive & acceleration_negative
    bearish_strengthening = velocity_negative & acceleration_negative
    bearish_weakening = velocity_negative & acceleration_positive

    force_z = out["vector_force_z"]
    force_high = force_z >= config.high_force_threshold
    force_elevated = (force_z >= config.elevated_force_threshold) & (force_z < config.high_force_threshold)
    force_low = force_z < config.elevated_force_threshold

    out["vector_velocity_positive"] = velocity_positive
    out["vector_velocity_negative"] = velocity_negative
    out["vector_velocity_flat"] = velocity_flat
    out["vector_velocity_near_zero"] = velocity_near_zero
    out["vector_velocity_moderate"] = velocity_moderate
    out["vector_velocity_established"] = velocity_established
    out["vector_acceleration_positive"] = acceleration_positive
    out["vector_acceleration_negative"] = acceleration_negative
    out["vector_acceleration_flat"] = acceleration_flat
    out["vector_force_low"] = force_low
    out["vector_force_elevated"] = force_elevated
    out["vector_force_high"] = force_high
    out["vector_bullish_strengthening"] = bullish_strengthening
    out["vector_bullish_weakening"] = bullish_weakening
    out["vector_bearish_strengthening"] = bearish_strengthening
    out["vector_bearish_weakening"] = bearish_weakening

    index = out.index
    out["vector_direction"] = _labels([velocity_positive, velocity_negative], ["Bullish", "Bearish"], "Neutral", index)
    out["vector_motion"] = _labels(
        [velocity_established, abs_velocity >= config.moderate_velocity_threshold],
        ["Established", "Moderate"],
        "Near Zero",
        index,
    )
    out["vector_thrust"] = _labels(
        [bullish_strengthening | bearish_strengthening, bullish_weakening | bearish_weakening],
        ["Strengthening", "Weakening"],
        "Stable",
        index,
    )
    out["vector_stress"] = _labels(
        [force_high, force_z >= config.elevated_force_threshold], ["High", "Elevated"], "Normal", index
    )
    out["vector_state"] = _state(
        velocity_flat,
        velocity_near_zero,
        force_high,
        bullish_strengthening,
        bullish_weakening,
        bearish_strengthening,
        bearish_weakening,
    )
    return out
