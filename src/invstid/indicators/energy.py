"""Energy: the accumulated balance of buying and selling pressure.

Each bar contributes a volume-weighted pressure according to how it closed.
Energy accumulates those contributions and expresses the balance as a
z-score against its own history.

Definitions (defaults in brackets)::

    range_t        = max(high_t - low_t, tick_size)                       [0.25]
    location_t     = ((close_t - low_t) - (high_t - close_t)) / range_t   (-1 at the low, +1 at the high)
    delta_t        = volume_t * location_t                                ("Close location" mode)
    volume_norm_t  = max(SMA(volume, z_len), 1)                           [z_len = 50]
    pressure_t     = delta_t / volume_norm_t
    impulse_z_t    = (pressure_t - SMA(pressure, z_len)) / max(popstd(pressure, z_len), 1e-6)
    green_t        = sum over energy_len bars of max(impulse_z, 0)        [energy_len = 20]
    red_t          = sum over energy_len bars of max(-impulse_z, 0)
    net_t          = green_t - red_t
    energy_z_t     = (net_t - SMA(net, energy_z_len)) / max(popstd(net, energy_z_len), 1e-6)   [100]
    energy_smooth  = EMA(energy_z, energy_smooth_len)                     [5, SMA-seeded]

``energy_z`` is the indicator value. ``energy_extreme_positive`` and
``energy_extreme_negative`` flag ``|energy_z| >= energy_extreme_threshold`` [1.75].

Two alternative ``delta_mode`` values are supported: ``"Up/down close"``
(signed full volume by close-to-close direction) and ``"Candle body"``
(signed full volume by close versus open).

``tick_size`` only matters on bars with zero range; set it to the instrument's
minimum price increment.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from invstid._pine import ema_sma_seed, floor_max, rolling_mean, rolling_population_std, rolling_sum
from invstid._validation import prepare_ohlcv

__all__ = ["DELTA_MODES", "EnergyConfig", "add_energy_features"]

DELTA_MODES = ("Close location", "Up/down close", "Candle body")


@dataclass(frozen=True)
class EnergyConfig:
    """Parameters for :func:`add_energy_features`."""

    delta_mode: str = "Close location"
    z_len: int = 50
    energy_len: int = 20
    energy_z_len: int = 100
    energy_extreme_threshold: float = 1.75
    energy_smooth_len: int = 5
    tick_size: float = 0.25

    def __post_init__(self) -> None:
        if self.delta_mode not in DELTA_MODES:
            raise ValueError(f"delta_mode must be one of {DELTA_MODES}")
        if self.z_len < 10:
            raise ValueError("z_len must be >= 10")
        if self.energy_len < 5:
            raise ValueError("energy_len must be >= 5")
        if self.energy_z_len < 20:
            raise ValueError("energy_z_len must be >= 20")
        if self.energy_smooth_len < 2:
            raise ValueError("energy_smooth_len must be >= 2")
        if self.energy_extreme_threshold < 0:
            raise ValueError("energy_extreme_threshold must be >= 0")
        if self.tick_size <= 0:
            raise ValueError("tick_size must be > 0")


def add_energy_features(df: pd.DataFrame, config: EnergyConfig | None = None) -> pd.DataFrame:
    """Return a copy of ``df`` with the Energy columns added.

    Required columns: ``timestamp_utc``, ``open``, ``high``, ``low``, ``close``, ``volume``.
    """
    config = config or EnergyConfig()
    out = prepare_ohlcv(df, ["open", "high", "low", "close", "volume"])
    open_, high, low, close, volume = (out[c] for c in ("open", "high", "low", "close", "volume"))

    out["energy_bar_range"] = np.maximum(high - low, config.tick_size)
    out["energy_close_location"] = ((close - low) - (high - close)) / out["energy_bar_range"]

    if config.delta_mode == "Close location":
        out["energy_delta_volume"] = volume * out["energy_close_location"]
    elif config.delta_mode == "Up/down close":
        prev_close = close.shift(1)
        out["energy_delta_volume"] = np.select([close > prev_close, close < prev_close], [volume, -volume], default=0.0)
    else:
        out["energy_delta_volume"] = np.select([close > open_, close < open_], [volume, -volume], default=0.0)

    out["energy_volume_norm"] = floor_max(rolling_mean(volume, config.z_len), 1.0)
    out["energy_flow_pressure"] = out["energy_delta_volume"] / out["energy_volume_norm"]
    out["energy_flow_mean"] = rolling_mean(out["energy_flow_pressure"], config.z_len)
    out["energy_flow_stdev"] = floor_max(rolling_population_std(out["energy_flow_pressure"], config.z_len), 0.000001)
    out["energy_impulse_z"] = (out["energy_flow_pressure"] - out["energy_flow_mean"]) / out["energy_flow_stdev"]

    z = out["energy_impulse_z"]
    out["energy_green"] = rolling_sum(z.clip(lower=0.0), config.energy_len)
    out["energy_red"] = rolling_sum((-z).clip(lower=0.0), config.energy_len)
    out["energy_net"] = out["energy_green"] - out["energy_red"]
    out["energy_mean"] = rolling_mean(out["energy_net"], config.energy_z_len)
    out["energy_stdev"] = floor_max(rolling_population_std(out["energy_net"], config.energy_z_len), 0.000001)
    out["energy_z"] = (out["energy_net"] - out["energy_mean"]) / out["energy_stdev"]
    out["energy_extreme_positive"] = out["energy_z"] >= config.energy_extreme_threshold
    out["energy_extreme_negative"] = out["energy_z"] <= -config.energy_extreme_threshold
    out["energy_smooth"] = ema_sma_seed(out["energy_z"], config.energy_smooth_len)
    return out
