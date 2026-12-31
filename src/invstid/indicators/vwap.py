"""Session VWAP: the volume-weighted average price since the session opened, with bands.

Definitions (defaults in brackets)::

    typical_t    = (high_t + low_t + close_t) / 3
    vwap_t       = sum(typical * volume) / sum(volume)     since the session's first bar
                   (undefined while the session's volume is still 0)
    dist_t       = (close_t - vwap_t) / vwap_t
    stretch_z_t  = (dist_t - mean_W(dist)) / popstd_W(dist)          [W = distance_window = 20]
                   (undefined while the window is incomplete or flat)
    residual_t   = close_t - vwap_t
    sigma_t      = popstd_B(residual)                                 [B = band_window = 20]
    bands        = vwap_t +/- 1 sigma_t and +/- 2 sigma_t
    slope_t      = (x_t - x_{t-L}) / L, for the VWAP and its 2-sigma bands    [L = slope_lookback = 3]
    acceleration = slope_t - slope_{t-1}

The distance and band windows roll across session boundaries, as the rolling
windows of the Pine original do. Sessions default to
:data:`~invstid.sessions.CME_EQUITY_FUTURES` (18:00 New York); use
``Session("America/New_York", 0, 0)`` for New York calendar days or
``Session("UTC", 0, 0)`` for UTC days.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from invstid._pine import rolling_mean, rolling_population_std
from invstid._validation import TIMESTAMP_COLUMN, prepare_ohlcv
from invstid.sessions import CME_EQUITY_FUTURES, Session

__all__ = ["VWAPConfig", "add_vwap_features"]


@dataclass(frozen=True)
class VWAPConfig:
    """Parameters for :func:`add_vwap_features`."""

    distance_window: int = 20
    band_window: int = 20
    slope_lookback: int = 3
    session: Session = CME_EQUITY_FUTURES

    def __post_init__(self) -> None:
        for name in ("distance_window", "band_window", "slope_lookback"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1")


def _slope(series: pd.Series, lookback: int) -> pd.Series:
    return (series - series.shift(lookback)) / lookback


def add_vwap_features(df: pd.DataFrame, config: VWAPConfig | None = None) -> pd.DataFrame:
    """Return a copy of ``df`` with the session VWAP, its distance statistics, bands and slopes.

    Required columns: ``timestamp_utc``, ``high``, ``low``, ``close``,
    ``volume``. Added columns: ``vwap_session``, ``vwap``, ``vwap_dist``,
    ``vwap_dist_avg``, ``vwap_dist_std``, ``vwap_stretch_z``,
    ``vwap_residual``, ``vwap_band_sigma``, ``vwap_upper_1sigma``,
    ``vwap_lower_1sigma``, ``vwap_upper_2sigma``, ``vwap_lower_2sigma``,
    ``vwap_room_below_points`` (close minus the lower 2-sigma band),
    ``vwap_room_above_points`` (upper 2-sigma band minus close),
    ``vwap_slope``, ``vwap_acceleration``, ``vwap_upper_2sigma_slope``,
    ``vwap_upper_2sigma_acceleration``, ``vwap_lower_2sigma_slope`` and
    ``vwap_lower_2sigma_acceleration``.
    """
    cfg = config or VWAPConfig()
    out = prepare_ohlcv(df, ["high", "low", "close", "volume"])
    labels = cfg.session.session_dates(out[TIMESTAMP_COLUMN])

    typical = (out["high"] + out["low"] + out["close"]) / 3.0
    cum_pv = (typical * out["volume"]).groupby(labels, sort=False).cumsum()
    cum_volume = out["volume"].groupby(labels, sort=False).cumsum()
    vwap = pd.Series(np.where(cum_volume != 0.0, cum_pv / cum_volume, np.nan), index=out.index)

    dist = (out["close"] - vwap) / vwap
    dist_avg = rolling_mean(dist, cfg.distance_window)
    dist_std = rolling_population_std(dist, cfg.distance_window)
    residual = out["close"] - vwap
    sigma = rolling_population_std(residual, cfg.band_window)
    upper_2 = vwap + 2.0 * sigma
    lower_2 = vwap - 2.0 * sigma

    out["vwap_session"] = labels
    out["vwap"] = vwap
    out["vwap_dist"] = dist
    out["vwap_dist_avg"] = dist_avg
    out["vwap_dist_std"] = dist_std
    out["vwap_stretch_z"] = np.where(dist_std.notna() & (dist_std != 0.0), (dist - dist_avg) / dist_std, np.nan)
    out["vwap_residual"] = residual
    out["vwap_band_sigma"] = sigma
    out["vwap_upper_1sigma"] = vwap + sigma
    out["vwap_lower_1sigma"] = vwap - sigma
    out["vwap_upper_2sigma"] = upper_2
    out["vwap_lower_2sigma"] = lower_2
    out["vwap_room_below_points"] = out["close"] - lower_2
    out["vwap_room_above_points"] = upper_2 - out["close"]
    for name, series in (("vwap", vwap), ("vwap_upper_2sigma", upper_2), ("vwap_lower_2sigma", lower_2)):
        slope = _slope(series, cfg.slope_lookback)
        out[f"{name}_slope"] = slope
        out[f"{name}_acceleration"] = slope - slope.shift(1)
    return out
