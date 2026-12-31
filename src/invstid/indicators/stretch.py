"""Stretch: how unusually far price is from its trend EMA, adjusted for session gaps.

Definitions (defaults in brackets)::

    ema_t      = EMA(close, ema_length)                       [50, SMA-seeded]
    d_t        = (close_t - ema_t) / ema_t
    z_raw_t    = (d_t - mean_W(d)) / popstd_W(d)              [W = window_size = 20]

Overnight gap normalization (when ``use_gap_norm``)::

    gap_s      = ln(open of session s / close of session s-1)
    gap_z_s    = rolling z-score of gap_s over gap_lookback sessions      [20]
    weight_t   = 0.5 ** (bars_from_open_t / gap_half_life)                [5.0]
    adj_t      = gap_alpha * clip(gap_z_s, -gap_cap, gap_cap) * weight_t  [0.8, 3.0]
                 if gap_z_s and z_raw_t have the same sign, else 0
    z_adj_t    = z_raw_t - adj_t

``stretch_z_adjusted`` is the indicator value. ``stretch_extreme_up`` and
``stretch_extreme_down`` flag ``|z_adj| > extreme_threshold`` [2.0].
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from invstid._pine import ema_sma_seed, rolling_mean, rolling_population_std
from invstid._validation import TIMESTAMP_COLUMN, prepare_ohlcv
from invstid.sessions import CME_EQUITY_FUTURES, Session

__all__ = ["StretchConfig", "add_stretch_features"]


@dataclass(frozen=True)
class StretchConfig:
    """Parameters for :func:`add_stretch_features`."""

    ema_length: int = 50
    window_size: int = 20
    use_gap_norm: bool = True
    gap_lookback: int = 20
    gap_half_life: float = 5.0
    gap_cap: float = 3.0
    gap_alpha: float = 0.8
    extreme_threshold: float = 2.0
    session: Session = field(default_factory=lambda: CME_EQUITY_FUTURES)

    def __post_init__(self) -> None:
        if self.ema_length < 1:
            raise ValueError("ema_length must be >= 1")
        if self.window_size < 1:
            raise ValueError("window_size must be >= 1")
        if self.gap_lookback < 1:
            raise ValueError("gap_lookback must be >= 1")
        if self.gap_half_life < 0:
            raise ValueError("gap_half_life must be >= 0")
        if self.gap_cap < 0:
            raise ValueError("gap_cap must be >= 0")
        if self.extreme_threshold < 0:
            raise ValueError("extreme_threshold must be >= 0")


def _zscore_zero_when_flat(value: pd.Series, mean: pd.Series, std: pd.Series) -> np.ndarray:
    """z-score that is 0 when the window is flat and NaN while it is incomplete."""
    return np.where(
        std.notna() & (std != 0.0),
        (value - mean) / std,
        np.where(std.eq(0.0), 0.0, np.nan),
    )


def _session_gap_table(out: pd.DataFrame, session_date: pd.Series, config: StretchConfig) -> pd.DataFrame:
    """Per-session gap, its rolling statistics and z-score."""
    frame = pd.DataFrame({"session_date": session_date, "open": out["open"], "close": out["close"]})
    daily = frame.groupby("session_date", sort=True).agg(
        session_open=("open", "first"), session_close=("close", "last")
    )
    gap = np.log(daily["session_open"] / daily["session_close"].shift(1))
    mean = gap.rolling(config.gap_lookback, min_periods=config.gap_lookback).mean()
    std = rolling_population_std(gap, config.gap_lookback)
    return pd.DataFrame(
        {
            "stretch_gap_raw_daily": gap,
            "stretch_gap_mean_daily": mean,
            "stretch_gap_std_daily": std,
            "stretch_gap_z_daily": _zscore_zero_when_flat(gap, mean, std),
        },
        index=daily.index,
    )


def add_stretch_features(df: pd.DataFrame, config: StretchConfig | None = None) -> pd.DataFrame:
    """Return a copy of ``df`` with the Stretch columns added.

    Required columns: ``timestamp_utc``, ``open``, ``close``. Rows are sorted
    by time and duplicate timestamps are dropped (see the API reference).
    """
    config = config or StretchConfig()
    out = prepare_ohlcv(df, ["open", "close"])
    close = out["close"]

    out["stretch_ema"] = ema_sma_seed(close, config.ema_length)
    out["stretch_dist"] = (close - out["stretch_ema"]) / out["stretch_ema"]
    out["stretch_dist_avg"] = rolling_mean(out["stretch_dist"], config.window_size)
    out["stretch_dist_std"] = rolling_population_std(out["stretch_dist"], config.window_size)
    out["stretch_z_raw"] = _zscore_zero_when_flat(out["stretch_dist"], out["stretch_dist_avg"], out["stretch_dist_std"])

    session_date = config.session.session_dates(out[TIMESTAMP_COLUMN])
    gaps = _session_gap_table(out, session_date, config)
    for column in gaps.columns:
        out[column] = session_date.map(gaps[column]).astype(float).to_numpy()

    out["stretch_bars_from_open"] = config.session.bars_from_open(out[TIMESTAMP_COLUMN]).to_numpy()
    if config.gap_half_life > 0:
        out["stretch_gap_weight"] = np.power(0.5, out["stretch_bars_from_open"] / config.gap_half_life)
    else:
        out["stretch_gap_weight"] = 0.0

    raw_z = out["stretch_z_raw"]
    gap_z = out["stretch_gap_z_daily"]
    out["stretch_same_direction"] = (
        gap_z.notna() & raw_z.notna() & (gap_z != 0.0) & (raw_z != 0.0) & (np.sign(gap_z) == np.sign(raw_z))
    )
    out["stretch_gap_z_capped"] = gap_z.clip(lower=-config.gap_cap, upper=config.gap_cap)
    out["stretch_gap_base"] = config.gap_alpha * out["stretch_gap_z_capped"]
    if config.use_gap_norm:
        out["stretch_gap_adjustment"] = np.where(
            out["stretch_same_direction"], out["stretch_gap_base"] * out["stretch_gap_weight"], 0.0
        )
    else:
        out["stretch_gap_adjustment"] = 0.0

    out["stretch_z_adjusted"] = out["stretch_z_raw"] - out["stretch_gap_adjustment"]
    out["stretch_extreme_up"] = out["stretch_z_adjusted"] > config.extreme_threshold
    out["stretch_extreme_down"] = out["stretch_z_adjusted"] < -config.extreme_threshold
    return out
