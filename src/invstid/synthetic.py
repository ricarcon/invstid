"""Seeded synthetic OHLCV data for examples, tests and method development.

The generator produces intraday bars with features that matter to the
indicators in this package:

* trading sessions with a daily opening time, overnight closures and weekends;
* overnight gaps at each session open;
* fat-tailed returns (Student-t) with persistent volatility regimes;
* bar ranges, tick-size rounding and occasional unchanged closes;
* a U-shaped intraday volume profile with random dispersion.

The data is statistically plausible, not realistic: there is no
microstructure, no news, and no predictability by construction. Use it to
exercise code and study indicator mechanics, never to evaluate trading ideas.

The same ``seed`` and parameters always produce the same data within a given
NumPy version. NumPy does not guarantee identical random streams across major
versions; tests that need fixed values should store the generated frame.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import time

import numpy as np
import pandas as pd

__all__ = ["SyntheticMarket", "generate_ohlcv"]


@dataclass(frozen=True)
class SyntheticMarket:
    """Parameters of the synthetic market. Prices are in instrument points."""

    timezone: str = "America/New_York"
    session_open: time = time(18, 0)
    session_minutes: int = 23 * 60
    session_weekdays: tuple[int, ...] = (6, 0, 1, 2, 3)  # local weekday on which a session opens; Monday = 0
    bar_minutes: int = 5
    start_price: float = 20_000.0
    tick_size: float = 0.25
    drift_per_bar: float = 0.0
    volatility_per_bar: float = 0.0008
    volatility_regimes: tuple[float, ...] = (0.6, 1.0, 1.8)
    regime_persistence: float = 0.995
    tail_df: float | None = 5.0
    gap_volatility: float = 0.003
    mean_volume: float = 1_500.0
    volume_dispersion: float = 0.5

    def __post_init__(self) -> None:
        if self.bar_minutes < 1 or self.session_minutes < self.bar_minutes:
            raise ValueError("need bar_minutes >= 1 and session_minutes >= bar_minutes")
        if not self.session_weekdays or any(d not in range(7) for d in self.session_weekdays):
            raise ValueError("session_weekdays must contain weekday numbers 0-6")
        if self.start_price <= 0 or self.tick_size <= 0:
            raise ValueError("start_price and tick_size must be > 0")
        if self.volatility_per_bar < 0 or self.gap_volatility < 0:
            raise ValueError("volatilities must be >= 0")
        if not self.volatility_regimes or min(self.volatility_regimes) <= 0:
            raise ValueError("volatility_regimes must be positive multipliers")
        if not 0.0 <= self.regime_persistence <= 1.0:
            raise ValueError("regime_persistence must be in [0, 1]")
        if self.tail_df is not None and self.tail_df <= 2:
            raise ValueError("tail_df must be > 2 (finite variance) or None for normal returns")
        if self.mean_volume <= 0 or self.volume_dispersion < 0:
            raise ValueError("mean_volume must be > 0 and volume_dispersion >= 0")

    @classmethod
    def equity_index_futures(cls) -> SyntheticMarket:
        """23-hour sessions opening 18:00 New York time, Sunday to Thursday (the default)."""
        return cls()

    @classmethod
    def us_equity_rth(cls) -> SyntheticMarket:
        """Regular-hours US equity: 09:30–16:00 New York time, Monday to Friday, cent ticks."""
        return cls(
            session_open=time(9, 30),
            session_minutes=390,
            session_weekdays=(0, 1, 2, 3, 4),
            start_price=450.0,
            tick_size=0.01,
            volatility_per_bar=0.0012,
            gap_volatility=0.006,
            mean_volume=50_000.0,
        )


def _bar_times(market: SyntheticMarket, n_bars: int, start: str | pd.Timestamp) -> tuple[pd.DatetimeIndex, np.ndarray]:
    """Bar opening times (UTC) and each bar's position within its session."""
    bars_per_session = market.session_minutes // market.bar_minutes
    offsets = pd.to_timedelta(np.arange(bars_per_session) * market.bar_minutes, unit="min")
    day = pd.Timestamp(start).normalize()
    if day.tzinfo is not None:
        day = day.tz_localize(None)
    stamps: list[pd.DatetimeIndex] = []
    positions: list[np.ndarray] = []
    total = 0
    while total < n_bars:
        if day.weekday() in market.session_weekdays:
            opening = pd.Timestamp.combine(day.date(), market.session_open).tz_localize(
                market.timezone, nonexistent="shift_forward", ambiguous=False
            )
            take = min(bars_per_session, n_bars - total)
            stamps.append(pd.DatetimeIndex(opening + offsets[:take]).tz_convert("UTC"))
            positions.append(np.arange(take))
            total += take
        day += pd.Timedelta(days=1)
    return stamps[0].append(stamps[1:]) if len(stamps) > 1 else stamps[0], np.concatenate(positions)


def _round_to_tick(values: np.ndarray, tick: float, mode: str) -> np.ndarray:
    scaled = values / tick
    if mode == "nearest":
        rounded = np.round(scaled)
    elif mode == "up":
        rounded = np.ceil(scaled - 1e-9)
    else:
        rounded = np.floor(scaled + 1e-9)
    return np.round(rounded * tick, 10)


def generate_ohlcv(
    n_bars: int = 5_000,
    *,
    market: SyntheticMarket | None = None,
    start: str | pd.Timestamp = "2024-01-07",
    seed: int = 0,
) -> pd.DataFrame:
    """Generate ``n_bars`` synthetic bars.

    Returns a DataFrame with ``timestamp_utc`` (bar opening time, UTC),
    ``open``, ``high``, ``low``, ``close`` (floats on the tick grid) and
    ``volume`` (integers). Sessions start on the first eligible day on or
    after ``start`` (interpreted in the market's local time zone).
    """
    if int(n_bars) != n_bars or n_bars < 1:
        raise ValueError("n_bars must be a positive integer")
    market = market or SyntheticMarket()
    rng = np.random.default_rng(seed)
    timestamps, position = _bar_times(market, int(n_bars), start)
    n = len(timestamps)
    bars_per_session = market.session_minutes // market.bar_minutes

    # Volatility regimes: a Markov chain that stays put with probability `regime_persistence`.
    regimes = np.asarray(market.volatility_regimes, dtype=float)
    switch = rng.random(n) > market.regime_persistence
    jumps = rng.integers(1, max(len(regimes), 2), size=n)
    state = np.empty(n, dtype=int)
    current = min(1, len(regimes) - 1)
    for i in range(n):
        if switch[i] and len(regimes) > 1:
            current = (current + jumps[i]) % len(regimes)
        state[i] = current
    sigma = market.volatility_per_bar * regimes[state]

    if market.tail_df is None:
        shocks = rng.standard_normal(n)
    else:
        shocks = rng.standard_t(market.tail_df, size=n) * np.sqrt((market.tail_df - 2.0) / market.tail_df)
    returns = market.drift_per_bar + sigma * shocks
    gaps = np.where(position == 0, market.gap_volatility * rng.standard_normal(n), 0.0)
    gaps[0] = 0.0
    wick_up = np.abs(rng.standard_normal(n)) * sigma * 0.5
    wick_down = np.abs(rng.standard_normal(n)) * sigma * 0.5

    log_close = np.log(market.start_price) + np.cumsum(gaps + returns)
    log_open = log_close - returns
    close = _round_to_tick(np.exp(log_close), market.tick_size, "nearest")
    open_ = _round_to_tick(np.exp(log_open), market.tick_size, "nearest")
    open_[0] = _round_to_tick(np.array([market.start_price]), market.tick_size, "nearest")[0]
    body_high = np.maximum(open_, close)
    body_low = np.minimum(open_, close)
    high = np.maximum(_round_to_tick(body_high * np.exp(wick_up), market.tick_size, "up"), body_high)
    low = np.minimum(_round_to_tick(body_low * np.exp(-wick_down), market.tick_size, "down"), body_low)

    x = position / max(bars_per_session - 1, 1)
    profile = 1.0 + (2.0 * x - 1.0) ** 2
    noise = np.exp(market.volume_dispersion * rng.standard_normal(n) - market.volume_dispersion**2 / 2.0)
    activity = 1.0 + 0.5 * np.abs(shocks)
    volume = np.maximum(np.round(market.mean_volume * profile * noise * activity / 1.5), 1).astype(np.int64)

    return pd.DataFrame(
        {
            "timestamp_utc": timestamps,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
        }
    )
