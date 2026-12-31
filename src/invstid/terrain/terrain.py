"""Cross-sectional terrain: where each instrument sits in its own recent price distribution.

For every instrument in a universe::

    z_t        = (price_t - mean_W(price)) / std_W(price)     [W = window = 252, sample std, ddof=1]
                 (0 when the window is flat, undefined until W prices exist)

The *snapshot* takes the last ``window`` defined z-scores of each instrument
and estimates their density on bins shared by the whole universe::

    edges      = linspace(min(all z) - 1e-9, max(all z) + 1e-9, bins + 1)    [bins = 40]
    density_i  = histogram of instrument i's z-scores on ``edges``, normalized to integrate to 1

From each density row it reads the *peak* (the highest density and its bin)
and the *tail masses* (probability in bins whose centre is at least
``tail_threshold`` [2.0] above or below zero). The *summary* ranks
instruments by peak intensity (``hot`` = most concentrated, ``cold`` = most
spread out) and measures how concentrated intensity is across the universe::

    w_i            = peak_i / sum(peak)          (equal weights when the sum is 0)
    concentration  = max(w)
    top_k_share    = sum of the ``top_k`` [3] largest w
    entropy        = -sum(w log w) / log(N)      (0 for a single instrument)

A tall, narrow peak means an instrument has spent the window in a tight
range of its own distribution; a flat, wide density means it has moved
through many states. The terrain describes, it does not predict.

Prices are given per instrument, as a mapping of name to series or as the
columns of a DataFrame; missing values are dropped per instrument, so the
instruments need not share a calendar for the snapshot. The *time series*
aligns them: it keeps the timestamps where every instrument has a defined
z-score.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

__all__ = [
    "TerrainConfig",
    "TerrainSnapshot",
    "TerrainSummary",
    "rolling_zscore",
    "terrain_snapshot",
    "terrain_summary",
    "terrain_timeseries",
]

PriceInput = Mapping[str, pd.Series] | pd.DataFrame


@dataclass(frozen=True)
class TerrainConfig:
    """Parameters of the terrain model."""

    window: int = 252
    bins: int = 40
    tail_threshold: float = 2.0
    top_n: int = 5
    top_k: int = 3

    def __post_init__(self) -> None:
        if self.window <= 1:
            raise ValueError("window must be > 1")
        if self.bins <= 0:
            raise ValueError("bins must be > 0")
        if self.top_n < 1 or self.top_k < 1:
            raise ValueError("top_n and top_k must be >= 1")


@dataclass(frozen=True)
class TerrainSummary:
    """Hot and cold instruments and the dispersion of peak intensity across the universe."""

    hot: pd.DataFrame
    cold: pd.DataFrame
    concentration: float
    top_k_share: float
    entropy: float


@dataclass(frozen=True)
class TerrainSnapshot:
    """The terrain of a universe at one moment. See the module documentation for definitions.

    ``density`` has one row per instrument and one column per bin (labelled
    by bin centre). ``peaks`` has one row per instrument with
    ``peak_intensity``, ``peak_bin``, ``peak_z`` (the centre of that bin),
    ``tail_mass_pos`` and ``tail_mass_neg``. ``current_z`` holds each
    instrument's latest defined z-score.
    """

    instruments: tuple[str, ...]
    bin_edges: np.ndarray
    bin_centers: np.ndarray
    density: pd.DataFrame
    peaks: pd.DataFrame
    current_z: pd.Series
    summary: TerrainSummary
    config: TerrainConfig
    notes: tuple[str, ...] = field(default=())

    @property
    def bin_width(self) -> float:
        return float(self.bin_edges[1] - self.bin_edges[0])


def rolling_zscore(prices: pd.Series | np.ndarray, window: int) -> pd.Series:
    """Rolling z-score of a price series with the sample standard deviation (``ddof=1``).

    Undefined (NaN) until ``window`` prices exist; 0 where the window is flat.
    """
    if window <= 1:
        raise ValueError("window must be > 1")
    s = pd.Series(prices, dtype=float) if not isinstance(prices, pd.Series) else prices.astype(float)
    roll = s.rolling(window=window, min_periods=window)
    mean = roll.mean()
    std = roll.std(ddof=1)
    z = np.where(std > 0, (s - mean) / std, 0.0)
    z = np.where(mean.isna(), np.nan, z)
    return pd.Series(z.astype(float), index=s.index, name=s.name)


def _series_by_instrument(prices: PriceInput) -> dict[str, pd.Series]:
    if isinstance(prices, pd.DataFrame):
        items = {str(c): prices[c] for c in prices.columns}
    else:
        items = {str(k): pd.Series(v) for k, v in prices.items()}
    if not items:
        raise ValueError("prices must contain at least one instrument")
    return {name: pd.to_numeric(series, errors="coerce").dropna().astype(float) for name, series in items.items()}


def terrain_summary(peaks: pd.DataFrame, *, top_n: int = 5, top_k: int = 3) -> TerrainSummary:
    """Rank instruments by ``peak_intensity`` and measure its dispersion (see the module documentation)."""
    instruments = list(peaks.index)
    intensities = [float(v) for v in peaks["peak_intensity"]]
    n = len(intensities)
    order_desc = sorted(range(n), key=lambda i: intensities[i], reverse=True)
    order_asc = sorted(range(n), key=lambda i: intensities[i])

    def ranked(order: list[int]) -> pd.DataFrame:
        chosen = order[:top_n]
        return pd.DataFrame(
            {"instrument": [instruments[i] for i in chosen], "peak_intensity": [intensities[i] for i in chosen]}
        )

    total = sum(intensities)
    if n == 0:
        weights = []
    elif total == 0.0:
        weights = [1.0 / n] * n
    else:
        weights = [x / total for x in intensities]
    concentration = max(weights) if weights else 0.0
    top_k_share = sum(sorted(weights, reverse=True)[: min(top_k, n)])
    entropy = 0.0 if n <= 1 else -sum(w * math.log(w) for w in weights if w > 0) / math.log(n)
    return TerrainSummary(ranked(order_desc), ranked(order_asc), concentration, top_k_share, entropy)


def terrain_snapshot(prices: PriceInput, config: TerrainConfig | None = None) -> TerrainSnapshot:
    """The terrain of ``prices`` over each instrument's last ``window`` defined z-scores.

    An instrument with fewer than ``window`` prices has no defined z-score;
    it is given the single z-score 0 and a note is recorded.
    """
    cfg = config or TerrainConfig()
    series = _series_by_instrument(prices)
    instruments = tuple(series)
    samples: dict[str, np.ndarray] = {}
    current: dict[str, float] = {}
    notes: list[str] = []
    for name in instruments:
        z_full = rolling_zscore(series[name].to_numpy(), cfg.window).to_numpy()
        z_valid = z_full[~np.isnan(z_full)]
        if len(z_valid) == 0:
            notes.append(f"{name}: series too short for window={cfg.window}; z-scores defaulted to [0.0]")
            z_valid = np.array([0.0])
            current[name] = 0.0
        else:
            current[name] = float(z_full[-1]) if not np.isnan(z_full[-1]) else float(z_valid[-1])
        samples[name] = z_valid[-cfg.window :]

    all_z = np.concatenate([samples[name] for name in instruments])
    edges = np.linspace(float(np.min(all_z)) - 1e-09, float(np.max(all_z)) + 1e-09, cfg.bins + 1)
    centers = (edges[:-1] + edges[1:]) / 2.0
    bin_width = float(edges[1] - edges[0])

    rows = []
    peak_rows = []
    for name in instruments:
        density, _ = np.histogram(samples[name], bins=edges, density=True)
        density = density.astype(float)
        rows.append(density)
        peak = int(np.argmax(density))
        peak_rows.append(
            {
                "peak_intensity": float(density[peak]),
                "peak_bin": peak,
                "peak_z": float(centers[peak]),
                "tail_mass_pos": float(np.sum(density[centers >= cfg.tail_threshold]) * bin_width),
                "tail_mass_neg": float(np.sum(density[centers <= -cfg.tail_threshold]) * bin_width),
            }
        )
    index = pd.Index(instruments, name="instrument")
    density_frame = pd.DataFrame(np.vstack(rows), index=index, columns=pd.Index(centers, name="z"))
    peaks = pd.DataFrame(peak_rows, index=index)
    summary = terrain_summary(peaks, top_n=cfg.top_n, top_k=cfg.top_k)
    return TerrainSnapshot(
        instruments=instruments,
        bin_edges=edges,
        bin_centers=centers,
        density=density_frame,
        peaks=peaks,
        current_z=pd.Series(current, name="z").rename_axis("instrument"),
        summary=summary,
        config=cfg,
        notes=tuple(notes),
    )


def terrain_timeseries(prices: PriceInput, window: int = 252) -> pd.DataFrame:
    """Aligned rolling z-scores: one column per instrument, the last ``window`` shared timestamps.

    Only timestamps at which every instrument has a defined z-score are
    kept. The index is that of the input series.
    """
    series = _series_by_instrument(prices)
    z_by_instrument = {name: rolling_zscore(s, window).dropna() for name, s in series.items()}
    if any(len(z) == 0 for z in z_by_instrument.values()):
        common = pd.Index([])
    else:
        names = list(z_by_instrument)
        common = z_by_instrument[names[0]].index
        for name in names[1:]:
            common = common.intersection(z_by_instrument[name].index)
        common = common.sort_values()[-window:]
    frame = pd.DataFrame({name: z.reindex(common) for name, z in z_by_instrument.items()}, index=common)
    frame.columns.name = "instrument"
    return frame
