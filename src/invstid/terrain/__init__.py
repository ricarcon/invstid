"""Cross-sectional terrain and heatmap models.

>>> import pandas as pd
>>> import invstid
>>> from invstid.terrain import TerrainConfig, terrain_snapshot
>>> closes = {f"SYN{i}": invstid.generate_ohlcv(400, seed=i)["close"] for i in range(4)}
>>> snap = terrain_snapshot(closes, TerrainConfig(window=100, bins=20))
>>> snap.density.shape
(4, 20)
>>> round(float((snap.density.iloc[0] * snap.bin_width).sum()), 6)
1.0
"""

from invstid.terrain.heatmap import COLOR_BY, NUMERIC_LEAF_FIELDS, SIZE_BY, heatmap_baseline, heatmap_nodes
from invstid.terrain.terrain import (
    TerrainConfig,
    TerrainSnapshot,
    TerrainSummary,
    rolling_zscore,
    terrain_snapshot,
    terrain_summary,
    terrain_timeseries,
)

__all__ = [
    "COLOR_BY",
    "NUMERIC_LEAF_FIELDS",
    "SIZE_BY",
    "TerrainConfig",
    "TerrainSnapshot",
    "TerrainSummary",
    "heatmap_baseline",
    "heatmap_nodes",
    "rolling_zscore",
    "terrain_snapshot",
    "terrain_summary",
    "terrain_timeseries",
]
