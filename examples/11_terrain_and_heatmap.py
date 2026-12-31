"""Cross-sectional terrain and a treemap heatmap for a synthetic universe.

python examples/11_terrain_and_heatmap.py [--plot output/terrain.png]

Twelve synthetic instruments in three made-up sectors stand in for a
universe. The terrain shows, for each instrument, how its rolling z-scores
over the last year are distributed: a tall, narrow peak means it has stayed
in one part of its range, a flat density means it has moved through many.
The heatmap step assembles treemap nodes coloured by the daily return and
sized by a made-up market value. No real instruments or data are involved.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

import invstid
from invstid.terrain import TerrainConfig, heatmap_nodes, terrain_snapshot, terrain_timeseries

SECTORS = ("Sector A", "Sector B", "Sector C")


def synthetic_universe(n: int = 12) -> tuple[pd.DataFrame, dict[str, pd.Series]]:
    market = replace(invstid.SyntheticMarket.us_equity_rth(), bar_minutes=390, volatility_per_bar=0.012)
    closes = {}
    for i in range(n):
        symbol = f"SYN{i + 1:02d}"
        bars = invstid.generate_ohlcv(600, market=replace(market, start_price=20.0 + 15 * i), seed=100 + i)
        closes[symbol] = bars.set_index("timestamp_utc")["close"]
    rng = np.random.default_rng(1)
    universe = pd.DataFrame(
        {
            "symbol": list(closes),
            "name": [f"Synthetic {k}" for k in closes],
            "sector": [SECTORS[i % 3] for i in range(n)],
            "industry": [f"Industry {i % 4}" for i in range(n)],
            "market_cap": rng.uniform(5, 200, n).round(1) * 1e9,
        }
    )
    return universe, closes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plot", type=Path, help="write a terrain figure to this path")
    args = parser.parse_args()

    universe, closes = synthetic_universe()
    snapshot = terrain_snapshot(closes, TerrainConfig(window=252, bins=30))
    print("Peaks (one row per instrument):")
    print(snapshot.peaks.round(3), "\n")
    summary = snapshot.summary
    print("Most concentrated:", ", ".join(summary.hot["instrument"]))
    print("Most spread out:  ", ", ".join(summary.cold["instrument"]))
    print(
        f"Concentration {summary.concentration:.3f}, top-3 share {summary.top_k_share:.3f}, "
        f"normalized entropy {summary.entropy:.3f}\n"
    )

    series = terrain_timeseries(closes, window=60)
    print(f"Aligned z-scores: {series.shape[0]} dates x {series.shape[1]} instruments")
    print(series.tail(3).round(2), "\n")

    nodes = heatmap_nodes(universe, closes, snapshot=snapshot, color_by="daily_return", size_by="market_cap")
    print("Heatmap nodes (groups first, then leaves by size):")
    print(nodes[["id", "type", "parent", "price", "daily_return", "terrain_rank", "size_value"]].round(3).to_string())

    if args.plot:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(10, 5))
        image = ax.imshow(snapshot.density.to_numpy(), aspect="auto", cmap="viridis")
        ax.set_yticks(range(len(snapshot.instruments)), snapshot.instruments)
        ticks = np.linspace(0, len(snapshot.bin_centers) - 1, 7).round().astype(int)
        ax.set_xticks(ticks, [f"{snapshot.bin_centers[t]:.1f}" for t in ticks])
        ax.set_xlabel("rolling z-score")
        ax.set_title("Terrain: density of each instrument's z-scores over the last 252 bars (synthetic)")
        fig.colorbar(image, ax=ax, label="density")
        fig.tight_layout()
        args.plot.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.plot, dpi=120)
        print(f"\nwrote {args.plot}")


if __name__ == "__main__":
    main()
