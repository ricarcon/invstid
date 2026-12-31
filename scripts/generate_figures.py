"""Regenerate the documentation figures in docs/images from synthetic data.

    python scripts/generate_figures.py

Figures are deterministic for a given NumPy/pandas/matplotlib version.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import invstid
from invstid.plotting import PANELS, plot_indicators

SEED = 7
HISTORY = 1_200
SHOWN = 300


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "docs" / "images")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    bars = invstid.generate_ohlcv(HISTORY, seed=SEED)
    frame = invstid.add_indicators(bars).tail(SHOWN)

    overview = plot_indicators(frame, title="All seven indicators on synthetic 5-minute bars")
    overview.savefig(args.out / "overview.png", dpi=110, bbox_inches="tight", metadata={"Software": None})
    written = ["overview.png"]

    for name in PANELS:
        fig = plot_indicators(frame, [name], figsize=(10.0, 4.2), title=f"{PANELS[name].label} on synthetic data")
        fig.savefig(args.out / f"{name}.png", dpi=110, bbox_inches="tight", metadata={"Software": None})
        written.append(f"{name}.png")

    for filename in written:
        print(args.out / filename)


if __name__ == "__main__":
    main()
