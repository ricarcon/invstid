"""Plot price and all seven indicators on synthetic data.

    python examples/02_plot_indicators.py --out output/indicators.png

Requires the ``viz`` extra: ``pip install "invstid[viz]"``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import invstid
from invstid.plotting import plot_indicators


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("output/indicators.png"))
    parser.add_argument("--bars", type=int, default=1_200, help="bars to generate (warm-up included)")
    parser.add_argument("--show", type=int, default=300, help="most recent bars to plot")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    bars = invstid.generate_ohlcv(args.bars, seed=args.seed)
    frame = invstid.add_indicators(bars)  # calculate on the full history, then plot the tail
    fig = plot_indicators(frame.tail(args.show), title=f"INVSTID indicators on synthetic data (seed {args.seed})")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=130, bbox_inches="tight")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
