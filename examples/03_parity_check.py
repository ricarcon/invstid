"""Compare INVSTID output with values from another implementation.

    python examples/03_parity_check.py --out output/parity

In practice the reference is an export from a charting platform or another
codebase, computed on the same bars. To stay self-contained (and to avoid
redistributing licensed market data) this example builds two references
itself and writes them to CSV:

* ``independent_reference.csv`` recomputes Vector velocity with a plain
  Python loop. It should agree to floating-point precision.
* ``rounded_reference.csv`` mimics a platform export that rounds to four
  decimals and starts later. Differences appear at the 1e-4 level and the
  missing warm-up rows are reported, not hidden.
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

import invstid


def plain_python_velocity(closes: list[float], length: int = 20, smoothing: int = 5) -> list[float]:
    def ema(values: list[float], n: int) -> list[float]:
        alpha, out, state = 2.0 / (n + 1.0), [], None
        for v in values:
            if np.isnan(v):
                out.append(np.nan if state is None else state)
                continue
            state = v if state is None else alpha * v + (1 - alpha) * state
            out.append(state)
        return out

    trend = ema(closes, length)
    raw = [np.nan] + [(b - a) / a * 10_000 for a, b in itertools.pairwise(trend)]
    return ema(raw, smoothing)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("output/parity"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    bars = invstid.generate_ohlcv(2_000, seed=3)
    computed = invstid.add_vector_features(bars)
    unix_seconds = (bars["timestamp_utc"] - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(seconds=1)

    independent = pd.DataFrame({"time": unix_seconds, "Velocity": plain_python_velocity(bars["close"].tolist())})
    independent.to_csv(args.out / "independent_reference.csv", index=False)

    rounded = pd.DataFrame({"time": unix_seconds, "Velocity": computed["vector_velocity_bps"].round(4)}).iloc[150:]
    rounded.to_csv(args.out / "rounded_reference.csv", index=False)

    for name in ("independent_reference.csv", "rounded_reference.csv"):
        reference = invstid.load_reference_csv(args.out / name, time_column="time")
        result = invstid.compare_to_reference(computed, reference, {"vector_velocity_bps": "Velocity"})
        print(f"\n## {name}\n")
        print(result.to_markdown())
        for tolerance in (1e-9, 1e-4):
            verdict = "PASS" if result.passed(tolerance) else "FAIL"
            print(f"max |error| <= {tolerance:g}: {verdict}")


if __name__ == "__main__":
    main()
