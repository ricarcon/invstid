"""Case study: validating an indicator's mathematics, then its agreement with another platform.

python examples/case_studies/indicator_validation.py

The illustrative half of docs/case_studies/indicator_validation.md, on
synthetic data:

1. Mathematical validation. Impulse body stress is recomputed from its
   written definition in a plain loop, with its own time-of-day lookup and
   NumPy's linear percentile, and compared with the package to 1e-9.
2. Vendor sensitivity. A "second feed" is made by moving the close of about
   10% of bars and the open of about 1% by one tick, the rates at which the
   original TradingView comparison's feeds disagreed. Indicators computed on
   both feeds are compared on all bars and on the bars whose OHLC agrees
   exactly. The comparison shows which indicators carry a price
   difference forward into later bars whose prices agree, which is why an
   exact-OHLC subset does not isolate implementation differences for every
   indicator.
"""

from __future__ import annotations

from collections import deque

import numpy as np
import pandas as pd

import invstid
from invstid.indicators.impulse import IMPULSE_BUCKETS

TICK = 0.25
CLOSE_RATE, OPEN_RATE = 0.10, 0.01
SERIES = {
    "impulse_body_stress": "Impulse body stress",
    "energy_impulse_z": "Energy pressure z",
    "vector_velocity_bps": "Vector velocity",
    "energy_z": "Energy z",
    "crowding_percentile": "Crowding percentile",
}


def plain_body_stress(bars: pd.DataFrame, lookback: int = 100, percentile: float = 95.0) -> list[float]:
    """Impulse body stress from its definition: score each bar, then add it to its bucket's history."""
    local = bars["timestamp_utc"].dt.tz_convert("America/New_York")
    minutes = (local.dt.hour * 60 + local.dt.minute).tolist()
    histories: dict[tuple[int, str], deque] = {}
    out = []
    for minute, o, c in zip(minutes, bars["open"], bars["close"], strict=True):
        bucket = next((number for number, _, start, end in IMPULSE_BUCKETS if start <= minute < end), 0)
        body = abs(c - o)
        if bucket == 0:
            out.append(np.nan)
            continue
        if c == o:
            out.append(0.0)
            continue
        colour = "green" if c > o else "red"
        history = histories.setdefault((bucket, colour), deque(maxlen=lookback))
        full = len(history) == lookback  # a bucket is scored only once its history is full
        threshold = np.percentile(list(history), percentile, method="linear") if full else np.nan
        stress = 100.0 * body / threshold if threshold and threshold > 0 else np.nan
        out.append(stress if colour == "green" else -stress)
        history.append(body)
    return out


def second_feed(bars: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """The same bars with a one-tick close difference on ~10% and an open difference on ~1% of bars."""
    other = bars.copy()
    for column, rate in (("close", CLOSE_RATE), ("open", OPEN_RATE)):
        moved = rng.random(len(other)) < rate
        shifted = other[column] + rng.choice([-TICK, TICK], len(other))
        inside = (shifted >= other["low"]) & (shifted <= other["high"])
        other.loc[moved & inside, column] = shifted[moved & inside]
    return other


def main() -> None:
    bars = invstid.generate_ohlcv(12_000, seed=41)

    print("1. Mathematical validation: Impulse body stress from its definition")
    computed = invstid.add_impulse_features(bars)
    reference = bars[["timestamp_utc"]].assign(stress=plain_body_stress(bars))
    result = invstid.compare_to_reference(computed, reference, {"impulse_body_stress": "stress"}, tolerances=(1e-9,))
    row = result.metrics.iloc[0]
    print(
        f"   {int(row['comparable_rows']):,} comparable bars, max |error| {row['max_abs_error']:.1e}, "
        f"missing only on one side: {int(row['computed_missing'] + row['reference_missing'])}; "
        f"within 1e-9: {'PASS' if result.passed(1e-9) else 'FAIL'}"
    )
    extreme = computed["impulse_extreme_upside"] | computed["impulse_extreme_downside"]
    consistent = (extreme == (computed["impulse_body_stress"].abs() >= 100)).all()
    print(f"   extreme flags match |stress| >= 100 on every bar: {consistent}\n")

    print("2. Vendor sensitivity: the same indicators on two feeds that differ by one tick on some bars")
    other = second_feed(bars, np.random.default_rng(7))
    names = ["vector", "energy", "crowding", "impulse"]
    a, b = invstid.add_indicators(bars, names), invstid.add_indicators(other, names)
    same = (bars[["open", "high", "low", "close"]] == other[["open", "high", "low", "close"]]).all(axis=1)
    print(
        f"   open identical on {(bars['open'] == other['open']).mean():.2%} of bars, close on "
        f"{(bars['close'] == other['close']).mean():.2%}; all four prices on {same.mean():.2%}"
    )
    warm = np.arange(len(bars)) >= 1_000  # compare after every window has filled
    rows = []
    for column, label in SERIES.items():
        for subset, mask in (("all bars", warm), ("identical-OHLC bars", warm & same.to_numpy())):
            x, y = a.loc[mask, column], b.loc[mask, column]
            ok = x.notna() & y.notna()
            exact = (x[ok] - y[ok]).abs() <= 1e-9
            rows.append(
                {
                    "series": label,
                    "subset": subset,
                    "bars": int(ok.sum()),
                    "correlation": np.corrcoef(x[ok], y[ok])[0, 1],
                    "mean_abs_error": (x[ok] - y[ok]).abs().mean(),
                    "identical_pct": 100 * exact.mean(),
                }
            )
    table = pd.DataFrame(rows).set_index(["series", "subset"])
    print(table.to_string(float_format=lambda v: f"{v:.7f}"))
    print(
        "\n   Energy's pressure z depends mostly on the current bar, so removing the bars whose prices"
        "\n   differ removes most of its error. Vector, Energy z and Crowding carry every earlier bar in"
        "\n   EMAs or rolling sums, so their error on identical-price bars hardly changes. Impulse lies"
        "\n   between: its thresholds remember earlier bodies of the same bucket."
    )


if __name__ == "__main__":
    main()
