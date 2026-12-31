"""Leg sequences: what followed similar legs, compared with the base rate, walk-forward.

python examples/10_leg_sequences.py

A synthetic case study. Prices are split into alternating ZigZag legs. For
every leg the example records what the next leg did (did it reverse the
whole leg, how large and how long was it) and describes the leg with a few
geometric features. It then walks forward through the legs: each leg is
predicted only from legs whose outcome was already known at the leg's
confirming bar, with the unconditional base rate, a bucketed estimate and a
nearest-neighbour estimate.

The conditional methods beat the base rate here, on a random walk. That is
not a forecast of price: it is built into the ZigZag. The next leg reverses
the current one exactly when it is at least as long, and every confirmed leg
is at least the threshold long, so a leg barely above the threshold is
almost always reversed while a long leg rarely is. The example prints this
directly. Always compare against such construction effects before reading
anything into leg statistics; the direction of the next leg is fixed (legs
alternate) and nothing here predicts it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import invstid
from invstid.legs import (
    BucketedLegPredictor,
    BucketSpec,
    DirectionBuckets,
    KNNLegPredictor,
    QuantileBuckets,
    UnconditionalLegPredictor,
    UnseenBucketError,
    leg_features,
    next_leg_outcomes,
    zigzag_legs,
)

THRESHOLD = 0.004  # a leg must be retraced by 0.4 % to be confirmed
DISTANCE = ["lag0_magnitude_normalized", "lag0_ratio", "lag1_magnitude_normalized", "lag1_ratio"]
MIN_HISTORY = 300
STEP = 4  # predict every fourth leg to keep the example quick


def main() -> None:
    bars = invstid.add_atr_features(invstid.generate_ohlcv(40_000, seed=12))
    legs = zigzag_legs(bars, THRESHOLD, scale="atr").dropna(subset=["scale"]).reset_index(drop=True)
    features = leg_features(legs, depth=2)
    outcomes = next_leg_outcomes(legs)
    print(f"{len(bars):,} bars -> {len(legs):,} confirmed legs")
    print(legs[["direction", "start_time", "end_time", "start_price", "end_price", "duration_bars"]].head(), "\n")

    usable = outcomes["reversal"].notna() & features[DISTANCE].notna().all(axis=1)
    reversed_ = outcomes.loc[usable, "reversal"].astype(float)
    print(f"Share of legs fully reversed by the next leg: {reversed_.mean():.3f}")
    size = pd.qcut(legs.loc[usable, "magnitude"] / legs.loc[usable, "start_price"], 3, labels=["short", "mid", "long"])
    by_size = reversed_.groupby(size, observed=True).mean()
    print("...by the size of the leg (the construction effect described above):")
    for label, rate in by_size.items():
        print(f"  {label:6s} legs: {rate:.3f}")
    print()

    specs = [
        BucketSpec("lag0_direction", DirectionBuckets()),
        BucketSpec("lag0_magnitude_normalized", QuantileBuckets()),
    ]
    rows = []
    for i in range(0, len(legs), STEP):
        if not usable.iloc[i]:
            continue
        # Only legs whose next leg had been confirmed by this leg's confirming bar.
        known = usable & (outcomes["known_at_bar"] <= legs.loc[i, "confirm_bar"])
        if known.sum() < MIN_HISTORY:
            continue
        hist_f, hist_o = features[known], outcomes[known]
        base = UnconditionalLegPredictor.fit(hist_o).predict()
        try:
            bucket = BucketedLegPredictor.fit(hist_f, hist_o, specs).predict(features.iloc[i])
        except UnseenBucketError:
            bucket = base
        knn = KNNLegPredictor.fit(hist_f, hist_o, DISTANCE, k=50).predict(features.iloc[i])
        rows.append(
            {
                "actual": float(outcomes.loc[i, "reversal"]),
                "base_rate": base.reversal_probability,
                "bucketed": bucket.reversal_probability,
                "knn": knn.reversal_probability,
                "knn_median_size_atr": knn.magnitude_normalized.p50,
                "actual_size_atr": outcomes.loc[i, "magnitude_normalized"],
            }
        )
    walk = pd.DataFrame(rows)
    print(f"Walk-forward predictions: {len(walk):,} legs")
    print("Brier score of the reversal probability (lower is better):")
    for method in ("base_rate", "bucketed", "knn"):
        brier = float(np.mean((walk[method] - walk["actual"]) ** 2))
        print(f"  {method:10s} {brier:.4f}")
    error = (walk["knn_median_size_atr"] - walk["actual_size_atr"]).abs().median()
    print(f"Median absolute error of the KNN median next-leg size: {error:.2f} ATR")

    prediction = KNNLegPredictor.fit(features[usable], outcomes[usable], DISTANCE, k=50).predict(features.iloc[-1])
    print("\nLatest leg, 50 nearest historical legs:")
    for key, value in prediction.as_dict().items():
        print(f"  {key:26s} {value:.3f}" if isinstance(value, float) else f"  {key:26s} {value}")


if __name__ == "__main__":
    main()
