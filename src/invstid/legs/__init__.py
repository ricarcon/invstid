"""Generic leg-sequence analysis: legs, what followed them, and base-rate predictions.

>>> import invstid
>>> from invstid.legs import KNNLegPredictor, leg_features, next_leg_outcomes, zigzag_legs
>>> bars = invstid.add_atr_features(invstid.generate_ohlcv(6_000, seed=5))
>>> legs = zigzag_legs(bars, 0.004, scale="atr").dropna(subset=["scale"]).reset_index(drop=True)
>>> features, outcomes = leg_features(legs, depth=2), next_leg_outcomes(legs)
>>> train = outcomes["reversal"].notna() & features.notna().all(axis=1)
>>> knn = KNNLegPredictor.fit(features[train], outcomes[train], ["lag0_magnitude", "lag0_ratio"], k=20)
>>> prediction = knn.predict(features.iloc[-1])
>>> prediction.support
20

The module provides a transparent ZigZag leg detector, but any table of
alternating legs with the same columns can be used. Predictions are
historical frequencies, not trading signals.
"""

from invstid.legs.outcomes import leg_features, next_leg_outcomes
from invstid.legs.predictors import (
    BucketedLegPredictor,
    BucketSpec,
    DirectionBuckets,
    KNNLegPredictor,
    LegPrediction,
    NoEligibleNeighborsError,
    QuantileBuckets,
    Quartiles,
    ThresholdBuckets,
    UnconditionalLegPredictor,
    UnseenBucketError,
    summarize_outcomes,
)
from invstid.legs.zigzag import LEG_COLUMNS, zigzag_legs

__all__ = [
    "LEG_COLUMNS",
    "BucketSpec",
    "BucketedLegPredictor",
    "DirectionBuckets",
    "KNNLegPredictor",
    "LegPrediction",
    "NoEligibleNeighborsError",
    "QuantileBuckets",
    "Quartiles",
    "ThresholdBuckets",
    "UnconditionalLegPredictor",
    "UnseenBucketError",
    "leg_features",
    "next_leg_outcomes",
    "summarize_outcomes",
    "zigzag_legs",
]
