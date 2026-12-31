"""Predict the next leg's outcome from what followed similar legs in the past.

Three methods summarize historical outcomes (from
:func:`~invstid.legs.next_leg_outcomes`) in the same way and differ only in
*which* history they summarize:

* :class:`UnconditionalLegPredictor` uses every historical leg (a base rate).
* :class:`BucketedLegPredictor` uses the legs that fall into the same bucket,
  defined by one or more bucketed features.
* :class:`KNNLegPredictor` uses the ``k`` legs nearest in feature space,
  equally weighted or weighted by inverse distance.

The summary (:class:`LegPrediction`) holds the probability that the next leg
reverses the current one, the complementary continuation probability, and
the quartiles of the next leg's magnitude, normalized magnitude (when
available), duration in bars and duration in time (when available).

Unweighted quartiles are ``numpy.quantile`` (linear, definition 7). Weighted
quartiles use the extension of the same rule described in
:mod:`invstid.stats` (equal weights reproduce the unweighted values exactly).

KNN distances standardize each distance feature with the mean and the
population standard deviation (ddof = 0) of its finite historical values (a
feature with zero spread contributes 0) and take the root mean square of
the differences over the features that are finite in *both* legs. A
historical leg is eligible only if at least ``ceil(min_overlap_fraction *
number of features)`` features overlap. Ties in distance are broken by
position. With inverse-distance weighting ``w = 1 / (d + epsilon)``,
normalized; if any selected neighbour is at distance 0, only the
zero-distance neighbours are used, equally weighted.

Predictions describe historical frequencies on the legs supplied. They are
not trading signals.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import timedelta
from typing import Protocol, runtime_checkable

import numpy as np
import pandas as pd

from invstid.statespace.space import NoEligibleNeighborsError
from invstid.stats.distribution import _weighted_quantile_sorted

__all__ = [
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
    "summarize_outcomes",
]

MISSING = "MISSING"
_QS = (0.25, 0.5, 0.75)


@dataclass(frozen=True)
class Quartiles:
    """25th, 50th and 75th percentiles."""

    p25: float | timedelta
    p50: float | timedelta
    p75: float | timedelta


@dataclass(frozen=True)
class LegPrediction:
    """Summary of the historical outcomes a predictor selected for a query.

    ``neighbors`` (KNN only) lists the selected historical legs by
    ``position`` in the training data, with their index label, ``distance``
    and ``weight``.
    """

    method: str
    support: int
    reversal_probability: float
    continuation_probability: float
    magnitude: Quartiles
    duration_bars: Quartiles
    magnitude_normalized: Quartiles | None = None
    duration: Quartiles | None = None
    neighbors: pd.DataFrame | None = field(default=None, repr=False)

    def as_dict(self) -> dict[str, object]:
        """Flat dict of the summary (without ``neighbors``)."""
        out: dict[str, object] = {
            "method": self.method,
            "support": self.support,
            "reversal_probability": self.reversal_probability,
            "continuation_probability": self.continuation_probability,
        }
        for name in ("magnitude", "magnitude_normalized", "duration_bars", "duration"):
            quartiles = getattr(self, name)
            for q in ("p25", "p50", "p75"):
                out[f"{name}_{q}"] = None if quartiles is None else getattr(quartiles, q)
        return out


# --- shared reduction ---------------------------------------------------------------------------


def _clean_outcomes(outcomes: pd.DataFrame) -> pd.DataFrame:
    missing = sorted({"reversal", "magnitude", "duration_bars"} - set(outcomes.columns))
    if missing:
        raise ValueError(f"outcomes is missing columns: {missing}")
    if outcomes["reversal"].isna().any():
        raise ValueError("outcomes has rows without an outcome (such as the last leg); drop them first")
    for column in ("magnitude", "magnitude_normalized", "duration_bars"):
        if column in outcomes.columns:
            values = outcomes[column].astype("float64").to_numpy(na_value=np.nan)
            if not np.isfinite(values).all():
                raise ValueError(f"outcomes.{column} must be finite; drop rows where it is not")
    return outcomes


def _unweighted(values: np.ndarray) -> Quartiles:
    return Quartiles(*(float(np.quantile(values, q)) for q in _QS))


def _weighted(values: np.ndarray, weights: Sequence[float]) -> Quartiles:
    pairs = sorted(zip(values.tolist(), weights, strict=True), key=lambda pair: pair[0])
    return Quartiles(*(_weighted_quantile_sorted(pairs, q) for q in _QS))


def summarize_outcomes(
    outcomes: pd.DataFrame, weights: Sequence[float] | None = None, *, method: str = "custom"
) -> LegPrediction:
    """Reduce outcome rows to a :class:`LegPrediction`, optionally weighted.

    ``weights`` must be finite, positive and sum to 1. Without weights the
    reversal probability is the fraction of reversals; with weights it is the
    weight of the reversals.
    """
    outcomes = _clean_outcomes(outcomes)
    n = len(outcomes)
    if n == 0:
        raise ValueError("cannot summarize zero outcomes")
    reversal = outcomes["reversal"].astype(bool).to_numpy()
    if weights is None:
        reversal_probability = int(reversal.sum()) / n

        def quartiles(values: np.ndarray) -> Quartiles:
            return _unweighted(values)

    else:
        w = tuple(float(x) for x in weights)
        if len(w) != n:
            raise ValueError("outcomes and weights must have equal length")
        if any(not math.isfinite(x) or x <= 0.0 for x in w) or abs(sum(w) - 1.0) > 1e-9:
            raise ValueError("weights must be finite, positive and sum to 1")
        reversal_probability = min(1.0, max(0.0, sum(x for x, r in zip(w, reversal, strict=True) if r)))

        def quartiles(values: np.ndarray) -> Quartiles:
            return _weighted(values, w)

    def column(name: str) -> np.ndarray:
        return outcomes[name].astype("float64").to_numpy()

    magnitude_normalized = None
    if "magnitude_normalized" in outcomes.columns:
        magnitude_normalized = quartiles(column("magnitude_normalized"))
    duration = None
    if "duration" in outcomes.columns:
        seconds = np.array([d.total_seconds() for d in pd.to_timedelta(outcomes["duration"])], dtype=float)
        q = quartiles(seconds)
        duration = Quartiles(*(pd.Timedelta(timedelta(seconds=getattr(q, name))) for name in ("p25", "p50", "p75")))
    return LegPrediction(
        method=method,
        support=n,
        reversal_probability=reversal_probability,
        continuation_probability=1.0 - reversal_probability,
        magnitude=quartiles(column("magnitude")),
        duration_bars=quartiles(column("duration_bars")),
        magnitude_normalized=magnitude_normalized,
        duration=duration,
    )


# --- unconditional ------------------------------------------------------------------------------


@dataclass(frozen=True)
class UnconditionalLegPredictor:
    """The base rate: every historical outcome, equally weighted."""

    prediction: LegPrediction

    @classmethod
    def fit(cls, outcomes: pd.DataFrame) -> UnconditionalLegPredictor:
        return cls(summarize_outcomes(outcomes, method="unconditional"))

    def predict(self, features: Mapping[str, float] | pd.Series | None = None) -> LegPrediction:
        """The same summary for every query; ``features`` is accepted for a uniform interface."""
        return self.prediction


# --- bucketed -----------------------------------------------------------------------------------


class UnseenBucketError(LookupError):
    """No historical leg falls into the query's bucket."""


def _bucket_value(value: float, name: str) -> float | None:
    value = float(value)
    if math.isnan(value):
        return None
    if math.isinf(value):
        raise ValueError(f"{name} cannot bucket an infinite value")
    return value


@runtime_checkable
class BucketStrategy(Protocol):
    def fit(self, values: Sequence[float]) -> BucketStrategy: ...

    def bucket(self, value: float) -> str: ...


@dataclass(frozen=True)
class DirectionBuckets:
    """``"up"`` for a positive value, otherwise ``"down"``."""

    def fit(self, values: Sequence[float]) -> DirectionBuckets:
        return self

    def bucket(self, value: float) -> str:
        v = _bucket_value(value, "DirectionBuckets")
        return MISSING if v is None else ("up" if v > 0 else "down")


@dataclass(frozen=True)
class ThresholdBuckets:
    """``high_label`` at or above ``threshold``, otherwise ``low_label``."""

    threshold: float
    low_label: str = "low"
    high_label: str = "high"

    def fit(self, values: Sequence[float]) -> ThresholdBuckets:
        return self

    def bucket(self, value: float) -> str:
        v = _bucket_value(value, "ThresholdBuckets")
        return MISSING if v is None else (self.high_label if v >= self.threshold else self.low_label)


@dataclass(frozen=True)
class QuantileBuckets:
    """Buckets cut at quantiles of the training values (``labels`` has one more entry than ``quantiles``).

    A value below the first cut point gets the first label, and so on; a
    value at or above the last cut point gets the last label.
    """

    quantiles: tuple[float, ...] = (1 / 3, 2 / 3)
    labels: tuple[str, ...] = ("low", "medium", "high")
    cutpoints: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        if len(self.labels) != len(self.quantiles) + 1:
            raise ValueError("labels must have one more entry than quantiles")
        if self.cutpoints is not None and len(self.cutpoints) != len(self.quantiles):
            raise ValueError("cutpoints must match quantiles")

    def fit(self, values: Sequence[float]) -> QuantileBuckets:
        finite = [float(v) for v in values if math.isfinite(float(v))]
        if not finite:
            raise ValueError("QuantileBuckets needs at least one finite value to fit")
        array = np.asarray(finite, dtype=float)
        return replace(self, cutpoints=tuple(float(np.quantile(array, q)) for q in self.quantiles))

    def bucket(self, value: float) -> str:
        if self.cutpoints is None:
            raise ValueError("QuantileBuckets must be fitted before use")
        v = _bucket_value(value, "QuantileBuckets")
        if v is None:
            return MISSING
        for cut, label in zip(self.cutpoints, self.labels, strict=False):
            if v < cut:
                return label
        return self.labels[-1]


@dataclass(frozen=True)
class BucketSpec:
    """Bucket the feature ``feature`` with ``strategy``. A missing value gets the bucket ``"MISSING"``."""

    feature: str
    strategy: BucketStrategy


@dataclass(frozen=True)
class BucketedLegPredictor:
    """Outcomes of the historical legs in the query's bucket.

    A query whose bucket has no history raises :class:`UnseenBucketError`; the
    predictor never falls back to a broader bucket.
    """

    specs: tuple[BucketSpec, ...]
    buckets: Mapping[tuple[str, ...], LegPrediction]

    @classmethod
    def fit(cls, features: pd.DataFrame, outcomes: pd.DataFrame, specs: Sequence[BucketSpec]) -> BucketedLegPredictor:
        """Fit on rows of ``features`` and ``outcomes`` with the same index."""
        if not specs:
            raise ValueError("specs must not be empty")
        features, outcomes = _align(features, outcomes)
        for spec in specs:
            if spec.feature not in features.columns:
                raise ValueError(f"feature {spec.feature!r} is not a column of features")
        fitted = tuple(BucketSpec(s.feature, s.strategy.fit(features[s.feature].astype(float).tolist())) for s in specs)
        keys = [cls._key(fitted, row) for row in features.to_dict("records")]
        groups: dict[tuple[str, ...], list[int]] = {}
        for position, key in enumerate(keys):
            groups.setdefault(key, []).append(position)
        buckets = {
            key: summarize_outcomes(outcomes.iloc[positions], method="bucketed") for key, positions in groups.items()
        }
        return cls(fitted, buckets)

    @staticmethod
    def _key(specs: tuple[BucketSpec, ...], row: Mapping[str, float]) -> tuple[str, ...]:
        return tuple(spec.strategy.bucket(row[spec.feature]) for spec in specs)

    def bucket_of(self, features: Mapping[str, float] | pd.Series) -> tuple[str, ...]:
        """The bucket a feature row falls into."""
        return self._key(self.specs, features)

    def predict(self, features: Mapping[str, float] | pd.Series) -> LegPrediction:
        key = self.bucket_of(features)
        if key not in self.buckets:
            names = [spec.feature for spec in self.specs]
            raise UnseenBucketError(f"no historical leg falls into bucket {key} of {names}")
        return self.buckets[key]

    def table(self) -> pd.DataFrame:
        """One row per bucket: the bucket labels and the summary."""
        rows = []
        for key, prediction in sorted(self.buckets.items()):
            row = {spec.feature: label for spec, label in zip(self.specs, key, strict=True)}
            row.update(prediction.as_dict())
            rows.append(row)
        return pd.DataFrame(rows)


# --- nearest neighbours -------------------------------------------------------------------------


def _align(features: pd.DataFrame, outcomes: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not features.index.equals(outcomes.index):
        raise ValueError("features and outcomes must have the same index")
    if len(features) == 0:
        raise ValueError("no training rows")
    return features, _clean_outcomes(outcomes)


@dataclass(frozen=True)
class KNNLegPredictor:
    """Outcomes of the ``k`` historical legs nearest to the query (see the module documentation)."""

    columns: tuple[str, ...]
    means: tuple[float, ...]
    stds: tuple[float, ...]
    k: int
    min_overlap_count: int
    weighting: str
    epsilon: float
    reference: np.ndarray = field(repr=False)
    index: pd.Index = field(repr=False)
    outcomes: pd.DataFrame = field(repr=False)

    @classmethod
    def fit(
        cls,
        features: pd.DataFrame,
        outcomes: pd.DataFrame,
        columns: Sequence[str],
        *,
        k: int = 25,
        min_overlap_fraction: float = 0.5,
        weighting: str = "uniform",
        epsilon: float = 1e-6,
    ) -> KNNLegPredictor:
        """Fit on rows of ``features`` and ``outcomes`` with the same index, using ``columns`` as distance features."""
        features, outcomes = _align(features, outcomes)
        names = tuple(columns)
        if not names or len(set(names)) != len(names):
            raise ValueError("columns must be non-empty and unique")
        missing = sorted(set(names) - set(features.columns))
        if missing:
            raise ValueError(f"columns not in features: {missing}")
        if isinstance(k, bool) or int(k) != k or k <= 0:
            raise ValueError("k must be a positive integer")
        if not 0.0 < min_overlap_fraction <= 1.0:
            raise ValueError("min_overlap_fraction must be in (0, 1]")
        if weighting not in ("uniform", "inverse_distance"):
            raise ValueError("weighting must be 'uniform' or 'inverse_distance'")
        if not math.isfinite(epsilon) or epsilon <= 0.0:
            raise ValueError("epsilon must be finite and > 0")
        reference = features[list(names)].astype("float64").to_numpy(na_value=np.nan)
        if np.isinf(reference).any():
            raise ValueError("features must not contain infinite values (NaN marks a missing value)")
        means, stds = [], []
        for j, name in enumerate(names):
            finite = reference[:, j][~np.isnan(reference[:, j])]
            if finite.size == 0:
                raise ValueError(f"feature {name!r} has no finite value")
            means.append(float(np.mean(finite)))
            stds.append(float(np.std(finite, ddof=0)))
        return cls(
            columns=names,
            means=tuple(means),
            stds=tuple(stds),
            k=int(k),
            min_overlap_count=max(1, math.ceil(min_overlap_fraction * len(names))),
            weighting=weighting,
            epsilon=float(epsilon),
            reference=reference,
            index=features.index,
            outcomes=outcomes,
        )

    def _standardize(self, value: float, j: int) -> float:
        return 0.0 if self.stds[j] == 0.0 else (value - self.means[j]) / self.stds[j]

    def distances(self, features: Mapping[str, float] | pd.Series) -> np.ndarray:
        """Distance from the query to every historical leg; NaN where too few features overlap."""
        query = [float(features[name]) for name in self.columns]
        if any(math.isinf(v) for v in query):
            raise ValueError("query features must not be infinite")
        out = np.full(len(self.reference), np.nan)
        for i, row in enumerate(self.reference):
            squared = []
            for j, (q, r) in enumerate(zip(query, row, strict=True)):
                if math.isnan(q) or math.isnan(r):
                    continue
                squared.append((self._standardize(q, j) - self._standardize(float(r), j)) ** 2)
            if len(squared) >= self.min_overlap_count:
                out[i] = math.sqrt(sum(squared) / len(squared))
        return out

    def predict(self, features: Mapping[str, float] | pd.Series) -> LegPrediction:
        distances = self.distances(features)
        eligible = np.flatnonzero(~np.isnan(distances))
        if eligible.size == 0:
            raise NoEligibleNeighborsError(
                f"no historical leg shares at least {self.min_overlap_count} finite distance features with the query"
            )
        order = sorted(eligible.tolist(), key=lambda i: (distances[i], i))[: min(self.k, eligible.size)]
        if self.weighting == "uniform":
            chosen, weights = order, None
            shown = [1.0 / len(order)] * len(order)
        else:
            zero = [i for i in order if distances[i] == 0.0]
            if zero:
                chosen = zero
                weights = [1.0 / len(zero)] * len(zero)
            else:
                chosen = order
                raw = [1.0 / (distances[i] + self.epsilon) for i in order]
                total = sum(raw)
                weights = [w / total for w in raw]
            shown = weights
        method = "knn" if self.weighting == "uniform" else "weighted_knn"
        prediction = summarize_outcomes(self.outcomes.iloc[chosen], weights, method=method)
        neighbors = pd.DataFrame(
            {
                "position": chosen,
                "index": self.index[chosen],
                "distance": distances[chosen],
                "weight": shown,
            }
        )
        return replace(prediction, neighbors=neighbors)
