"""Summaries of a neighbourhood: label probabilities, confidence and outcomes.

Given the ``k`` nearest historical states with weights ``w_i`` (summing to
one) and labels ``y_i`` in {-1, 0, +1}:

    prob_up   = sum of w_i where y_i = +1
    prob_flat = sum of w_i where y_i =  0
    prob_down = sum of w_i where y_i = -1

    bias             = prob_up - prob_down
    margin           = |prob_up - prob_down|
    directional_mass = 1 - prob_flat
    decisiveness     = largest probability - second largest
    confidence       = 1 - H(p) / ln 3,  H(p) = -sum p_j ln p_j

Confidence is 1 when all the weight is on one label and 0 when the three
labels are equally likely. Probabilities are clipped to at least 1e-12 and
renormalized before the entropy is taken.

``predicted_label`` is 0 (flat) when the flat probability is at least as
large as both others, or when ``margin`` is below an optional
``margin_cutoff``; otherwise +1 if ``prob_up >= prob_down``, else -1.

For every outcome column the summary reports the unweighted mean, mean
absolute value, standard deviation (ddof = 0), and quantiles (linear
convention) over the neighbours, plus the weighted mean and weighted
quartiles (see :func:`invstid.stats.weighted_quantiles`). Unweighted
statistics treat the neighbourhood as a sample of analogues; weighted ones
let closer analogues count more.

These are descriptive summaries of historical analogues. They are not
calibrated forecasts until shown to be on held-out data (see
:mod:`invstid.statespace.evaluation`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from invstid.stats.distribution import weighted_quantiles

if TYPE_CHECKING:
    from invstid.statespace.space import StateSpaceConfig

__all__ = ["LABELS", "Neighborhood", "entropy_confidence", "predicted_label"]

LABELS = (-1, 0, 1)
QUANTILES = (0.10, 0.25, 0.50, 0.75, 0.90)


def entropy_confidence(prob_down: float, prob_flat: float, prob_up: float) -> float:
    """``1 - H(p) / ln 3`` for a three-way distribution (1 = decisive, 0 = uniform)."""
    p = np.clip(np.array([prob_down, prob_flat, prob_up], dtype=float), 1e-12, 1.0)
    p = p / p.sum()
    entropy = -np.sum(p * np.log(p))
    return float(1.0 - entropy / np.log(3.0))


def predicted_label(prob_down: float, prob_flat: float, prob_up: float, margin_cutoff: float = 0.0) -> int:
    """The most likely label, with flat preferred on ties and small margins."""
    if prob_flat >= prob_up and prob_flat >= prob_down:
        return 0
    if margin_cutoff > 0.0 and abs(prob_up - prob_down) < margin_cutoff:
        return 0
    return 1 if prob_up >= prob_down else -1


def _weights(distances: np.ndarray, config: StateSpaceConfig) -> np.ndarray:
    n = len(distances)
    if config.weighting == "uniform":
        return np.full(n, 1.0 / n)
    if config.exact_matches == "dominate":
        exact = distances == 0.0
        if exact.any():
            return np.where(exact, 1.0 / exact.sum(), 0.0)
    w = 1.0 / (distances + config.epsilon)
    s = np.sum(w)
    return w / s if s > 0 else np.full(n, 1.0 / n)


@dataclass
class Neighborhood:
    """The neighbours of one query and their summary.

    ``neighbors`` has one row per neighbour, nearest first: ``rank``,
    ``position`` and ``index`` in the fitted frame, ``distance``,
    ``similarity`` (``1 / (1 + distance)``), ``weight``, ``timestamp_utc``
    if available, the label and outcome columns if fitted, and the raw
    feature values. ``probabilities`` is ``None`` without a label column.
    """

    neighbors: pd.DataFrame
    probabilities: dict[int, float] | None
    metrics: dict[str, float]
    outcomes: dict[str, dict[str, float]] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.neighbors)

    def predicted_label(self, margin_cutoff: float = 0.0) -> int | None:
        if self.probabilities is None:
            return None
        p = self.probabilities
        return predicted_label(p[-1], p[0], p[1], margin_cutoff)


def summarize(table: pd.DataFrame, config: StateSpaceConfig, *, label: str | None, outcomes) -> Neighborhood:
    d = table["distance"].to_numpy(dtype=float)
    w = _weights(d, config)
    table["similarity"] = 1.0 / (1.0 + d)
    table["weight"] = w
    probabilities = None
    metrics: dict[str, float] = {
        "neighbors": len(table),
        "mean_distance": float(d.mean()),
        "max_distance": float(d.max()),
    }
    if label is not None:
        labels = table[label].to_numpy()
        probabilities = {lab: float(w[labels == lab].sum()) for lab in LABELS}
        down, flat, up = probabilities[-1], probabilities[0], probabilities[1]
        ordered = sorted(probabilities.values(), reverse=True)
        metrics.update(
            prob_down=down,
            prob_flat=flat,
            prob_up=up,
            bias=up - down,
            margin=abs(up - down),
            directional_mass=1.0 - flat,
            decisiveness=float(ordered[0] - ordered[1]),
            confidence=entropy_confidence(down, flat, up),
        )
    summaries: dict[str, dict[str, float]] = {}
    for name in outcomes:
        x = table[name].to_numpy(dtype=float)
        live = w > 0
        wq = weighted_quantiles(x[live], w[live], (0.25, 0.5, 0.75))
        s = {
            "mean": float(np.mean(x)),
            "abs_mean": float(np.mean(np.abs(x))),
            "std": float(np.std(x)),
            **{f"p{round(q * 100):02d}": float(np.quantile(x, q)) for q in QUANTILES},
            "weighted_mean": float(np.sum(w * x)),
            "weighted_p25": wq[0.25],
            "weighted_p50": wq[0.5],
            "weighted_p75": wq[0.75],
        }
        summaries[name] = s
    return Neighborhood(neighbors=table, probabilities=probabilities, metrics=metrics, outcomes=summaries)


def summary_row(hood: Neighborhood, margin_cutoff: float = 0.0) -> dict:
    """Flatten a neighbourhood into one row (used by ``query_frame``)."""
    row = dict(hood.metrics)
    if hood.probabilities is not None:
        row["predicted_label"] = hood.predicted_label(margin_cutoff)
    for name, s in hood.outcomes.items():
        row[f"{name}_mean"] = s["mean"]
        row[f"{name}_weighted_mean"] = s["weighted_mean"]
        row[f"{name}_p50"] = s["p50"]
    return row
