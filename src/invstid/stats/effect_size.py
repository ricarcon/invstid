"""Effect sizes: how large a difference is, not just whether it is detectable.

With enough observations almost any difference is statistically
significant. Effect sizes put a difference on a scale that does not grow
with the sample, so a tiny but well-estimated effect can be recognized as
tiny.

- :func:`cohens_d`: difference in means in pooled standard deviations, or a
  one-sample mean relative to a reference value.
- :func:`hedges_g`: Cohen's d with the exact small-sample bias correction.
- :func:`cliffs_delta`: ordinal dominance, ``P(A > B) - P(A < B)``; robust
  to outliers and to the scale of the data.
- :func:`probability_of_superiority`: ``P(A > B) + P(A = B) / 2`` (the
  common-language effect size, equal to the AUC).

Conventional labels (``small`` about 0.2, ``medium`` 0.5, ``large`` 0.8 for
d; 0.147, 0.33 and 0.474 for Cliff's delta) come from behavioural science
and are not meaningful thresholds for market data. They are not provided.
Pair an effect size with a bootstrap interval
(:func:`invstid.stats.bootstrap_ci`).
"""

from __future__ import annotations

import math

import numpy as np

__all__ = ["cliffs_delta", "cohens_d", "hedges_g", "probability_of_superiority"]


def _sample(values, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=float).ravel()
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    return arr


def _pooled(a: np.ndarray, b: np.ndarray) -> tuple[float, int]:
    df = a.size + b.size - 2
    if df < 1:
        raise ValueError("at least three observations in total are required")
    var = (
        (a.size - 1) * (a.var(ddof=1) if a.size > 1 else 0.0) + (b.size - 1) * (b.var(ddof=1) if b.size > 1 else 0.0)
    ) / df
    return math.sqrt(var), df


def cohens_d(a, b=None, *, reference: float = 0.0) -> float:
    """Standardized mean difference.

    Two samples: ``(mean(a) - mean(b)) / s_pooled`` with
    ``s_pooled**2 = ((n_a - 1) s_a**2 + (n_b - 1) s_b**2) / (n_a + n_b - 2)``.

    One sample (``b`` omitted): ``(mean(a) - reference) / s_a``. For trade
    outcomes in R this is the mean R per unit of dispersion, a per-trade
    analogue of a Sharpe ratio.

    Returns NaN when the standard deviation is zero.
    """
    xa = _sample(a, "a")
    if b is None:
        if xa.size < 2:
            raise ValueError("at least two observations are required")
        sd = float(xa.std(ddof=1))
        return float((xa.mean() - reference) / sd) if sd > 0 else math.nan
    xb = _sample(b, "b")
    sd, _ = _pooled(xa, xb)
    return float((xa.mean() - xb.mean()) / sd) if sd > 0 else math.nan


def _correction(df: int) -> float:
    """Exact small-sample correction J(df) = Γ(df/2) / (sqrt(df/2) Γ((df-1)/2))."""
    if df < 2:
        return math.nan
    return math.exp(math.lgamma(df / 2.0) - math.lgamma((df - 1) / 2.0)) / math.sqrt(df / 2.0)


def hedges_g(a, b=None, *, reference: float = 0.0) -> float:
    """Cohen's d multiplied by the exact bias correction ``J(df)``.

    ``df = n_a + n_b - 2`` for two samples and ``n - 1`` for one. ``J`` is
    close to ``1 - 3 / (4 df - 1)`` and approaches 1 as ``df`` grows.
    """
    d = cohens_d(a, b, reference=reference)
    xa = _sample(a, "a")
    df = xa.size - 1 if b is None else xa.size + _sample(b, "b").size - 2
    return float(d * _correction(df))


def _dominance(a, b) -> tuple[float, float]:
    xa, xb = _sample(a, "a"), _sample(b, "b")
    sb = np.sort(xb)
    less = np.searchsorted(sb, xa, side="left")  # b strictly below each a
    less_equal = np.searchsorted(sb, xa, side="right")
    greater = xb.size - less_equal
    total = float(xa.size) * float(xb.size)
    return float(less.sum()) / total, float(greater.sum()) / total


def cliffs_delta(a, b) -> float:
    """``P(A > B) - P(A < B)`` over all pairs, in ``[-1, 1]``.

    Computed by sorting, in O((n_a + n_b) log n_b) time.
    """
    p_gt, p_lt = _dominance(a, b)
    return p_gt - p_lt


def probability_of_superiority(a, b) -> float:
    """``P(A > B) + P(A = B) / 2`` over all pairs, in ``[0, 1]``.

    Equal to ``(cliffs_delta + 1) / 2`` and to the area under the ROC curve
    for separating the two samples.
    """
    p_gt, p_lt = _dominance(a, b)
    return p_gt + (1.0 - p_gt - p_lt) / 2.0
