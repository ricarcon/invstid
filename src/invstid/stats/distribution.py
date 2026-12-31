"""Quantiles and distribution diagnostics.

Quantile convention
-------------------
Unweighted quantiles use NumPy's default ``linear`` method (Hyndman and Fan
definition 7, the same as R's default and Excel's ``PERCENTILE.INC``): the
quantile at ``q`` sits at position ``(n - 1) * q`` in the sorted sample,
interpolating linearly between neighbouring order statistics.

Weighted quantiles extend that rule rather than introducing a second one.
With values sorted ascending and weights normalized to sum to one, the
``i``-th point is placed at

    p_i = (n * C_i - 1) / (n - 1),    C_i = w_0 + ... + w_i

and the quantile is linearly interpolated between the two positions that
bracket ``q`` (clamped to the minimum and maximum outside them). Under equal
weights ``C_i = (i + 1) / n``, so ``p_i = i / (n - 1)``: exactly NumPy's
unweighted placement. Equal weights therefore reproduce
:func:`numpy.quantile` for every sample, and any difference between a
weighted and an unweighted result comes from the weights alone.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

__all__ = ["describe_distribution", "quantiles", "weighted_quantile", "weighted_quantiles"]


def _finite_array(values, name: str = "values") -> np.ndarray:
    arr = np.asarray(values, dtype=float).ravel()
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    return arr


def _check_q(q: float) -> float:
    q = float(q)
    if not 0.0 <= q <= 1.0:
        raise ValueError("q must be between 0 and 1")
    return q


def quantiles(values, qs: Sequence[float] = (0.25, 0.5, 0.75)) -> dict[float, float]:
    """Linear (definition 7) quantiles of finite ``values``, keyed by ``q``."""
    arr = _finite_array(values)
    return {float(q): float(np.quantile(arr, _check_q(q))) for q in qs}


def _normalized_weights(weights, n: int) -> np.ndarray:
    w = np.asarray(weights, dtype=float).ravel()
    if w.size != n:
        raise ValueError(f"values and weights must have equal length, got {n} and {w.size}")
    if not np.all(np.isfinite(w)) or np.any(w <= 0):
        raise ValueError("weights must be finite and strictly positive")
    return w / w.sum()


def _weighted_quantile_sorted(pairs: list[tuple[float, float]], q: float) -> float:
    n = len(pairs)
    if n == 1:
        return float(pairs[0][0])
    cumulative = 0.0
    positions = []
    for _, weight in pairs:
        cumulative += weight
        positions.append((n * cumulative - 1.0) / (n - 1))
    if q <= positions[0]:
        return float(pairs[0][0])
    if q >= positions[-1]:
        return float(pairs[-1][0])
    for i in range(n - 1):
        if positions[i] <= q <= positions[i + 1]:
            fraction = (q - positions[i]) / (positions[i + 1] - positions[i])
            return float(pairs[i][0] + fraction * (pairs[i + 1][0] - pairs[i][0]))
    return float(pairs[-1][0])  # unreachable: positions are sorted and end at 1


def weighted_quantile(values, weights, q: float) -> float:
    """Weighted quantile that reduces exactly to :func:`numpy.quantile` under equal weights.

    ``weights`` must be finite and strictly positive; they are normalized to
    sum to one. See the module documentation for the convention.
    """
    return weighted_quantiles(values, weights, (q,))[float(q)]


def weighted_quantiles(values, weights, qs: Sequence[float] = (0.25, 0.5, 0.75)) -> dict[float, float]:
    """Several weighted quantiles at once, keyed by ``q``."""
    arr = _finite_array(values)
    w = _normalized_weights(weights, arr.size)
    pairs = sorted(zip(arr.tolist(), w.tolist(), strict=True), key=lambda pair: pair[0])
    return {float(q): _weighted_quantile_sorted(pairs, _check_q(q)) for q in qs}


def describe_distribution(values) -> dict:
    """Shape diagnostics for a one-dimensional sample.

    Returns ``count``, ``mean``, ``std`` (sample, ddof = 1), ``min``,
    ``max``, the quartiles ``p25``/``p50``/``p75``, ``skewness``,
    ``excess_kurtosis``, the fractions of observations within 1, 2 and 3
    standard deviations of the mean (``within_1sd``, ``within_2sd``,
    ``within_3sd``; about 0.683, 0.954 and 0.997 for a normal sample), and
    the most extreme standardized values ``min_z``, ``max_z``, ``max_abs_z``.

    Skewness and excess kurtosis are moment ratios that use central moments
    with divisor *n* and the sample standard deviation (ddof = 1):
    ``m3 / s**3`` and ``m4 / s**4 - 3``. This is the convention of the
    original research code. It is slightly biased toward zero in small
    samples; it is not the adjusted Fisher-Pearson estimator.

    Shape statistics are ``None`` when fewer than two values are given or
    the values are all identical.
    """
    arr = _finite_array(values)
    n = int(arr.size)
    out: dict = {
        "count": n,
        "mean": float(arr.mean()),
        "std": None,
        "min": float(arr.min()),
        "max": float(arr.max()),
        "p25": float(np.quantile(arr, 0.25)),
        "p50": float(np.quantile(arr, 0.5)),
        "p75": float(np.quantile(arr, 0.75)),
        "skewness": None,
        "excess_kurtosis": None,
        "within_1sd": None,
        "within_2sd": None,
        "within_3sd": None,
        "min_z": None,
        "max_z": None,
        "max_abs_z": None,
    }
    if n < 2:
        return out
    mean = arr.mean()
    std = arr.std(ddof=1)
    out["std"] = float(std)
    if std == 0 or not math.isfinite(std):
        return out
    z = (arr - mean) / std
    m3 = np.mean((arr - mean) ** 3)
    m4 = np.mean((arr - mean) ** 4)
    out.update(
        skewness=float(m3 / std**3),
        excess_kurtosis=float(m4 / std**4 - 3.0),
        within_1sd=float(np.mean(np.abs(z) <= 1.0)),
        within_2sd=float(np.mean(np.abs(z) <= 2.0)),
        within_3sd=float(np.mean(np.abs(z) <= 3.0)),
        min_z=float(z.min()),
        max_z=float(z.max()),
        max_abs_z=float(np.abs(z).max()),
    )
    return out
