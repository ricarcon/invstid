"""Bootstrap confidence intervals for dependent data.

Market observations are rarely independent: returns cluster in volatility,
indicator values are autocorrelated, and overlapping forward windows share
bars. The ordinary (iid) bootstrap then understates uncertainty. Block
bootstraps resample contiguous blocks, keeping the dependence within each
block.

Methods
-------
``"iid"``
    Resample single observations with replacement (Efron). Only for data
    that is plausibly independent.
``"moving"``
    Moving-block bootstrap (Künsch, 1989): blocks of fixed length ``b``
    start at uniformly chosen positions ``0 .. n - b``; blocks are
    concatenated and truncated to ``n``.
``"circular"``
    As ``"moving"``, but the series is wrapped into a circle, so every
    observation is equally likely to be drawn (Politis and Romano, 1992).
``"stationary"``
    Stationary bootstrap (Politis and Romano, 1994): blocks start at uniform
    positions on the circle and have geometric lengths with mean ``b``,
    which makes the resampled series stationary. This is the default.

Intervals are percentile intervals of the resampled statistic. The default
block length is ``ceil(n ** (1/3))``, a common rule of thumb for the order
of the optimal length. It is not optimal for any particular series: check
that conclusions hold for a range of block lengths
(:func:`block_length_sensitivity`).

All functions take a ``seed`` (or a :class:`numpy.random.Generator`) and are
exactly reproducible.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

__all__ = [
    "BootstrapResult",
    "block_length_sensitivity",
    "bootstrap_ci",
    "bootstrap_difference",
    "bootstrap_indices",
    "default_block_length",
]

METHODS = ("iid", "moving", "circular", "stationary")


@dataclass(frozen=True)
class BootstrapResult:
    """A bootstrap estimate with a percentile confidence interval.

    ``estimate`` is the statistic on the original data; ``lower`` and
    ``upper`` bound the central ``confidence`` share of the resampled
    statistics; ``standard_error`` is their standard deviation (ddof = 1).
    ``distribution`` holds the resampled statistics.
    """

    estimate: float
    lower: float
    upper: float
    confidence: float
    standard_error: float
    method: str
    block_length: int
    n_resamples: int
    n_observations: int
    distribution: np.ndarray = field(repr=False, compare=False)

    def as_dict(self) -> dict:
        """The scalar fields, without the resampled distribution."""
        return {
            "estimate": self.estimate,
            "lower": self.lower,
            "upper": self.upper,
            "confidence": self.confidence,
            "standard_error": self.standard_error,
            "method": self.method,
            "block_length": self.block_length,
            "n_resamples": self.n_resamples,
            "n_observations": self.n_observations,
        }

    def excludes(self, value: float = 0.0) -> bool:
        """Whether ``value`` lies outside the interval."""
        return value < self.lower or value > self.upper


def default_block_length(n: int) -> int:
    """Rule-of-thumb block length ``ceil(n ** (1/3))`` (at least 1)."""
    if n < 1:
        raise ValueError("n must be positive")
    return max(1, math.ceil(n ** (1.0 / 3.0)))


def _rng(seed) -> np.random.Generator:
    return seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)


def bootstrap_indices(n: int, method: str = "stationary", block_length: int | None = None, seed=None) -> np.ndarray:
    """One bootstrap resample of positions ``0 .. n - 1`` (length ``n``)."""
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("n must be a positive integer")
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    rng = _rng(seed)
    b = default_block_length(n) if block_length is None else block_length
    if isinstance(b, bool) or not isinstance(b, (int, np.integer)) or b < 1:
        raise ValueError("block_length must be a positive integer")
    b = int(min(b, n))
    if method == "iid" or (b == 1 and method != "stationary"):
        return rng.integers(0, n, size=n)
    if method == "moving":
        starts = rng.integers(0, n - b + 1, size=math.ceil(n / b))
        return (starts[:, None] + np.arange(b)[None, :]).ravel()[:n]
    if method == "circular":
        starts = rng.integers(0, n, size=math.ceil(n / b))
        return ((starts[:, None] + np.arange(b)[None, :]) % n).ravel()[:n]
    # stationary: each position starts a new block with probability 1/b
    idx = np.empty(n, dtype=np.int64)
    idx[0] = rng.integers(0, n)
    new_block = rng.random(n) < 1.0 / b
    fresh = rng.integers(0, n, size=n)
    for i in range(1, n):
        idx[i] = fresh[i] if new_block[i] else (idx[i - 1] + 1) % n
    return idx


def _as_data(data) -> np.ndarray | pd.DataFrame:
    if isinstance(data, pd.DataFrame):
        if len(data) == 0:
            raise ValueError("data must not be empty")
        return data.reset_index(drop=True)
    arr = np.asarray(data, dtype=float)
    if arr.ndim == 0 or arr.shape[0] == 0:
        raise ValueError("data must not be empty")
    if np.isnan(arr).any():
        raise ValueError("data contains missing values; drop or fill them first")
    return arr


def _take(data, idx):
    return data.iloc[idx].reset_index(drop=True) if isinstance(data, pd.DataFrame) else data[idx]


def _check_common(confidence: float, n_resamples: int) -> None:
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    if isinstance(n_resamples, bool) or not isinstance(n_resamples, (int, np.integer)) or n_resamples < 2:
        raise ValueError("n_resamples must be an integer of at least 2")


def _result(estimate, stats, confidence, method, b, n_resamples, n) -> BootstrapResult:
    stats = np.asarray(stats, dtype=float)
    finite = stats[np.isfinite(stats)]
    if finite.size < 2:
        raise ValueError("the statistic was undefined on almost every resample")
    alpha = (1.0 - confidence) / 2.0
    lower, upper = np.quantile(finite, [alpha, 1.0 - alpha])
    return BootstrapResult(
        estimate=float(estimate),
        lower=float(lower),
        upper=float(upper),
        confidence=float(confidence),
        standard_error=float(finite.std(ddof=1)),
        method=method,
        block_length=int(b),
        n_resamples=int(n_resamples),
        n_observations=int(n),
        distribution=stats,
    )


def bootstrap_ci(
    data,
    statistic: Callable = np.mean,
    *,
    method: str = "stationary",
    block_length: int | None = None,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed=None,
) -> BootstrapResult:
    """Percentile bootstrap interval for ``statistic(data)``.

    ``data`` is a one-dimensional array-like in time order, a 2-D array whose
    rows are observations, or a DataFrame (rows are resampled together and
    ``statistic`` receives a DataFrame). ``statistic`` must return a number.
    Resamples on which it is undefined (NaN) are left out of the interval.
    """
    _check_common(confidence, n_resamples)
    values = _as_data(data)
    n = len(values)
    b = default_block_length(n) if block_length is None else block_length
    rng = _rng(seed)
    estimate = statistic(values)
    stats = np.array(
        [statistic(_take(values, bootstrap_indices(n, method, b, rng))) for _ in range(n_resamples)], dtype=float
    )
    return _result(estimate, stats, confidence, method, min(int(b), n), n_resamples, n)


def bootstrap_difference(
    a,
    b,
    statistic: Callable = np.mean,
    *,
    method: str = "stationary",
    block_length: int | None = None,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed=None,
) -> BootstrapResult:
    """Interval for ``statistic(a) - statistic(b)`` from two independent samples.

    Each sample is resampled separately with the chosen method. The block
    length, when not given, follows the rule of thumb for the larger sample.
    The samples are assumed independent of each other; for paired data,
    bootstrap the paired differences with :func:`bootstrap_ci` instead.
    """
    _check_common(confidence, n_resamples)
    xa, xb = _as_data(a), _as_data(b)
    na, nb = len(xa), len(xb)
    blen = default_block_length(max(na, nb)) if block_length is None else block_length
    rng = _rng(seed)
    estimate = statistic(xa) - statistic(xb)
    stats = np.array(
        [
            statistic(_take(xa, bootstrap_indices(na, method, blen, rng)))
            - statistic(_take(xb, bootstrap_indices(nb, method, blen, rng)))
            for _ in range(n_resamples)
        ],
        dtype=float,
    )
    return _result(estimate, stats, confidence, method, int(blen), n_resamples, na + nb)


def block_length_sensitivity(
    data,
    statistic: Callable = np.mean,
    block_lengths: Sequence[int] | None = None,
    *,
    method: str = "stationary",
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed=None,
) -> pd.DataFrame:
    """Bootstrap intervals for a range of block lengths, one row each.

    By default uses 1, the rule-of-thumb length, and two and four times it.
    Intervals that widen markedly with the block length indicate dependence
    the shorter blocks miss.
    """
    n = len(_as_data(data))
    if block_lengths is None:
        b0 = default_block_length(n)
        block_lengths = sorted({1, b0, 2 * b0, 4 * b0})
    rng = _rng(seed)
    rows = []
    for b in block_lengths:
        res = bootstrap_ci(
            data,
            statistic,
            method=method,
            block_length=b,
            n_resamples=n_resamples,
            confidence=confidence,
            seed=rng,
        )
        rows.append(res.as_dict())
    return pd.DataFrame(rows).set_index("block_length")
