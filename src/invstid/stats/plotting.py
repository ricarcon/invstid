"""Statistical figures with matplotlib (install the ``viz`` extra).

Each function returns the matplotlib Figure and draws on ``ax`` when one is
given, so figures can be combined.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from invstid.plotting import _LINE, _NEG, _POS, _REF, _require_matplotlib
from invstid.stats.bootstrap import BootstrapResult

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

__all__ = ["plot_bootstrap", "plot_conditional_outcomes", "plot_distribution"]


def _axes(ax: Axes | None, figsize: tuple[float, float]):
    plt = _require_matplotlib()
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    ax.grid(alpha=0.25, linewidth=0.5)
    ax.tick_params(labelsize=8)
    return fig, ax


def plot_distribution(
    values, *, bins: int = 60, title: str | None = None, ax: Axes | None = None, figsize=(7.0, 3.5)
) -> Figure:
    """Histogram (as a density) with the normal curve of the same mean and standard deviation.

    Dashed lines mark the mean ± 2 standard deviations. Heavier tails than the
    curve show where a normal model would understate extremes.
    """
    arr = np.asarray(pd.Series(values, dtype=float).dropna(), dtype=float)
    if arr.size < 2:
        raise ValueError("at least two values are required")
    fig, ax = _axes(ax, figsize)
    ax.hist(arr, bins=bins, density=True, color=_LINE, alpha=0.55, edgecolor="white", linewidth=0.3)
    mean, std = arr.mean(), arr.std(ddof=1)
    if std > 0:
        x = np.linspace(arr.min(), arr.max(), 400)
        ax.plot(x, np.exp(-0.5 * ((x - mean) / std) ** 2) / (std * math.sqrt(2 * math.pi)), color="#333333", lw=1.1)
        for k in (-2, 2):
            ax.axvline(mean + k * std, color=_REF, lw=0.9, ls="--")
    ax.set_ylabel("density", fontsize=9)
    ax.set_title(title or f"Distribution (n = {arr.size:,})", fontsize=10, loc="left")
    return fig


def plot_conditional_outcomes(
    table: pd.DataFrame,
    *,
    intervals: pd.DataFrame | None = None,
    ylabel: str = "mean outcome",
    title: str | None = None,
    ax: Axes | None = None,
    figsize=(7.0, 3.5),
) -> Figure:
    """Bar chart of the mean outcome per bucket from :func:`conditional_outcomes`.

    Error bars come from ``intervals`` (a frame with ``lower`` and ``upper``
    per bucket, such as an :class:`IndicatorProfile`'s bootstrap intervals);
    without it, ± 1.96 standard errors, which assume independent observations
    and are usually too narrow for overlapping forward returns. Bucket counts
    are printed under the bars.
    """
    if "mean" not in table or "count" not in table:
        raise ValueError("table must come from conditional_outcomes")
    fig, ax = _axes(ax, figsize)
    labels = [str(b) for b in table.index]
    means = table["mean"].to_numpy(dtype=float)
    x = np.arange(len(labels))
    colors = [_POS if m > 0 else _NEG for m in np.nan_to_num(means)]
    if intervals is not None and {"lower", "upper"} <= set(intervals.columns):
        lo = intervals.reindex(table.index)["lower"].to_numpy(dtype=float)
        hi = intervals.reindex(table.index)["upper"].to_numpy(dtype=float)
        note = "bootstrap interval"
    else:
        sem = table["sem"].to_numpy(dtype=float)
        lo, hi = means - 1.96 * sem, means + 1.96 * sem
        note = "± 1.96 SE (assumes independence)"
    yerr = np.vstack([means - lo, hi - means])
    ax.bar(x, means, color=colors, alpha=0.8, width=0.7)
    ax.errorbar(x, means, yerr=np.where(np.isfinite(yerr), yerr, 0), fmt="none", ecolor="#333333", lw=1, capsize=3)
    ax.axhline(0, color=_REF, lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{lab}\nn={c:,}" for lab, c in zip(labels, table["count"], strict=True)], fontsize=7)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.set_title(title or f"Outcome by bucket ({note})", fontsize=10, loc="left")
    return fig


def plot_bootstrap(
    result: BootstrapResult, *, title: str | None = None, ax: Axes | None = None, figsize=(7.0, 3.2)
) -> Figure:
    """Histogram of the resampled statistic with the estimate and the interval."""
    fig, ax = _axes(ax, figsize)
    dist = result.distribution[np.isfinite(result.distribution)]
    ax.hist(dist, bins=50, color=_LINE, alpha=0.55, edgecolor="white", linewidth=0.3)
    ax.axvline(result.estimate, color="#333333", lw=1.2, label="estimate")
    ax.axvline(result.lower, color=_NEG, lw=1, ls="--", label=f"{result.confidence:.0%} interval")
    ax.axvline(result.upper, color=_NEG, lw=1, ls="--")
    ax.legend(fontsize=8, frameon=False)
    ax.set_title(
        title or f"{result.method} bootstrap, block length {result.block_length}, {result.n_resamples:,} resamples",
        fontsize=10,
        loc="left",
    )
    return fig
