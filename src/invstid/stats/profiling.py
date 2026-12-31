"""Indicator profiling: describe what an indicator measures, on its own terms.

:func:`profile_indicator` collects the descriptive questions worth asking of
any indicator before using it for anything:

- **Distribution.** Is it centred, symmetric, heavy-tailed? How often is it
  beyond ±2?
- **Persistence.** How autocorrelated is it, and how long do excursions
  beyond a threshold last?
- **Tail dynamics.** Once beyond a threshold, does it tend to go deeper or
  revert on the next bar?
- **Forward outcomes.** How do forward returns and excursions differ across
  its buckets, and how uncertain are those differences once serial
  dependence is accounted for?

The profile is descriptive. A bucket with a different mean forward return
on one dataset is a hypothesis, not an edge: test it out of sample.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from invstid.stats.bootstrap import BootstrapResult, bootstrap_ci
from invstid.stats.conditional import conditional_outcomes, excursions, threshold_transitions
from invstid.stats.distribution import describe_distribution
from invstid.stats.forward import add_forward_outcomes

__all__ = ["IndicatorProfile", "profile_indicator"]

DEFAULT_BINS = (-np.inf, -2.0, -1.0, 0.0, 1.0, 2.0, np.inf)


@dataclass
class IndicatorProfile:
    """Result of :func:`profile_indicator`. All tables are DataFrames."""

    column: str
    distribution: dict
    autocorrelation: pd.Series
    transitions: pd.DataFrame
    excursions: pd.DataFrame
    forward: dict[int, pd.DataFrame]
    intervals: dict[int, pd.DataFrame] = field(default_factory=dict)

    def summary(self) -> str:
        """A short plain-text report."""
        d = self.distribution
        lines = [f"Profile of {self.column}"]
        if d["std"] is None or d["skewness"] is None:
            lines.append(f"  observations {d['count']}, too few or constant for shape statistics")
        else:
            lines += [
                f"  observations {d['count']:,}; mean {d['mean']:.3f}, std {d['std']:.3f}, "
                f"skewness {d['skewness']:.2f}, excess kurtosis {d['excess_kurtosis']:.2f}",
                f"  within 1/2/3 sd: {d['within_1sd']:.3f} / {d['within_2sd']:.3f} / {d['within_3sd']:.3f}",
            ]
        lags = ", ".join(f"lag {k}: {v:.2f}" for k, v in self.autocorrelation.items())
        lines.append(f"  autocorrelation: {lags}")
        if not self.excursions.empty:
            for (side, thr), row in self.excursions.iterrows():
                lines.append(
                    f"  excursions {side} {thr:g}: {int(row['count'])}, median length {row['median_length']:.0f} bars"
                )
        for h, table in self.forward.items():
            lines.append(f"  forward {h}-bar return by bucket (count, mean):")
            for bucket, row in table.iterrows():
                mean = "n/a" if pd.isna(row["mean"]) else f"{row['mean']:+.5f}"
                lines.append(f"    {bucket!s:>14}  {int(row['count']):>7,}  {mean}")
        return "\n".join(lines)


def _excursion_table(values: pd.Series, thresholds: Sequence[float]) -> pd.DataFrame:
    rows = []
    for thr in thresholds:
        for side, level in (("below", -abs(thr)), ("above", abs(thr))):
            exc = excursions(values, level, side)
            complete = exc[~exc["open_at_end"]]
            depth = complete["min_value"] if side == "below" else complete["max_value"]
            rows.append(
                {
                    "side": side,
                    "threshold": level,
                    "count": len(complete),
                    "mean_length": float(complete["length"].mean()) if len(complete) else np.nan,
                    "median_length": float(complete["length"].median()) if len(complete) else np.nan,
                    "p90_length": float(complete["length"].quantile(0.9)) if len(complete) else np.nan,
                    "median_depth": float(depth.median()) if len(complete) else np.nan,
                }
            )
    return pd.DataFrame(rows).set_index(["side", "threshold"])


def profile_indicator(
    df: pd.DataFrame,
    column: str,
    *,
    horizons: Sequence[int] = (1, 5, 20),
    bins: Sequence[float] = DEFAULT_BINS,
    thresholds: Sequence[float] = (1.0, 2.0),
    lags: Sequence[int] = (1, 5, 20),
    bootstrap: bool = False,
    n_resamples: int = 1000,
    seed=None,
) -> IndicatorProfile:
    """Profile ``df[column]`` against the forward outcomes of the same bars.

    Parameters
    ----------
    df:
        Bars with ``timestamp_utc``, ``high``, ``low``, ``close`` and the
        indicator column (for example the output of :func:`invstid.add_indicators`).
    column:
        The indicator column to profile.
    horizons:
        Forward horizons in bars.
    bins:
        Bucket edges for the conditional tables (left-closed).
    thresholds:
        Symmetric thresholds for transition and excursion statistics.
    lags:
        Autocorrelation lags.
    bootstrap:
        Also compute stationary-bootstrap 95% intervals for the mean forward
        return in each bucket (``intervals``). The block length is at least the
        horizon, because overlapping forward windows are dependent.
    """
    if column not in df.columns:
        raise ValueError(f"column {column!r} not found")
    frame = add_forward_outcomes(df, horizons)
    values = pd.to_numeric(frame[column], errors="coerce").astype(float)
    present = values.dropna()
    if present.empty:
        raise ValueError(f"column {column!r} has no values")
    distribution = describe_distribution(present.to_numpy())
    autocorrelation = pd.Series({int(k): float(values.autocorr(int(k))) for k in lags}, name="autocorrelation")
    symmetric = sorted({float(abs(t)) for t in thresholds})
    transitions = threshold_transitions(values, lower=[-t for t in symmetric], upper=symmetric)
    excursion_table = _excursion_table(values, symmetric)
    forward, intervals = {}, {}
    rng = np.random.default_rng(seed)
    for h in horizons:
        outcome = frame[f"forward_return_{h}"]
        forward[int(h)] = conditional_outcomes(values.rename(column), outcome, bins=bins)
        if bootstrap:
            key = pd.cut(values, bins=list(bins), right=False)
            rows = {}
            for bucket in key.cat.categories:
                sample = outcome[(key == bucket) & outcome.notna()].to_numpy()
                if sample.size >= 10:
                    res: BootstrapResult = bootstrap_ci(
                        sample,
                        block_length=max(int(h), int(np.ceil(sample.size ** (1 / 3)))),
                        n_resamples=n_resamples,
                        seed=rng,
                    )
                    rows[bucket] = res.as_dict()
            intervals[int(h)] = pd.DataFrame.from_dict(rows, orient="index")
    return IndicatorProfile(
        column=column,
        distribution=distribution,
        autocorrelation=autocorrelation,
        transitions=transitions,
        excursions=excursion_table,
        forward=forward,
        intervals=intervals,
    )
