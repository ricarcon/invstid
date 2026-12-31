"""Conditional analysis: outcomes, transitions and excursions by state.

These functions describe how a series behaves conditional on its own state
(or on another variable's state). They are descriptive. Conditioning on many
buckets or thresholds and reporting the most striking one is a multiple
comparisons problem; pair the tables with :mod:`invstid.stats.bootstrap`
intervals and out-of-sample checks (:mod:`invstid.stats.experiment`).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

import numpy as np
import pandas as pd

__all__ = ["conditional_outcomes", "excursions", "run_hazard", "threshold_transitions"]


def _series(values, name: str) -> pd.Series:
    if isinstance(values, pd.Series):
        return values.astype(float)
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    return pd.Series(arr, name=name)


def conditional_outcomes(
    condition,
    outcome,
    bins: Sequence[float] | None = None,
    right: bool = False,
) -> pd.DataFrame:
    """Summarize ``outcome`` within buckets of ``condition``.

    Parameters
    ----------
    condition, outcome:
        Aligned one-dimensional values (Series are aligned on their index).
        Rows where either is missing are dropped.
    bins:
        Bucket edges for a continuous condition, passed to :func:`pandas.cut`
        (use ``-inf``/``inf`` to make open-ended buckets). Without bins each
        distinct condition value is its own bucket, as for run lengths or labels.
    right:
        Whether buckets include their right edge. Default: left-closed
        ``[a, b)``, so a value equal to an edge falls in the bucket above it.

    Returns
    -------
    DataFrame indexed by bucket with ``count``, ``mean``, ``std`` (ddof = 1;
    missing for a single observation), ``sem`` (standard error of the mean,
    assuming independent observations), ``p25``, ``p50``, ``p75`` (linear
    quantiles) and ``positive_fraction``. Empty buckets are kept with a count
    of zero.
    """
    cond, out = _series(condition, "condition"), _series(outcome, "outcome")
    if len(cond) != len(out):
        raise ValueError("condition and outcome must have the same length")
    if isinstance(condition, pd.Series) and isinstance(outcome, pd.Series):
        cond, out = cond.align(out, join="inner")
    else:
        out.index = cond.index
    mask = cond.notna() & out.notna()
    cond, out = cond[mask], out[mask]
    if bins is not None:
        key = pd.cut(cond, bins=list(bins), right=right)
        groups = key.cat.categories
    else:
        key = cond
        groups = np.sort(cond.unique())
    rows = []
    for g in groups:
        vals = out[key == g].to_numpy(dtype=float)
        n = vals.size
        row = {"count": n}
        if n:
            std = float(vals.std(ddof=1)) if n > 1 else np.nan
            p25, p50, p75 = np.percentile(vals, [25, 50, 75])
            row.update(
                mean=float(vals.mean()),
                std=std,
                sem=std / np.sqrt(n) if n > 1 else np.nan,
                p25=float(p25),
                p50=float(p50),
                p75=float(p75),
                positive_fraction=float(np.mean(vals > 0)),
            )
        rows.append(row)
    columns = ["count", "mean", "std", "sem", "p25", "p50", "p75", "positive_fraction"]
    index = pd.Index(groups, name=getattr(condition, "name", None) or "condition")
    return pd.DataFrame(rows, index=index, columns=columns).astype({"count": int})


def threshold_transitions(
    z,
    lower: Sequence[float] = (-1.0, -2.0, -3.0, -4.0),
    upper: Sequence[float] = (1.0, 2.0, 3.0, 4.0),
) -> pd.DataFrame:
    """One-step behaviour of a series once it is beyond a threshold.

    For each lower threshold ``thr`` (bars with ``z_t <= thr``) and each upper
    threshold (bars with ``z_t >= thr``), using consecutive pairs
    ``(z_t, z_{t+1})`` where both are present:

    - ``p_deeper``: probability the next value is further into the tail
      (lower for the lower side, higher for the upper side);
    - ``p_revert``: probability it moves back toward the centre;
    - ``p_equal``: probability it is unchanged;
    - ``avg_delta``: mean of ``z_{t+1} - z_t``.

    Thresholds with no qualifying bars are omitted. The result is indexed by
    ``(side, threshold)`` with sides ``"lower"`` and ``"upper"``.
    """
    vals = _series(z, "z").to_numpy(dtype=float)
    if vals.size < 2:
        return pd.DataFrame(columns=["count", "p_deeper", "p_revert", "p_equal", "avg_delta"]).rename_axis(
            ["side", "threshold"]
        )
    cur_all, nxt_all = vals[:-1], vals[1:]
    valid = ~np.isnan(cur_all) & ~np.isnan(nxt_all)
    cur_all, nxt_all = cur_all[valid], nxt_all[valid]
    rows = []
    for side, thresholds in (("lower", lower), ("upper", upper)):
        for thr in thresholds:
            mask = cur_all <= thr if side == "lower" else cur_all >= thr
            if not mask.any():
                continue
            cur, nxt = cur_all[mask], nxt_all[mask]
            deeper = nxt < cur if side == "lower" else nxt > cur
            revert = nxt > cur if side == "lower" else nxt < cur
            rows.append(
                {
                    "side": side,
                    "threshold": float(thr),
                    "count": int(mask.sum()),
                    "p_deeper": float(np.mean(deeper)),
                    "p_revert": float(np.mean(revert)),
                    "p_equal": float(np.mean(nxt == cur)),
                    "avg_delta": float(np.mean(nxt - cur)),
                }
            )
    frame = pd.DataFrame(rows, columns=["side", "threshold", "count", "p_deeper", "p_revert", "p_equal", "avg_delta"])
    return frame.set_index(["side", "threshold"]).sort_index()


def excursions(z, threshold: float, side: str = "below") -> pd.DataFrame:
    """Episodes during which a series stays beyond a threshold.

    ``side="below"``: an excursion starts when the series crosses from above
    ``threshold`` to at or below it, continues while it stays at or below, and
    ends on the first value above it. ``side="above"`` mirrors this. An
    excursion already in progress at the first value is not counted, because
    its start is not observed. One still open at the end of the series is
    kept and flagged with ``open_at_end``.

    Returns one row per excursion: ``start``, ``end`` (index labels of the
    first and last bar beyond the threshold), ``length`` (bars),
    ``start_value``, ``min_value``, ``max_value`` and ``open_at_end``. The
    depth of a ``below`` excursion is ``min_value``; of an ``above`` one,
    ``max_value``.
    """
    if side not in ("below", "above"):
        raise ValueError("side must be 'below' or 'above'")
    s = _series(z, "z")
    vals = s.to_numpy(dtype=float)
    idx = s.index.to_numpy()
    if side == "below":

        def beyond(v):
            return v <= threshold

        def outside(v):
            return v > threshold
    else:

        def beyond(v):
            return v >= threshold

        def outside(v):
            return v < threshold

    rows = []
    start = None
    for i in range(1, len(vals)):
        if start is None:
            if outside(vals[i - 1]) and beyond(vals[i]):
                start = i
        elif outside(vals[i]):
            seg = vals[start:i]
            rows.append((idx[start], idx[i - 1], i - start, vals[start], seg.min(), seg.max(), False))
            start = None
    if start is not None:
        seg = vals[start:]
        rows.append((idx[start], idx[-1], len(vals) - start, vals[start], seg.min(), seg.max(), True))
    columns = ["start", "end", "length", "start_value", "min_value", "max_value", "open_at_end"]
    return pd.DataFrame(rows, columns=columns)


def run_hazard(lengths) -> pd.DataFrame:
    """Discrete hazard of episode lengths (runs, excursions, holding times).

    For observed lengths ``L``:

        p(k) = P(L = k),   S(k) = P(L >= k),   h(k) = p(k) / S(k) = P(L = k | L >= k)

    ``h(k)`` is the probability that an episode which has lasted ``k`` units
    ends at exactly ``k``. Only observed lengths appear in the index. The
    estimate treats every episode as complete; drop censored episodes (for
    example ``open_at_end`` excursions) first.
    """
    arr = np.asarray(lengths)
    if arr.size and (not np.all(np.isfinite(arr.astype(float))) or np.any(arr != np.round(arr)) or np.any(arr < 1)):
        raise ValueError("lengths must be positive integers")
    counts = Counter(int(x) for x in arr)
    total = float(arr.size)
    ks = sorted(counts)
    pk = {k: counts[k] / total for k in ks}
    survival: dict[int, float] = {}
    running = 0.0
    for k in reversed(ks):
        running += pk[k]
        survival[k] = running
    return pd.DataFrame(
        {
            "count": [counts[k] for k in ks],
            "probability": [pk[k] for k in ks],
            "survival": [survival[k] for k in ks],
            "hazard": [pk[k] / survival[k] for k in ks],
        },
        index=pd.Index(ks, name="length"),
    )
