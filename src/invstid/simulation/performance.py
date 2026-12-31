"""Performance measurement for one independent simulation run.

These helpers summarise a sequence of per-trade outcomes (R multiples,
points or currency) ordered by exit time. They complement
:func:`~invstid.simulation.accounting.execution_metrics`, which reconciles
every candidate's disposition; the functions here describe the path of the
resolved outcomes.

They assume one position at a time, or independent opportunities whose
outcomes are simply summed. They do not model capital, leverage, position
sizing or overlapping exposure.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

__all__ = ["drawdown", "equity_curve", "performance_summary"]


def _outcomes(results: pd.DataFrame, value: str, time: str) -> pd.Series:
    if not isinstance(results, pd.DataFrame):
        raise TypeError("results must be a pandas DataFrame")
    missing = [c for c in (value, time) if c not in results.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    frame = results[[time, value]].copy()
    frame[value] = pd.to_numeric(frame[value], errors="coerce")
    frame = frame[frame[value].notna() & frame[time].notna()]
    frame = frame.sort_values(time, kind="mergesort")
    return pd.Series(frame[value].to_numpy(dtype=float), index=pd.DatetimeIndex(frame[time]), name=value)


def equity_curve(results: pd.DataFrame, value: str = "realized_r", time: str = "exit_time") -> pd.Series:
    """Cumulative sum of ``value`` ordered by ``time``.

    Rows whose value or time is missing (unresolved candidates) are skipped.
    Ties in ``time`` keep their input order.
    """
    return _outcomes(results, value, time).cumsum()


def drawdown(curve: pd.Series) -> pd.Series:
    """Distance of a cumulative curve below its running peak (zero or negative).

    The running peak starts at zero, so a curve that is negative from its first
    point is already in drawdown.
    """
    if not isinstance(curve, pd.Series):
        raise TypeError("curve must be a pandas Series")
    values = curve.to_numpy(dtype=float)
    peak = np.maximum.accumulate(np.concatenate([[0.0], values]))[1:]
    return pd.Series(values - peak, index=curve.index, name="drawdown")


def performance_summary(results: pd.DataFrame, value: str = "realized_r", time: str = "exit_time") -> dict:
    """Descriptive statistics for the resolved outcomes in ``results``.

    Returns a dictionary with ``trades``, ``total``, ``mean``, ``std``
    (sample, ddof=1), ``median``, ``win_rate`` (fraction of non-zero outcomes
    that are positive), ``profit_factor``, ``average_win``, ``average_loss``,
    ``largest_win``, ``largest_loss``, ``max_drawdown`` (most negative point
    of :func:`drawdown`), ``max_consecutive_losses`` and ``mean_over_std``
    (mean divided by standard deviation, per trade, not annualised).
    Undefined statistics are ``None``.
    """
    outcomes = _outcomes(results, value, time)
    x = outcomes.to_numpy()
    n = len(x)
    wins, losses = x[x > 0], x[x < 0]
    gross_win, gross_loss = float(wins.sum()), float(-losses.sum())
    std = float(np.std(x, ddof=1)) if n > 1 else None
    streak = longest = 0
    for v in x:
        streak = streak + 1 if v < 0 else 0
        longest = max(longest, streak)
    dd = drawdown(outcomes.cumsum()) if n else pd.Series(dtype=float)
    return {
        "trades": n,
        "total": float(x.sum()),
        "mean": float(x.mean()) if n else None,
        "std": std,
        "median": float(np.median(x)) if n else None,
        "win_rate": len(wins) / (len(wins) + len(losses)) if len(wins) + len(losses) else None,
        "profit_factor": gross_win / gross_loss if gross_loss > 0 else None,
        "average_win": float(wins.mean()) if len(wins) else None,
        "average_loss": float(losses.mean()) if len(losses) else None,
        "largest_win": float(wins.max()) if len(wins) else None,
        "largest_loss": float(losses.min()) if len(losses) else None,
        "max_drawdown": float(dd.min()) if n else None,
        "max_consecutive_losses": longest,
        "mean_over_std": float(x.mean()) / std if std and math.isfinite(std) and std > 0 else None,
    }
