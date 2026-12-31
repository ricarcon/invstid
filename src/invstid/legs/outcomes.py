"""What followed each leg, and simple descriptors of the legs before it.

Given a table of alternating legs (from :func:`~invstid.legs.zigzag_legs` or
any source with the same columns), :func:`next_leg_outcomes` records, for
each leg A, the leg B that followed it::

    reversal             B ends at or beyond A's start: end(B) <= start(A) after an up leg,
                         end(B) >= start(A) after a down leg (B retraced all of A)
    magnitude            |end(B) - start(B)|
    magnitude_normalized magnitude / scale(A)        (when the legs have a ``scale`` column)
    magnitude_relative   magnitude / magnitude(A)
    duration_bars        bars from B's start to its end
    duration             time from B's start to its end
    new_extreme          B ends beyond the end of the leg before A, the previous leg in
                         B's direction (higher high or lower low); missing for the first leg
    known_at_bar         B's confirming bar: the first bar at which the outcome is known

B always runs opposite to A, so its direction alone says nothing; *reversal*
asks whether B undid A entirely. An outcome is not known until B is
confirmed, so when training a predictor on past legs for a query at bar
``t``, use only rows with ``known_at_bar <= t``.

:func:`leg_features` describes the current leg and the ``depth - 1`` legs
before it. Every feature is known at the current leg's confirming bar.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["leg_features", "next_leg_outcomes"]

_REQUIRED = ("direction", "start_price", "end_price", "magnitude", "duration_bars", "confirm_bar")


def _check_legs(legs: pd.DataFrame) -> None:
    missing = sorted(set(_REQUIRED) - set(legs.columns))
    if missing:
        raise ValueError(f"legs is missing columns: {missing}")
    directions = legs["direction"].to_numpy()
    if not set(directions) <= {"up", "down"}:
        raise ValueError("direction must be 'up' or 'down'")
    if len(directions) > 1 and (directions[1:] == directions[:-1]).any():
        raise ValueError("legs must alternate between 'up' and 'down'")
    if (legs["magnitude"] <= 0).any():
        raise ValueError("every leg needs a positive magnitude")


def next_leg_outcomes(legs: pd.DataFrame) -> pd.DataFrame:
    """The outcome of the leg that followed each leg (see the module documentation).

    The result has the index of ``legs``. The last leg has no successor, so
    its outcome is missing (``reversal`` is ``<NA>``). ``duration`` requires
    ``start_time`` and ``end_time``; ``magnitude_normalized`` requires a
    ``scale`` column.
    """
    _check_legs(legs)
    n = len(legs)
    nxt = legs.shift(-1)
    up = (legs["direction"] == "up").to_numpy()
    start_a = legs["start_price"].to_numpy(dtype=float)
    end_b = nxt["end_price"].to_numpy(dtype=float)
    has_next = np.arange(n) < n - 1
    reversal = np.where(up, end_b <= start_a, end_b >= start_a)
    out = pd.DataFrame(index=legs.index)
    out["reversal"] = pd.array(np.where(has_next, reversal, False), dtype="boolean")
    out.loc[~has_next, "reversal"] = pd.NA
    out["next_direction"] = nxt["direction"]
    out["magnitude"] = nxt["magnitude"].astype(float)
    if "scale" in legs.columns:
        out["magnitude_normalized"] = out["magnitude"] / legs["scale"].astype(float)
    out["magnitude_relative"] = out["magnitude"] / legs["magnitude"].astype(float)
    out["duration_bars"] = nxt["duration_bars"].astype(float)
    if {"start_time", "end_time"} <= set(legs.columns):
        out["duration"] = pd.to_datetime(nxt["end_time"], utc=True) - pd.to_datetime(nxt["start_time"], utc=True)
    previous_end = legs["end_price"].shift(1).to_numpy(dtype=float)
    beyond = np.where(up, end_b < previous_end, end_b > previous_end)  # B runs opposite to A
    defined = has_next & ~np.isnan(previous_end)
    new_extreme = pd.array(np.where(defined, beyond, False), dtype="boolean")
    new_extreme[~defined] = pd.NA
    out["new_extreme"] = new_extreme
    out["known_at_bar"] = nxt["confirm_bar"].astype("Int64")
    return out


def leg_features(legs: pd.DataFrame, depth: int = 3) -> pd.DataFrame:
    """Descriptors of each leg and the ``depth - 1`` legs before it.

    For lag ``k`` (0 = the current leg, 1 = the leg before it, ...):
    ``lag{k}_direction`` (+1 up, -1 down), ``lag{k}_magnitude``,
    ``lag{k}_duration_bars``, ``lag{k}_ratio`` (magnitude relative to the leg
    before it) and, when the legs have a ``scale`` column,
    ``lag{k}_magnitude_normalized`` (magnitude divided by the current leg's
    scale). Features that need legs before the first one are NaN.
    """
    if depth < 1:
        raise ValueError("depth must be >= 1")
    _check_legs(legs)
    magnitude = legs["magnitude"].astype(float)
    direction = np.where(legs["direction"] == "up", 1.0, -1.0)
    per_leg = pd.DataFrame(
        {
            "direction": direction,
            "magnitude": magnitude,
            "duration_bars": legs["duration_bars"].astype(float),
            "ratio": magnitude / magnitude.shift(1),
        },
        index=legs.index,
    )
    columns = {}
    for k in range(depth):
        shifted = per_leg.shift(k)
        for name in ("direction", "magnitude", "duration_bars", "ratio"):
            columns[f"lag{k}_{name}"] = shifted[name]
        if "scale" in legs.columns:
            columns[f"lag{k}_magnitude_normalized"] = shifted["magnitude"] / legs["scale"].astype(float)
    return pd.DataFrame(columns, index=legs.index)
