"""Split a price series into alternating up and down legs with a ZigZag rule.

A *pivot* is a swing high or swing low. While price is rising, the running
high is tracked; when price falls from it by at least the reversal amount, the
running high is confirmed as a pivot and a falling phase begins (and the
other way round)::

    reversal amount = threshold * extreme     (units="percent"; threshold 0.01 = 1 %)
    reversal amount = threshold               (units="points")

Rules, in the order they are applied on each bar:

* By default highs and lows are used (``use_high_low=True``); with ``False``
  the close stands in for both.
* Before the first pivot, both the running high and the running low are
  tracked; whichever is reversed first becomes the first pivot (if both are
  reversed on the same bar, the one that formed first, and the high if both
  formed on the same bar).
* A bar that extends the running extreme cannot also reverse it: a bar's
  internal order of high and low is unknown, and the extension is assumed
  to come first. A reversal therefore needs a later bar.
* Ties keep the earlier bar as the extreme.
* After a reversal, the new running extreme is the most extreme price of the
  bars after the pivot, up to and including the confirming bar.

Each *leg* runs from one pivot to the next. A leg is known only at its
``confirm_bar``: the bar on which price reversed far enough from the leg's
end to confirm it, which is never earlier than ``end_bar + 1``. The leg in
progress at the end of the data is not confirmed and is not returned.

This is the classic ZigZag construction, offered as a simple, transparent
way to obtain legs. Legs from any other source can be used with the rest of
:mod:`invstid.legs` if they have the same columns.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from invstid._validation import TIMESTAMP_COLUMN, prepare_ohlcv

__all__ = ["LEG_COLUMNS", "zigzag_legs"]

LEG_COLUMNS = [
    "leg_id",
    "direction",
    "start_bar",
    "end_bar",
    "confirm_bar",
    "start_time",
    "end_time",
    "confirm_time",
    "start_price",
    "end_price",
    "displacement",
    "magnitude",
    "duration_bars",
]


def zigzag_legs(
    bars: pd.DataFrame,
    threshold: float,
    *,
    units: str = "percent",
    use_high_low: bool = True,
    scale: str | None = None,
) -> pd.DataFrame:
    """Confirmed ZigZag legs of ``bars``. See the module documentation for the rules.

    Returns one row per leg with the columns of :data:`LEG_COLUMNS`:
    ``direction`` (``"up"`` or ``"down"``), bar positions in the sorted
    input, their timestamps, prices, ``displacement`` (end minus start),
    ``magnitude`` (its absolute value) and ``duration_bars`` (end bar minus
    start bar). With ``scale`` naming a column of ``bars`` (for example
    ``"atr"`` from :func:`invstid.add_atr_features`), a ``scale`` column
    holds that column's value on the leg's confirming bar, a causal
    normalizer for leg sizes.
    """
    if not threshold > 0:
        raise ValueError("threshold must be > 0")
    if units not in ("percent", "points"):
        raise ValueError("units must be 'percent' or 'points'")
    required = ["high", "low", "close"] if use_high_low else ["close"]
    if scale is not None:
        required.append(scale)
    frame = prepare_ohlcv(bars, required)
    if frame[required[:-1] if scale is not None else required].isna().any().any():
        raise ValueError("prices must not be missing; drop or fill incomplete bars first")
    highs = frame["high" if use_high_low else "close"].to_numpy(dtype=float)
    lows = frame["low" if use_high_low else "close"].to_numpy(dtype=float)

    def amount(extreme: float) -> float:
        return threshold * abs(extreme) if units == "percent" else threshold

    pivots: list[tuple[int, float, int]] = []  # (bar, price, confirming bar)
    n = len(frame)
    if n:
        trend = 0
        hi, hi_i = highs[0], 0
        lo, lo_i = lows[0], 0
        for i in range(1, n):
            if trend == 0:
                if highs[i] > hi:
                    hi, hi_i = highs[i], i
                if lows[i] < lo:
                    lo, lo_i = lows[i], i
                down = hi_i < i and lows[i] <= hi - amount(hi)
                up = lo_i < i and highs[i] >= lo + amount(lo)
                if down and up:
                    down = hi_i <= lo_i
                    up = not down
                if down:
                    pivots.append((hi_i, hi, i))
                    trend = -1
                    lo_i = hi_i + 1 + int(np.argmin(lows[hi_i + 1 : i + 1]))
                    lo = lows[lo_i]
                elif up:
                    pivots.append((lo_i, lo, i))
                    trend = 1
                    hi_i = lo_i + 1 + int(np.argmax(highs[lo_i + 1 : i + 1]))
                    hi = highs[hi_i]
            elif trend == 1:
                if highs[i] > hi:
                    hi, hi_i = highs[i], i
                elif lows[i] <= hi - amount(hi):
                    pivots.append((hi_i, hi, i))
                    trend = -1
                    lo_i = hi_i + 1 + int(np.argmin(lows[hi_i + 1 : i + 1]))
                    lo = lows[lo_i]
            else:
                if lows[i] < lo:
                    lo, lo_i = lows[i], i
                elif highs[i] >= lo + amount(lo):
                    pivots.append((lo_i, lo, i))
                    trend = 1
                    hi_i = lo_i + 1 + int(np.argmax(highs[lo_i + 1 : i + 1]))
                    hi = highs[hi_i]

    times = frame[TIMESTAMP_COLUMN]
    rows = []
    for k in range(1, len(pivots)):
        start_bar, start_price, _ = pivots[k - 1]
        end_bar, end_price, confirm_bar = pivots[k]
        displacement = float(end_price - start_price)
        row = {
            "leg_id": k - 1,
            "direction": "up" if displacement > 0 else "down",
            "start_bar": start_bar,
            "end_bar": end_bar,
            "confirm_bar": confirm_bar,
            "start_time": times.iloc[start_bar],
            "end_time": times.iloc[end_bar],
            "confirm_time": times.iloc[confirm_bar],
            "start_price": float(start_price),
            "end_price": float(end_price),
            "displacement": displacement,
            "magnitude": abs(displacement),
            "duration_bars": end_bar - start_bar,
        }
        if scale is not None:
            row["scale"] = float(frame[scale].iloc[confirm_bar])
        rows.append(row)
    columns = LEG_COLUMNS + (["scale"] if scale is not None else [])
    legs = pd.DataFrame(rows, columns=columns)
    for column in ("leg_id", "start_bar", "end_bar", "confirm_bar", "duration_bars"):
        legs[column] = legs[column].astype("int64")
    for column in ("start_time", "end_time", "confirm_time"):
        legs[column] = pd.to_datetime(legs[column], utc=True)
    return legs
