"""Stop/target rule factories.

A stop or target rule is always a plain function (fill_price,
reference_frame) -> price. This module provides fixed-points-from-fill,
ATR-multiple (read from the frozen reference frame), absolute and
risk-multiple factories. Any function with the same signature works.
"""

from __future__ import annotations

import math
from collections.abc import Callable

from invstid.simulation.spec import ReferenceFrame


def geometry_error(
    fill: float, stop: float, target: float | None, direction, *, require_target: bool = True
) -> str | None:
    """Validate absolute geometry without changing or rounding any price."""
    from invstid.simulation.spec import Direction

    if require_target and target is None:
        return "MISSING_TARGET"
    values = (fill, stop) if target is None else (fill, stop, target)
    try:
        finite = all(math.isfinite(x) for x in values)
    except TypeError:
        finite = False
    if not finite:
        return "NONFINITE_GEOMETRY"
    sign = Direction(direction).sign
    risk = sign * (fill - stop)
    if not math.isfinite(risk):
        return "NONFINITE_INITIAL_RISK"
    if risk <= 0:
        return "STOP_NOT_ADVERSE_OR_ZERO_RISK"
    if target is not None and sign * (target - fill) <= 0:
        return "TARGET_NOT_FAVORABLE"
    return None


def absolute_stop(reference_key: str = "planned_stop") -> Callable[[float, ReferenceFrame], float]:
    """Retain a frozen absolute stop even when the entry fill improves."""
    return lambda fill, ref: float(ref.values[reference_key])


def risk_multiple_target(stop_rule: Callable[[float, ReferenceFrame], float], multiple: float):
    """Fill-aware target: fill + R*(fill-stop), symmetric in direction.

    The runner independently validates directional stop/target placement.
    Risk always uses the actual fill and initial absolute stop.
    """
    if not math.isfinite(multiple) or multiple <= 0:
        raise ValueError("Reward multiple must be finite and positive")
    return lambda fill, ref: fill + multiple * (fill - stop_rule(fill, ref))


def fixed_points_above(points: float) -> Callable[[float, ReferenceFrame], float]:
    """price = fill_price + points (e.g. a short's stop)."""

    def _rule(fill_price: float, reference_frame: ReferenceFrame) -> float:
        return fill_price + points

    return _rule


def fixed_points_below(points: float) -> Callable[[float, ReferenceFrame], float]:
    """price = fill_price - points (e.g. a short's target)."""

    def _rule(fill_price: float, reference_frame: ReferenceFrame) -> float:
        return fill_price - points

    return _rule


def atr_multiple_above(multiple: float, atr_key: str = "t0_atr") -> Callable[[float, ReferenceFrame], float]:
    """price = fill_price + multiple * reference_frame.values[atr_key]
    (e.g. a short's ATR-relative stop). The ATR value itself is never
    read or recomputed here -- it comes from the frozen reference frame,
    exactly as it was at DETECTED."""

    def _rule(fill_price: float, reference_frame: ReferenceFrame) -> float:
        return fill_price + multiple * reference_frame.values[atr_key]

    return _rule


def atr_multiple_below(multiple: float, atr_key: str = "t0_atr") -> Callable[[float, ReferenceFrame], float]:
    """price = fill_price - multiple * reference_frame.values[atr_key]
    (e.g. a short's ATR-relative target)."""

    def _rule(fill_price: float, reference_frame: ReferenceFrame) -> float:
        return fill_price - multiple * reference_frame.values[atr_key]

    return _rule
