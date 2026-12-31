"""Transaction costs and slippage applied to simulated outcomes.

The execution engine settles fills and exits at the prices its fill model
and exit chronology determine; it deliberately deducts no fees and adds no
implicit slippage, so that gross outcomes stay comparable across cost
assumptions. :func:`apply_costs` layers an explicit :class:`CostModel` on top
of those gross outcomes and adds separately named net columns. The original
gross columns are never modified.

All costs are expressed in price points per contract or share, the same
unit as ``realized_points`` and ``pnl``. Net R divides net points by the
initial risk recorded at the fill, so a cost of one tick on a ten-tick stop
costs 0.1 R.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

__all__ = ["CostModel", "apply_costs"]


@dataclass(frozen=True)
class CostModel:
    """Round-trip trading costs, in price points.

    Parameters
    ----------
    commission_per_side:
        Fixed fee per fill (entry and exit are each one side), expressed in
        price points.
    slippage_per_side:
        Fixed adverse price movement per fill, in price points.
    slippage_bps:
        Proportional adverse movement per fill, in basis points of that
        fill's price (entry price for the entry side, exit price for the exit).
    """

    commission_per_side: float = 0.0
    slippage_per_side: float = 0.0
    slippage_bps: float = 0.0

    def __post_init__(self) -> None:
        for name in ("commission_per_side", "slippage_per_side", "slippage_bps"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be a number")
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")

    def round_trip_cost(self, entry_price, exit_price):
        """Total cost in price points for one entry and one exit.

        Accepts scalars or array-likes; returns the same shape.
        """
        entry = np.asarray(entry_price, dtype=float)
        exit_ = np.asarray(exit_price, dtype=float)
        fixed = 2.0 * (self.commission_per_side + self.slippage_per_side)
        proportional = self.slippage_bps * 1e-4 * (np.abs(entry) + np.abs(exit_))
        return fixed + proportional


def apply_costs(results: pd.DataFrame, model: CostModel) -> pd.DataFrame:
    """Return a copy of ``results`` with cost and net columns added.

    ``results`` may be either output of the engine:

    - ``execution_records_to_dataframe(run_result.executions)``: uses
      ``fill_price``, ``exit_price``, ``realized_points`` and ``initial_risk``
      and adds ``cost_points``, ``net_points`` and ``net_r``;
    - ``trades_to_dataframe(run_result.trades)``: uses ``entry_price``,
      ``exit_price`` and ``pnl`` and adds ``cost_points`` and ``net_pnl``.

    Rows without an exit (unresolved or never filled) get NaN costs and net
    values: a cost is charged only where a round trip was observed.
    """
    if not isinstance(results, pd.DataFrame):
        raise TypeError("results must be a pandas DataFrame")
    if not isinstance(model, CostModel):
        raise TypeError("model must be a CostModel")
    out = results.copy()
    if {"fill_price", "exit_price", "realized_points"}.issubset(out.columns):
        entry, gross = "fill_price", "realized_points"
    elif {"entry_price", "exit_price", "pnl"}.issubset(out.columns):
        entry, gross = "entry_price", "pnl"
    else:
        raise ValueError(
            "results needs fill_price/exit_price/realized_points (execution records) "
            "or entry_price/exit_price/pnl (trades)"
        )
    entry_price = pd.to_numeric(out[entry], errors="coerce")
    exit_price = pd.to_numeric(out["exit_price"], errors="coerce")
    gross_points = pd.to_numeric(out[gross], errors="coerce")
    observed = entry_price.notna() & exit_price.notna() & gross_points.notna()
    cost = pd.Series(np.nan, index=out.index, dtype=float)
    cost[observed] = model.round_trip_cost(entry_price[observed], exit_price[observed])
    out["cost_points"] = cost
    if gross == "realized_points":
        out["net_points"] = gross_points - cost
        risk = pd.to_numeric(out.get("initial_risk"), errors="coerce") if "initial_risk" in out else np.nan
        with np.errstate(divide="ignore", invalid="ignore"):
            net_r = out["net_points"] / risk
        out["net_r"] = pd.Series(net_r, index=out.index).where(pd.Series(risk, index=out.index) > 0)
    else:
        out["net_pnl"] = gross_points - cost
    return out
