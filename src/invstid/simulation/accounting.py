"""Trade record schema and strategy-agnostic metrics.

Presentational groupings (by period, by classification, ...) belong in a
strategy's own reporting layer, composed on top of the generic helpers
here (`metrics`, `aggregate_by`). The engine's output contract stops at a
flat trades DataFrame, per-candidate execution records and these generic
aggregate statistics.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class ExecutionRecord:
    """One disposition per candidate, including nontrades and unresolved fills.

    The legacy TradeRecord/CSV interface remains unchanged. These records are
    the richer reconciliation interface; user metadata cannot replace fields.
    """

    candidate_id: str
    signal_time: pd.Timestamp
    direction: str
    status: str = "DETECTED"
    eligible: bool = False
    was_pending: bool = False
    activation_time: pd.Timestamp | None = None
    planned_entry: float | None = None
    planned_stop: float | None = None
    planned_target: float | None = None
    filled: bool = False
    fill_time: pd.Timestamp | None = None
    fill_type: str | None = None
    fill_price: float | None = None
    fill_reason: str | None = None
    stop: float | None = None
    target: float | None = None
    initial_risk: float | None = None
    pending_time: pd.Timestamp | None = None
    pending_reason: str | None = None
    competing_pending_rules: tuple[str, ...] = ()
    resolved: bool = False
    exit_time: pd.Timestamp | None = None
    exit_price: float | None = None
    exit_reason: str | None = None
    exit_provenance: str | None = None
    settlement_reason: str | None = None
    ambiguous: bool = False
    ambiguity_kind: str | None = None
    assumed_resolution: bool = False
    realized_points: float | None = None
    realized_r: float | None = None
    policy_ids: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


def execution_records_to_dataframe(records: list[ExecutionRecord]) -> pd.DataFrame:
    """Lossless canonical fields; metadata remains a separate dictionary."""
    from dataclasses import asdict

    return pd.DataFrame([asdict(r) for r in records])


def execution_metrics(records: list[ExecutionRecord], *, conservative_unresolved: bool = False) -> dict:
    """R metrics for ONE independent run/configuration; never a portfolio sum.

    Rates are fractions. Undefined ratios/means return None. Provable metrics
    exclude resolutions assigned by ambiguity policy, even if TradeRecord
    retains them for historical compatibility. Policy-resolved metrics are
    separately named. An opt-in sensitivity assigns each unresolved filled
    candidate -1R; it does not change that record or claim an observed stop.
    """
    if len({r.candidate_id for r in records}) != len(records):
        raise ValueError("Metrics require unique candidate IDs in one configuration")
    filled = [r for r in records if r.filled]
    resolved = [
        r
        for r in filled
        if r.resolved and r.realized_r is not None and np.isfinite(r.realized_r) and not r.assumed_resolution
    ]
    resolved_ids = {r.candidate_id for r in resolved}
    unproven = [r for r in filled if r.candidate_id not in resolved_ids]

    def values_metrics(items):
        values = np.array([r.realized_r for r in items], dtype=float)
        positive = float(values[values > 0].sum())
        negative = float(-values[values < 0].sum())
        wins, losses = int((values > 0).sum()), int((values < 0).sum())
        return {
            "gross_positive_r": positive,
            "gross_negative_r": negative,
            "signed_negative_r": -negative,
            "net_r": float(values.sum()),
            "mean_r_resolved": float(values.mean()) if len(values) else None,
            "positive_r_win_rate": wins / (wins + losses) if wins + losses else None,
            "positive_r_win_rate_nonzero_resolved": wins / (wins + losses) if wins + losses else None,
            "positive_r_win_rate_all_resolved": wins / len(values) if len(values) else None,
            "profit_factor": positive / negative if negative else None,
            "positive_r_trades": wins,
            "negative_r_trades": losses,
            "zero_r_trades": int((values == 0).sum()),
        }

    m = values_metrics(resolved)
    targets = sum(r.exit_reason == "TP" for r in resolved)
    stops = sum(r.exit_reason == "SL" for r in resolved)
    policy_resolved = [r for r in filled if r.resolved and r.realized_r is not None and np.isfinite(r.realized_r)]
    result = {
        "candidates": len(records),
        "eligible_candidates": sum(r.eligible for r in records),
        "pending_candidates": sum(r.was_pending for r in records),
        "filled": len(filled),
        "resolved": len(resolved),
        "unresolved": len(unproven),
        "target_exits": targets,
        "stop_exits": stops,
        "terminal_settlements": sum(r.settlement_reason is not None for r in resolved),
        "ambiguous_candidates": sum(r.ambiguous for r in records),
        "assumed_resolutions": sum(r.assumed_resolution for r in records),
        "cancelled": sum(r.status == "CANCELLED" for r in records),
        "invalidated": sum(r.status in ("INVALIDATED", "PRE_ENTRY_INVALIDATED") for r in records),
        "expired": sum(r.status == "EXPIRED_UNFILLED" for r in records),
        "pending_ambiguous": sum(r.status == "PENDING_AMBIGUOUS" for r in records),
        "pending_unresolved": sum(r.status == "PENDING_UNRESOLVED" for r in records),
        "rejected_before_fill": sum(r.status == "FILL_REJECTED" for r in records),
        "invalid_geometry": sum(r.status == "INVALID_GEOMETRY" for r in records),
        **m,
        "mean_r_admitted": m["net_r"] / len(filled) if filled else None,
        "target_vs_stop_win_rate": targets / (targets + stops) if targets + stops else None,
        "policy_resolved": len(policy_resolved),
        "policy_metrics": values_metrics(policy_resolved),
    }
    if conservative_unresolved:
        missing_risk = sum(
            r.initial_risk is None or not np.isfinite(r.initial_risk) or r.initial_risk <= 0 for r in unproven
        )
        denominator = m["gross_negative_r"] + len(unproven)
        result["conservative"] = {
            "unresolved_assigned_minus_one": len(unproven) if not missing_risk else 0,
            "unresolved_without_valid_risk": missing_risk,
            "net_r": m["net_r"] - len(unproven) if not missing_risk else None,
            "profit_factor": m["gross_positive_r"] / denominator if denominator and not missing_risk else None,
        }
    return result


@dataclass(frozen=True)
class TradeRecord:
    candidate_id: str
    classification: str | None
    signal_time: pd.Timestamp
    entry_time: pd.Timestamp
    entry_price: float
    exit_time: pd.Timestamp
    exit_price: float
    exit_reason: str
    ambiguous: bool
    pnl: float
    extra: dict[str, Any] = field(default_factory=dict)


def trades_to_dataframe(trades: list[TradeRecord]) -> pd.DataFrame:
    """Flat DataFrame with the generic core columns plus any strategy-supplied
    `extra` fields merged in as additional columns."""
    rows = []
    for t in trades:
        row = {
            "candidate_id": t.candidate_id,
            "classification": t.classification,
            "signal_time": t.signal_time,
            "entry_time": t.entry_time,
            "entry_price": t.entry_price,
            "exit_time": t.exit_time,
            "exit_price": t.exit_price,
            "exit_reason": t.exit_reason,
            "ambiguous": t.ambiguous,
            "pnl": t.pnl,
        }
        row.update(t.extra)
        rows.append(row)
    return pd.DataFrame(rows)


def metrics(df: pd.DataFrame, pnl_col: str = "pnl") -> dict[str, float]:
    """Generic aggregate stats for one group of trades: N, win_rate (%),
    mean pnl per trade, profit factor, total pnl."""
    pnl = df[pnl_col]
    gross_profit = pnl[pnl > 0].sum()
    gross_loss = -pnl[pnl < 0].sum()
    return {
        "N": len(df),
        "win_rate": (pnl > 0).mean() * 100 if len(df) else float("nan"),
        "mean_pnl": pnl.mean() if len(df) else float("nan"),
        "PF": (gross_profit / gross_loss) if gross_loss > 0 else np.inf,
        "total_pnl": pnl.sum(),
    }


def aggregate_by(df: pd.DataFrame, group_cols: list[str], pnl_col: str = "pnl") -> pd.DataFrame:
    """Generic group-and-summarize helper: metrics() applied per group,
    with the group key columns re-attached. Grouping is always sorted by
    the group columns, matching pandas' default `groupby(..., sort=True)`
    -- callers needing a different order should sort the result."""
    out_rows = []
    for key, g in df.groupby(group_cols, sort=True):
        key_tuple = key if isinstance(key, tuple) else (key,)
        row = dict(zip(group_cols, key_tuple, strict=True))
        row.update(metrics(g, pnl_col))
        out_rows.append(row)
    return pd.DataFrame(out_rows)
