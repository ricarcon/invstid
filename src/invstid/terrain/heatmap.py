"""Treemap-ready heatmap nodes for a universe you supply.

:func:`heatmap_nodes` turns a universe table and daily closes into the node
list a treemap needs: optional group nodes (one per sector) followed by leaf
nodes (one per instrument), each with a colour value and a size value.

Leaf metrics, from each instrument's closes up to ``as_of``::

    price          = last close
    daily_return   = 100 * (last close / previous close - 1)          (needs 2 closes)
    weekly_return  = 100 * (last close / close 5 bars earlier - 1)     (needs 6 closes)
    z_score        = the instrument's current terrain z-score          (with a snapshot)
    terrain_rank   = 1 for the highest terrain peak intensity, 2 for the next, ...

``color_by`` picks the colour value: ``daily_return``, ``weekly_return``,
``z_score`` or ``terrain_rank``. ``size_by`` picks the size value:
``market_cap`` or ``equal_weight`` (1 for every leaf). With
``group_by="sector"`` groups are ordered alphabetically and leaves within a
group by size, largest first; with ``group_by=None`` all leaves are sorted by
size. Missing metrics are NaN.

No universe or constituent data ships with INVSTID: the universe is yours.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from invstid.terrain.terrain import TerrainSnapshot

__all__ = ["COLOR_BY", "NUMERIC_LEAF_FIELDS", "SIZE_BY", "heatmap_baseline", "heatmap_nodes"]

COLOR_BY = ("daily_return", "weekly_return", "z_score", "terrain_rank")
SIZE_BY = ("market_cap", "equal_weight")
NUMERIC_LEAF_FIELDS = (
    "color_value",
    "size_value",
    "daily_return",
    "weekly_return",
    "z_score",
    "terrain_rank",
    "price",
    "market_cap",
)
_UNIVERSE_COLUMNS = ("symbol", "name", "sector", "industry", "market_cap")
_NODE_COLUMNS = [
    "id",
    "label",
    "type",
    "parent",
    "symbol",
    "name",
    "sector",
    "industry",
    "market_cap",
    "price",
    "daily_return",
    "weekly_return",
    "z_score",
    "terrain_rank",
    "color_value",
    "size_value",
]


def _metrics(closes: pd.Series | None, as_of: pd.Timestamp | None) -> tuple[float, float, float]:
    if closes is None:
        return np.nan, np.nan, np.nan
    values = pd.to_numeric(pd.Series(closes), errors="coerce").dropna()
    if as_of is not None:
        values = values[values.index <= as_of]
    bars = values.to_numpy(dtype=float)
    if len(bars) == 0:
        return np.nan, np.nan, np.nan
    price = float(bars[-1])
    daily = np.nan
    if len(bars) >= 2 and bars[-2] != 0:
        daily = (price / float(bars[-2]) - 1.0) * 100.0
    weekly = np.nan
    if len(bars) >= 6 and bars[-6] != 0:
        weekly = (price / float(bars[-6]) - 1.0) * 100.0
    return price, daily, weekly


def _terrain_fields(snapshot: TerrainSnapshot | None) -> tuple[dict[str, float], dict[str, int]]:
    if snapshot is None:
        return {}, {}
    intensity = {str(k): float(v) for k, v in snapshot.peaks["peak_intensity"].items()}
    ordered = sorted(intensity, key=lambda name: intensity[name], reverse=True)
    ranks = {name: rank + 1 for rank, name in enumerate(ordered)}
    return {str(k): float(v) for k, v in snapshot.current_z.items()}, ranks


def heatmap_nodes(
    universe: pd.DataFrame,
    closes: Mapping[str, pd.Series] | pd.DataFrame,
    *,
    snapshot: TerrainSnapshot | None = None,
    color_by: str = "daily_return",
    size_by: str = "market_cap",
    group_by: str | None = "sector",
    as_of: pd.Timestamp | str | None = None,
) -> pd.DataFrame:
    """Heatmap nodes for ``universe``. See the module documentation.

    ``universe`` needs a ``symbol`` column and may have ``name``, ``sector``,
    ``industry`` and ``market_cap``. ``closes`` maps symbols to daily close
    series (or is a DataFrame with one column per symbol); a symbol without
    closes gets NaN metrics. ``snapshot`` supplies ``z_score`` and
    ``terrain_rank``; its instruments are matched to symbols by name.
    """
    if color_by not in COLOR_BY:
        raise ValueError(f"color_by must be one of {COLOR_BY}")
    if size_by not in SIZE_BY:
        raise ValueError(f"size_by must be one of {SIZE_BY}")
    if group_by not in ("sector", None):
        raise ValueError("group_by must be 'sector' or None")
    if "symbol" not in universe.columns:
        raise ValueError("universe needs a 'symbol' column")
    records = universe.reindex(columns=list(_UNIVERSE_COLUMNS)).to_dict("records")
    if group_by == "sector" and any(pd.isna(r["sector"]) for r in records):
        raise ValueError("every instrument needs a sector when group_by='sector'")
    as_of_ts = None
    if as_of is not None:
        as_of_ts = pd.Timestamp(as_of)
    series = {str(c): closes[c] for c in closes} if isinstance(closes, pd.DataFrame) else dict(closes)
    current_z, ranks = _terrain_fields(snapshot)

    def leaf(record: dict, parent: str | None) -> dict:
        symbol = str(record["symbol"])
        closes_for = series.get(symbol)
        if closes_for is not None and as_of_ts is not None:
            index = pd.Series(closes_for).index
            if isinstance(index, pd.DatetimeIndex) and (index.tz is None) != (as_of_ts.tzinfo is None):
                raise ValueError("as_of and the close series must both be time-zone aware or both naive")
        price, daily, weekly = _metrics(closes_for, as_of_ts)
        z = current_z.get(symbol, np.nan)
        rank = ranks.get(symbol, np.nan)
        color = {"daily_return": daily, "weekly_return": weekly, "z_score": z, "terrain_rank": float(rank)}[color_by]
        market_cap = float(record["market_cap"]) if pd.notna(record["market_cap"]) else np.nan
        size = market_cap if size_by == "market_cap" else 1.0
        return {
            "id": f"{record['sector']}_{symbol}" if parent is not None else symbol,
            "label": symbol,
            "type": "leaf",
            "parent": parent,
            "symbol": symbol,
            "name": record["name"],
            "sector": record["sector"],
            "industry": record["industry"],
            "market_cap": market_cap,
            "price": price,
            "daily_return": daily,
            "weekly_return": weekly,
            "z_score": z,
            "terrain_rank": rank,
            "color_value": color,
            "size_value": size,
        }

    def by_size(node: dict) -> float:
        value = node["size_value"]
        return 0.0 if pd.isna(value) else value

    nodes: list[dict] = []
    if group_by == "sector":
        sectors: dict[str, list[dict]] = {}
        for record in records:
            sectors.setdefault(str(record["sector"]), []).append(record)
        for sector in sorted(sectors):
            nodes.append({"id": sector, "label": sector, "type": "group", "parent": None})
            leaves = [leaf(record, sector) for record in sectors[sector]]
            leaves.sort(key=by_size, reverse=True)
            nodes.extend(leaves)
    else:
        leaves = [leaf(record, None) for record in records]
        leaves.sort(key=by_size, reverse=True)
        nodes.extend(leaves)
    out = pd.DataFrame(nodes, columns=_NODE_COLUMNS)
    out["terrain_rank"] = out["terrain_rank"].astype("Int64")
    return out


def heatmap_baseline(frames: Sequence[pd.DataFrame]) -> pd.DataFrame:
    """The average heatmap over several node frames from :func:`heatmap_nodes`.

    Each leaf's numeric fields are averaged over the frames in which they are
    defined (``terrain_rank`` is rounded to the nearest integer, halves to
    even); identity fields come from the leaf's last appearance. Group nodes
    come first, then leaves sorted by average size, largest first.
    """
    if not frames:
        raise ValueError("frames must not be empty")
    groups: dict[str, dict] = {}
    identity: dict[str, dict] = {}
    values: dict[str, dict[str, list[float]]] = {}
    for frame in frames:
        for node in frame.to_dict("records"):
            if node["type"] == "group":
                groups[node["id"]] = node
                continue
            symbol = node["symbol"]
            identity[symbol] = node
            fields = values.setdefault(symbol, {})
            for name in NUMERIC_LEAF_FIELDS:
                value = node.get(name)
                if value is not None and not pd.isna(value):
                    fields.setdefault(name, []).append(float(value))
    leaves = []
    for symbol, template in identity.items():
        node = dict(template)
        for name in NUMERIC_LEAF_FIELDS:
            observed = values[symbol].get(name, [])
            if not observed:
                continue
            mean_value = sum(observed) / len(observed)
            node[name] = round(mean_value) if name == "terrain_rank" else mean_value
        leaves.append(node)
    leaves.sort(key=lambda n: 0.0 if pd.isna(n["size_value"]) else n["size_value"], reverse=True)
    out = pd.DataFrame(list(groups.values()) + leaves, columns=_NODE_COLUMNS)
    out["terrain_rank"] = out["terrain_rank"].astype("Int64")
    return out
