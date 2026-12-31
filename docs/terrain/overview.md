# Terrain and heatmap

`invstid.terrain` describes a *universe* of instruments at a moment in time:
where each one sits in its own recent price distribution, and how those
positions compare across the universe. It also assembles treemap-ready
heatmap nodes. The universe is yours; INVSTID ships no instrument lists,
constituent data or prices.

```python
from invstid.terrain import TerrainConfig, heatmap_nodes, terrain_snapshot, terrain_timeseries

snap = terrain_snapshot(closes, TerrainConfig(window=252, bins=40))  # closes: {name: Series} or a DataFrame
snap.density  # instruments x bins
snap.peaks  # peak_intensity, peak_bin, peak_z, tail_mass_pos, tail_mass_neg
snap.summary.hot  # most concentrated instruments
```

## Rolling z-scores

For each instrument separately (missing values dropped):

$$
z_t = \frac{p_t - \bar p_{t,W}}{s_{t,W}(p)}
$$

with the **sample** standard deviation (ddof = 1) over the last $W$ prices;
0 when the window is flat, undefined until $W$ prices exist. Note that this
is a z-score of the price *level*, not of returns: it says where the price
sits within its own recent range.

## Snapshot

The snapshot takes the last $W$ defined z-scores of every instrument and
estimates their density on **bins shared by the whole universe**:

$$
\text{edges} = \text{linspace}\big(\min(\text{all } z) - 10^{-9},\ \max(\text{all } z) + 10^{-9},\ \text{bins} + 1\big)
$$

and a histogram per instrument normalized to integrate to 1. Shared bins
make densities directly comparable across instruments.

From each density row:

| Field | Meaning |
| --- | --- |
| `peak_intensity` | The highest density |
| `peak_bin`, `peak_z` | Its bin and the bin centre |
| `tail_mass_pos` | Probability in bins whose centre is ≥ `tail_threshold` (2.0) |
| `tail_mass_neg` | Probability in bins whose centre is ≤ −`tail_threshold` |

An instrument with fewer than $W$ prices has no defined z-score. It is
given the single z-score 0 and a note is added to `snap.notes`, so it does
not disappear silently.

## Summary

With weights $w_i = \text{peak}_i / \sum \text{peak}$ (equal weights if every
peak is 0):

| Field | Definition |
| --- | --- |
| `hot` | The `top_n` (5) instruments with the highest peak intensity |
| `cold` | The `top_n` with the lowest |
| `concentration` | $\max w$ |
| `top_k_share` | Sum of the `top_k` (3) largest weights |
| `entropy` | $-\sum w \ln w / \ln N$; 1 when every peak is equal, 0 for a single instrument |

A tall, narrow peak means an instrument has stayed in a tight part of its own
distribution over the window; a flat, wide density means it has moved
through many states. The terrain **describes**; it does not predict.

## Time series

`terrain_timeseries(closes, window)` returns aligned rolling z-scores, one
column per instrument, for the last `window` timestamps at which **every**
instrument has a defined z-score. It is empty if any instrument has none.

## Heatmap

`heatmap_nodes(universe, closes, snapshot=None, color_by=..., size_by=..., group_by="sector", as_of=None)`
returns the node list of a treemap: group nodes (one per sector, in
alphabetical order), each followed by its leaves sorted by size, largest
first. `universe` is a table with a `symbol` column and optionally `name`,
`sector`, `industry` and `market_cap`.

| Leaf field | Definition (from closes up to `as_of`) |
| --- | --- |
| `price` | Last close |
| `daily_return` | 100 × (last close / previous close − 1) |
| `weekly_return` | 100 × (last close / close five bars earlier − 1) |
| `z_score` | The instrument's current terrain z-score (with a snapshot) |
| `terrain_rank` | 1 for the highest peak intensity in the snapshot, 2 for the next, … |
| `color_value` | The field named by `color_by`: `daily_return`, `weekly_return`, `z_score` or `terrain_rank` |
| `size_value` | `market_cap`, or 1 with `size_by="equal_weight"` |

Missing metrics are NaN. `heatmap_baseline(frames)` averages several node
frames per instrument (`terrain_rank` rounded to the nearest integer, halves
to even).

## What is not included

The original service also contained research-specific classification rules
built on the terrain. They are not part of INVSTID; see the
[scope assessment](../scope_assessment.md).

## Validation

Snapshots (at three window and bin settings), summaries, time series,
heatmap node lists for every colour, size and grouping option, and the
baseline reproduce the original implementations exactly on a synthetic
universe; see [validation](../validation.md).
