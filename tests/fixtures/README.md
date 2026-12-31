# Test fixtures

All fixtures are synthetic. They contain no market data.

## `reference/`

Reference outputs recorded once, at extraction, from the original
(pre-release) implementations of the seven indicators (and, below, of the
later extractions). They are used by
`tests/test_reference_equivalence.py`.

| File | Content |
| --- | --- |
| `<dataset>_input.csv.gz` | Input bars generated with `invstid.generate_ohlcv` |
| `<dataset>_reference.csv.gz` | Original-implementation outputs for those bars, using the column names of this package |

| Dataset | Generation | Notes |
| --- | --- | --- |
| `futures` | `generate_ohlcv(1600, market=replace(SyntheticMarket(), bar_minutes=30), seed=2024)` | 23-hour sessions |
| `equity_rth` | `generate_ohlcv(1600, market=replace(SyntheticMarket.us_equity_rth(), bar_minutes=15), seed=7)` | Stretch and Cumulative Stretch use `US_EQUITY_RTH` |
| `edge` | `generate_ohlcv(1200, market=replace(SyntheticMarket(), bar_minutes=15), seed=99)`, then rows 400–460 set to a flat price, rows 700–705 given zero range and rows 900–930 volume 1 | Edge cases |

All indicators use default parameters except Stretch and Cumulative Stretch
on `equity_rth` (session) and Cumulative Stretch's own 200-bar Stretch
window. ESZS uses its default UTC-day boundary.

### Simulation engine

| File | Content |
| --- | --- |
| `simulation_records.csv.gz` | 19,155 execution records: one row per candidate across the 265 scenarios in `tests/simulation/scenarios.py` |
| `simulation_metrics.csv.gz` | `execution_metrics` (with the conservative sensitivity) for each scenario |

Both were recorded by running the original (pre-release) engine on the
scenario catalogue, whose bars come from `tests/simulation/scenarios.market_bars()`
(4,000 one-minute bars, `seed=21`). They are used by
`tests/simulation/test_reference_equivalence.py`. Tie-break callables are
omitted from `policy_ids`, because their names depend on the module that
defines them.

### Statistics

| File | Content |
| --- | --- |
| `stats_input.csv.gz` | 5,000 bars from `generate_ohlcv(5000, seed=31)` with default Stretch, ESZS and Energy, plus Stretch rounded to one decimal (exact ties) |
| `stats_runs_input.csv.gz` | Lengths of runs of rising or falling closes in those bars, and the 3-bar return after each run |
| `stats_weighted_input.csv.gz` | Six value/weight samples (sizes 1 to 200; one with equal weights) |
| `stats_*_reference.csv.gz` | Outputs of the original research functions on those inputs: quantiles, forward outcomes, transitions, excursions, and printed diagnostics (with their printed precision) |

They are used by `tests/stats/test_reference_equivalence.py`.

### State space

| File | Content |
| --- | --- |
| `statespace_complete_input.csv.gz` | 4,281 labelled states: Stretch, ESZS, Vector and Energy on `generate_ohlcv(4500, seed=41)`, with 3-bar forward return, label (threshold 0.0005), MFE and MAE |
| `statespace_complete_queries.csv.gz` | 60 query states (30 taken from the input, 30 drawn at random) |
| `statespace_complete_neighbors.csv.gz`, `statespace_complete_summary.csv.gz` | The original classifier's 100 neighbours (positions, distances) and summaries for each query |
| `statespace_pairwise_input.csv.gz` | 3,000 of those states with 15% of each feature removed at random, a constant feature and a synthetic outcome |
| `statespace_pairwise_queries.csv.gz` | 40 queries, some with missing features (three have no eligible neighbour) |
| `statespace_pairwise_neighbors.csv.gz`, `statespace_pairwise_summary.csv.gz` | The original analogue search's 25 neighbours, weights (with exact matches dominating) and weighted quartiles |

They are used by `tests/statespace/test_reference_equivalence.py`.

### Supplementary indicators (v0.5)

| File | Content |
| --- | --- |
| `<dataset>_supplementary_reference.csv.gz` | ATR, SESO, DailyZ and Session VWAP (default parameters) from the original implementations, for the three indicator datasets above |
| `<dataset>_impulse_reference.csv.gz` | Impulse body stress and thresholds from the original implementation, for the default settings (`l100`), lookback 20 at the 90th percentile (`l20`) and lookback 20 at the 80th percentile with dojis left undefined (`l20nodoji`); buckets |

Used by `tests/test_supplementary_indicators.py`.

### Data tooling (v0.5)

| File | Content |
| --- | --- |
| `data_trades_input.csv.gz` | 20,000 synthetic trades (seeded Student-t price steps on a 0.25 grid, exponential gaps with occasional long pauses, about 0.3% missing, NaN or infinite prices) |
| `data_candles_reference.csv.gz` | The original candle builder's completed 120-second candles for those trades |
| `data_1m_input.csv.gz` | 2,850 one-minute bars: `generate_ohlcv(3000, bar_minutes=1, seed=55)` with 150 bars removed, plus a random trade count |
| `data_2m_reference.csv.gz` | The original 1-minute-to-2-minute aggregation of those bars |

Used by `tests/dataio/test_data.py`.

### Terrain and heatmap (v0.5)

| File | Content |
| --- | --- |
| `terrain_input.csv.gz` | Daily closes of 13 synthetic instruments: random walks of different lengths, one with a flat stretch, one with missing days and one too short for the window |
| `terrain_snapshot_reference.csv.gz` | The original terrain snapshot (densities, peaks, current z-scores, summary and bin range) for windows and bins 60/25, 252/40 and 20/7 |
| `terrain_timeseries_reference.csv.gz` | The original aligned z-score time series (window 60), without the short instrument |
| `heatmap_universe.csv.gz` | A synthetic universe table (three made-up sectors; one instrument without closes, one without a market value) |
| `heatmap_reference.csv.gz`, `heatmap_baseline_reference.csv.gz` | The original heatmap nodes for ten dates (daily return, market value, by sector) and their baseline |

Used by `tests/terrain/test_terrain.py`.

### Leg prediction (v0.5)

| File | Content |
| --- | --- |
| `legs_input.csv.gz` | 2,110 ZigZag legs (0.35%) of `generate_ohlcv(30000, seed=77)` with ATR(14) at confirmation as the scale |
| `legs_outcomes_reference.csv.gz` | The original next-leg targets for every leg pair |
| `legs_bucketed_reference.csv.gz` | The original unconditional summary, quantile cut points and bucketed summary for every leg |
| `legs_queries.csv.gz` | 150 query feature rows (15% of values removed; one exact match; one with no features) |
| `legs_knn_reference.csv.gz` | The original KNN and inverse-distance KNN predictions (neighbours, distances, summaries) at four settings |

Used by `tests/legs/test_legs.py`. The original methods received the legs
through minimal stand-ins for their own leg type; no other part of the
original leg research was involved.

Floats are written with 17 significant digits, so values round-trip exactly.

The fixtures are frozen. If an intentional change alters an indicator's
values or an execution record, it is a breaking change: document it in the
CHANGELOG and explain how the fixtures were regenerated.

### Parameter search (v1.0)

| File | Content |
| --- | --- |
| `optimize_grid_reference.csv.gz` | The original grid optimizer's 108 evaluations of a synthetic four-parameter objective, with its best point |
| `optimize_genetic_history.csv.gz`, `optimize_genetic_evaluations.csv.gz` | The original genetic algorithm's per-generation history and every evaluation, in four settings (with and without an ordering constraint; one stops early) |
| `optimize_annealing_reference.csv.gz` | The original annealer's moves, acceptances and final state for a synthetic six-parameter objective, in three settings |

The objectives are defined in `tests/test_optimize.py` and use only arithmetic. Used by `tests/test_optimize.py`.
