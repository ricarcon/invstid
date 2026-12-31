# Test fixtures

All fixtures are synthetic. They contain no market data.

## `reference/`

Reference outputs recorded once, at extraction, from the original
(pre-release) implementations of the seven indicators. They are used by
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

Floats are written with 17 significant digits, so values round-trip exactly.

The fixtures are frozen. If an intentional change alters an indicator's
values or an execution record, it is a breaking change: document it in the
CHANGELOG and explain how the fixtures were regenerated.
