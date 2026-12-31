# Architecture

INVSTID is a small, dependency-light Python library. The design goals
are, in order: **exact, documented definitions**; **reproducibility**;
**an API that composes with pandas**; and a stable public API.

## Package layout

```
src/invstid/
├── __init__.py            public API (re-exports) and __version__
├── indicators/
│   ├── __init__.py        INDICATORS registry and add_indicators()
│   ├── stretch.py         Stretch
│   ├── cumulative_stretch.py
│   ├── eszs.py            ESZS (streaming class + batch wrapper)
│   ├── vector.py          Vector
│   ├── energy.py          Energy (core indicator)
│   ├── crowding.py        Crowding
│   ├── displacement.py    Displacement (streaming class + batch wrapper)
│   └── atr.py, seso.py, dailyz.py, vwap.py, impulse.py   supplementary indicators (SUPPLEMENTARY_INDICATORS)
├── sessions.py            Session calendars for gap normalization
├── synthetic.py           Seeded synthetic OHLCV generator
├── parity.py              Reference-data comparator
├── simulation/            Event-driven execution engine (see simulation/overview.md)
│   ├── spec.py, runner.py   ExecutionSpec and the lifecycle walker
│   ├── fills.py, chronology.py, horizon.py, …   execution semantics
│   ├── accounting.py        ExecutionRecord, TradeRecord, execution_metrics
│   └── strategy.py, costs.py, performance.py    SignalStrategy, explicit costs, summaries
├── stats/                 Statistics for dependent data (see statistics/overview.md)
│   ├── distribution.py, forward.py, conditional.py   descriptive and conditional analysis
│   ├── bootstrap.py, effect_size.py                  uncertainty and effect sizes
│   ├── experiment.py, profiling.py                   splits, reproducibility, indicator profiles
│   └── plotting.py                                   figures (optional "viz" extra)
├── statespace/            KNN state space (see statespace/overview.md)
│   ├── space.py           StateSpace, StateSpaceConfig: scaling, distances, neighbour search
│   ├── summary.py         Neighborhood: probabilities, confidence, outcome summaries
│   └── evaluation.py      out-of-sample scores, calibration
├── data/                  Data plumbing (see data.md)
│   ├── providers.py       BarProvider interface; frame, CSV and synthetic providers
│   ├── candles.py         CandleBuilder: trades to epoch-aligned candles
│   └── bars.py            validate_bars, normalize_bars, aggregate_bars
├── terrain/               Cross-sectional models (see terrain/overview.md)
│   ├── terrain.py         rolling z-scores, terrain snapshot and summary, aligned time series
│   └── heatmap.py         treemap heatmap nodes and baselines
├── legs/                  Leg sequences (see legs/overview.md)
│   ├── zigzag.py          ZigZag leg detector
│   ├── outcomes.py        next-leg outcomes and leg features
│   └── predictors.py      unconditional, bucketed and KNN leg predictors
├── optimize.py            grid search, genetic algorithm, simulated annealing (see optimize.md)
├── plotting.py            Matplotlib panels (optional "viz" extra)
├── _pine.py               Rolling primitives (EMA variants, z-score, percent rank, …)
└── _validation.py         Input checking and normalization
```

Modules prefixed with `_` are internal. The indicators, sessions, synthetic
data and parity tools are re-exported from `invstid`; each subpackage
(`simulation`, `stats`, `statespace`, `data`, `terrain`, `legs`, `optimize`,
`plotting`) exports its public names in `__all__`.

## Public API and stability

From 1.0.0 INVSTID follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
The public API is every name exported from `invstid` and every name in the
`__all__` of a public module, with the documented columns, parameters and
defaults. Within 1.x:

- public names are not removed or renamed, and parameters keep their meaning
  and defaults;
- published indicator values do not change: a change to an indicator's
  output is a breaking change;
- bug fixes may change results where they contradict the documentation, and
  are listed in the [changelog](../CHANGELOG.md) under *Fixed*;
- internal modules (prefixed with `_`) and the contents of `RunResult`,
  `ExecutionRecord` metadata and `policy_ids` beyond their documented fields
  may change.

## Conventions

**One function per indicator.** `add_<name>_features(df, config=None)`
returns a *copy* of `df` with the indicator's columns appended. The input
is never mutated.

**Frozen configuration objects.** Each indicator has a `<Name>Config`
frozen dataclass whose defaults are the published INVSTID.com defaults.
Invalid parameters raise `ValueError` when the config is created, not
halfway through a calculation.

**Prefixed output columns.** Every output column starts with the indicator
name (`stretch_…`, `vector_…`, `crowding_…`), so all seven can be added to
one frame (`add_indicators`) without clashes. The five supplementary
indicators (ATR, SESO, DailyZ, Session VWAP, Impulse) follow the same conventions;
`add_indicators` adds them only when named, so its default output has not
changed since v0.1. A test enforces that adding
all indicators together gives the same values as adding each alone.

**Input normalization.** `_validation.prepare_ohlcv` is the single entry
check. It requires `timestamp_utc` plus the columns the indicator uses,
parses timestamps as UTC (naive values are assumed UTC), sorts by time,
keeps the first of duplicate timestamps, resets the index, and converts
price and volume columns to floats. Each indicator documents which columns
it requires.

**Batch and streaming.** Indicators whose original definition is a bar-by-bar
state machine (ESZS, Displacement, ATR, SESO, DailyZ) are implemented as streaming classes with
an `update()` method. Their batch functions drive the same class, so the two
modes cannot diverge (tests assert exact equality). The other indicators are
vectorized pandas computations.

**Shared primitives, kept where they are shared.** `_pine.py` holds the
rolling operations that several indicators use, with their warm-up and
missing-value semantics written down once. Two EMA seeding conventions
exist in the original definitions: first-value seeding (Vector, Crowding,
ESZS) and simple-average seeding (Stretch, Energy). Both are kept, because
changing one would change published indicator values. Logic used by a single
indicator stays in that indicator's module.

**Sessions as data.** Gap normalization needs to know where trading
sessions start. A `Session` (time zone and opening time) is passed in the
config; presets cover CME equity-index futures and US regular-hours equities.
See [sessions](sessions.md).

## Data flow

```
your OHLCV (or generate_ohlcv) ──► prepare_ohlcv ──► indicator ──► DataFrame + prefixed columns
                                                        │
                                   Session ─────────────┘ (Stretch, Cumulative Stretch, ESZS)

computed DataFrame + reference CSV ──► compare_to_reference ──► ParityResult (metrics, aligned rows)

OHLCV ──► SignalStrategy or ExecutionSpec ──► run ──► ExecutionRecords ──► execution_metrics
                                                          │
                                                          └──► apply_costs ──► performance_summary

OHLCV + indicators ──► add_forward_outcomes ──► conditional_outcomes / profile_indicator
                                                     │
outcomes (R, returns, …) ──► bootstrap_ci, effect sizes ◄┘    holdout_split / ExperimentRecord

indicators + forward outcomes ──► StateSpace.fit ──► query / query_frame ──► Neighborhood
                                        └──────────► evaluate_out_of_sample ──► skill vs base rates

trades ──► CandleBuilder ──► candles ──► validate_bars / normalize_bars ──► aggregate_bars
your source ──► BarProvider.stream() ──► Bar records ──► streaming indicators / to_frame()

closes per instrument ──► terrain_snapshot ──► density, peaks, summary ──► heatmap_nodes
                     └──► terrain_timeseries

OHLCV ──► zigzag_legs ──► leg_features + next_leg_outcomes ──► Unconditional / Bucketed / KNN predictors

objective(params) ──► grid_search / genetic_search / simulated_annealing ──► OptimizationResult
                         (on training splits only)                              └─► evaluate out of sample
```

[`examples/13_research_workflow.py`](../examples/13_research_workflow.py)
runs these flows together in one study.

The simulation engine has its own [architecture page](simulation/overview.md).
It follows the same conventions: frozen configuration, inputs normalized by
`prepare_ohlcv` (in `SignalStrategy`), no mutation of caller data, and no
implicit assumptions. Every execution choice is a named policy.

## Dependencies

| Dependency | Why |
| --- | --- |
| NumPy, pandas | Core numerics and the DataFrame API |
| matplotlib (optional, `viz`) | `invstid.plotting`, `invstid.stats.plotting` |
| scikit-learn (optional, `ml`) | Tree-based neighbour search (`StateSpaceConfig(backend="sklearn")`) |
| pytest, ruff, build (dev) | Tests, linting, packaging |

There are no network calls, data-vendor clients or broker integrations in
the package. `invstid.data.BarProvider` is the interface through which you
connect your own source.

## Testing strategy

See [Validation and testing](validation.md). In short: reference equivalence
with the original implementations, independent plain-Python recomputation,
hand-worked examples, edge cases and input validation, synthetic-data
properties, and end-to-end runs of every example.

## Extending

Capabilities were added as sibling modules (`invstid.simulation` in v0.2,
`invstid.stats` in v0.3, `invstid.statespace` in v0.4, `invstid.data`,
`invstid.terrain` and `invstid.legs` in v0.5, `invstid.optimize` in v1.0)
that consume the same DataFrame conventions. The project is now in
maintenance mode (see the [roadmap](roadmap.md)). An extension in your own
code, such as a new indicator, should follow the conventions above and come
with a documentation page, reference tests and an independent calculation;
see [CONTRIBUTING.md](../CONTRIBUTING.md).
