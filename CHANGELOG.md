# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
Changes to published indicator values are treated as breaking changes.

## [Unreleased]

## [1.0.0] - 2026-12-31

The final milestone: parameter search, an integrated research workflow,
case studies, and a stable public API. Everything in 0.5.0 keeps working:
all 352 public names of 0.5.0 are present with unchanged parameters, and the
0.5.0 test suite passes apart from its version number and its list of
example scripts. The roadmap is complete, and INVSTID is now in maintenance
mode.

### Added

- `invstid.optimize`: grid search, a genetic algorithm and simulated
  annealing over a user-supplied objective, recording every evaluation.
  Extracted from the original research optimizers, which were tied to one
  strategy configuration, and reproducing them exactly on synthetic
  objectives (four new fixtures). The annealer reports both its best and its
  final state. [Documentation](docs/optimize.md) on searching training data
  only and judging the result out of sample.
- `examples/13_research_workflow.py`: one reproducible study through the
  whole toolkit, from synthetic data and an experiment record to a held-out
  simulation of a rule chosen by grid search on training data. It makes no
  claim of profitability; on random-walk data the training result does not
  survive, which is what it demonstrates.
- Three [case studies](docs/case_studies/README.md), each with a synthetic
  script in `examples/case_studies/`: indicator validation and TradingView
  parity methodology (including the vendor sensitivity of recursive
  indicators), statistical profiling with intervals and effect sizes, and
  simulation engine design and execution-contract validation. Established
  findings from the original research are kept apart from illustrative
  synthetic results. No strategies, settings or performance results are
  included.
- A public API and stability policy in the
  [architecture](docs/architecture.md#public-api-and-stability) page.

### Changed

- Development status is now *Production/Stable*.
- The [scope assessment](docs/scope_assessment.md) records the final
  disposition of every unpublished component of the original system.
- README, architecture, roadmap and validation pages describe the complete
  toolkit; validation section 10 lists the platforms on which 1.0.0 was
  tested. Cross-platform validation of 1.0.0 is incomplete: it was tested on
  Windows with Python 3.12 only.

### Fixed

- `SignalStrategy` now checks stops and targets on every held bar when the
  holding period spans a session or weekend gap. It used a wall-clock scan
  window of `hold_bars × bar_minutes`, which ended before the timeout bar
  whenever the bars had a gap, so the bars after the gap were skipped: a
  trade could reach its time exit after its stop or target had been hit.
  Results change only for such trades. Their `policy_ids["horizon"]` is now
  `HeldBarsHorizon`. Found by the differential test in the simulation case
  study. `BarCountHorizon` itself is unchanged.

## [0.5.0] - 2026-12-31

Leg sequences, terrain and heatmap models, data tooling and five
supplementary indicators. Everything in 0.4.0 is unchanged; in particular
`add_indicators()` with no names still adds exactly the seven core
indicators.

### Added

- Supplementary indicators, each with a streaming class or batch function
  and a documentation page: `ATR` / `add_atr_features` (Wilder or simple),
  `SESO` / `add_seso_features` (z-score of the trend EMA's regression
  slope), `DailyZ` / `add_dailyz_features` (today's move against recent
  daily moves, sessions ending 16:00 New York by default),
  `add_vwap_features` (session VWAP, distance z-score, bands, slopes and
  accelerations) and `Impulse` / `add_impulse_features` (candle body size
  against recent bodies of the same colour in the same time-of-day bucket).
  They are listed in `SUPPLEMENTARY_INDICATORS` and added
  by `add_indicators` only when named.
- `invstid.data`: the `BarProvider` interface with frame, CSV and
  synthetic providers; `CandleBuilder` and `build_candles` (trades to
  epoch-aligned candles); `validate_bars`, `normalize_bars` and
  `BarValidationError` (named rules: boundary, duplicate, incomplete,
  volume, OHLC consistency, tick grid); `aggregate_bars` (epoch-aligned
  aggregation with bar counts); `price_on_grid` and `floor_to_grid`.
- `invstid.terrain`: `rolling_zscore`, `terrain_snapshot` (shared-bin
  densities, peaks, tail masses, hot and cold lists, concentration, top-k
  share and entropy), `terrain_timeseries`, `heatmap_nodes` (treemap nodes
  for a user-supplied universe) and `heatmap_baseline`.
- `invstid.legs`: `zigzag_legs` (a documented ZigZag with causal
  confirmation bars), `next_leg_outcomes` (reversal, size, normalized and
  relative size, duration, new extreme, and when each is known),
  `leg_features`, and `UnconditionalLegPredictor`, `BucketedLegPredictor`
  (direction, threshold and quantile buckets) and `KNNLegPredictor`
  (missing-tolerant distance, uniform or inverse-distance weights).
- Examples 10 (leg sequences, walk-forward, with a construction effect
  explained), 11 (terrain and heatmap) and 12 (candles from trades).
- Documentation: the new modules and indicators, validation section 7, and
  a scope assessment of what remains unpublished and why.

### Validation

- The supplementary indicators, candle builder, bar aggregation and rules,
  terrain snapshot, summary and time series, heatmap nodes and baseline,
  and the leg outcome definitions and predictors reproduce the original
  implementations **exactly** on synthetic data; 21 new reference fixtures.
  Across platforms, floating-point values agree to within 10⁻¹¹ relative
  (summation order), and the tests use a relative tolerance of 10⁻⁹.
- Validation is now local; GitHub Actions is disabled. This release was
  validated on Windows with Python 3.12 only: cross-platform validation is
  incomplete (see validation section 10).

### Changed

- `.gitignore` keeps ignoring `data/` directories, with one exception for
  the `src/invstid/data/` package.

## [0.4.0] - 2026-12-31

K-nearest-neighbour state-space analysis. Everything in 0.3.0 is unchanged.

### Added

- `invstid.statespace`:
  - `StateSpace` and `StateSpaceConfig`: standardized feature vectors,
    Euclidean (complete) or root-mean-square pairwise-missing distance
    with a minimum overlap, deterministic tie-breaking, and uniform or
    inverse-distance weights with an optional exact-match rule;
  - `Neighborhood`: the analogues (distance, similarity, weight, label,
    outcomes, features), label probabilities, bias, margin, decisiveness,
    entropy-based confidence, predicted label, and weighted and unweighted
    outcome summaries;
  - exclusion windows against self-matches and overlapping outcomes, and
    batch queries with `query_frame`;
  - evaluation: `evaluate_out_of_sample` (Brier score and skill, log loss,
    accuracy, rank correlation, all against base rates),
    `probability_scores` and `calibration_table`.
- Optional `ml` extra (scikit-learn) for a tree-based search backend; the
  default NumPy backend needs no extra dependency. A CI job tests the backend.
- Example 09 (historical analogues and out-of-sample evaluation on synthetic
  data, no predictive claims).
- Documentation: state-space overview.
- Tests: reference equivalence with the original classifier and analogue
  search on synthetic inputs, brute-force checks, and properties.

## [0.3.0] - 2026-12-31

Statistics for dependent, time-ordered data. Everything in 0.2.0 is unchanged.

### Added

- `invstid.stats`:
  - distributions: `quantiles`, `weighted_quantile(s)` (a weighted extension
    that reduces exactly to NumPy's linear quantile under equal weights), and
    `describe_distribution` (moments, tail fractions, extreme z-scores);
  - forward outcomes: `add_forward_outcomes` (forward return, three-way label,
    MFE and MAE for one or more horizons);
  - conditional analysis: `conditional_outcomes`, `threshold_transitions`,
    `excursions` and `run_hazard`;
  - bootstrap: `bootstrap_ci`, `bootstrap_difference`,
    `block_length_sensitivity` and `bootstrap_indices`, with iid, moving-block,
    circular and stationary resampling;
  - effect sizes: `cohens_d`, `hedges_g` (exact correction), `cliffs_delta`
    and `probability_of_superiority`;
  - experiment design: `holdout_split` and `walk_forward_splits` with gaps,
    `fingerprint` and `ExperimentRecord`;
  - indicator profiling: `profile_indicator` and `IndicatorProfile`;
  - figures: `invstid.stats.plotting` (`plot_distribution`,
    `plot_conditional_outcomes`, `plot_bootstrap`).
- Examples 07 (indicator profile with an out-of-sample check) and 08
  (bootstrap coverage on dependent data, effect sizes). Both are synthetic
  case studies with no predictive claims.
- Documentation: statistics overview, bootstrap and effect sizes, experiment design.
- Tests: reference equivalence with the original research functions on
  synthetic inputs, and independent checks (brute force, hand-worked
  examples, normal theory, AR(1) dependence).

## [0.2.0] - 2026-12-31

Event-driven simulation and backtesting. Everything in 0.1.0 is unchanged:
indicator values, public names and signatures.

### Added

- `invstid.simulation`: an event-driven engine for bar data with an explicit
  candidate lifecycle (detection, pre-entry validation, pending order, fill,
  open position, exit) and one reconciled `ExecutionRecord` per candidate.
- Fill models: `ImmediateFill` and `RestingLimitFill`, with opening-gap
  policies, favorable and adverse barriers, open and close conditions, an
  admission rule, inclusive or exclusive expiry, and censoring at the end of data.
- Stops and targets (`absolute_stop`, `risk_multiple_target`), horizons
  (`BarCountHorizon`, `DurationSinceFillHorizon`, `BoundaryHorizon`),
  expirations, scheduled invalidation and concurrency policies.
- Two chronology modes: range-based with a caller tie-break, and
  `ExecutionPolicy.ohlc_evidence` with named ambiguity policies (`EXCLUDE`,
  `CONSERVATIVE_STOP`, `CALLER_TIE_BREAK`, `FEASIBLE_LOWER`, `FEASIBLE_UPPER`)
  and opening-gap exit prices.
- R-multiple accounting: `execution_metrics` with a conservative
  sensitivity for unproven fills, and DataFrame exports.
- `SignalStrategy`: a generic adapter for bar-close signals with a stop
  distance, an R-multiple target and a time exit.
- `CostModel` and `apply_costs`: explicit commission and slippage that add net
  columns without changing gross ones.
- `equity_curve`, `drawdown` and `performance_summary`.
- Examples 05 (signal backtest with ambiguity bounds and costs) and 06
  (resting limit orders with a custom `ExecutionSpec`).
- Documentation: simulation overview and architecture, execution contract,
  strategy guide, costs and performance, limitations.
- Tests: the original engine's tests, reference equivalence with the original
  engine on 265 synthetic scenarios, an independent reference simulator for
  `SignalStrategy`, and look-ahead checks.

## [0.1.0] - 2026-12-31

First public release.

### Added

- Seven market-state indicators, with the default parameters published on
  INVSTID.com: Stretch, Cumulative Stretch, ESZS, Vector, Energy (core
  indicator), Crowding and Displacement.
- `add_indicators` to apply several indicators to one frame without column clashes.
- Streaming classes `ESZS` and `Displacement` for bar-by-bar use.
- `Session` calendars for overnight gap normalization, with presets for CME
  equity-index futures and US regular-hours equities.
- `generate_ohlcv` and `SyntheticMarket`: a seeded synthetic OHLCV generator
  with sessions, overnight gaps, fat tails, volatility regimes and tick rounding.
- `compare_to_reference` and `load_reference_csv` for parity checks against
  other implementations or platform exports.
- `invstid.plotting.plot_indicators` for price and indicator panels.
- Documentation for each indicator (formulas, parameters, warm-up,
  interpretation, limitations), architecture, sessions, synthetic data,
  parity checks and validation.
- Test suite: reference equivalence with the original implementations,
  independent calculations, edge cases, synthetic-data properties and
  example runs. CI on Linux, Windows and macOS for Python 3.10–3.13.

[Unreleased]: https://github.com/ricarcon/invstid/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/ricarcon/invstid/compare/v0.5.0...v1.0.0
[0.5.0]: https://github.com/ricarcon/invstid/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/ricarcon/invstid/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/ricarcon/invstid/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/ricarcon/invstid/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/ricarcon/invstid/releases/tag/v0.1.0
