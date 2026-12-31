# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
Changes to published indicator values are treated as breaking changes.

## [Unreleased]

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

[Unreleased]: https://github.com/ricarcon/invstid/compare/v0.4.0...HEAD
[0.4.0]: https://github.com/ricarcon/invstid/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/ricarcon/invstid/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/ricarcon/invstid/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/ricarcon/invstid/releases/tag/v0.1.0
