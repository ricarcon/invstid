# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
Changes to published indicator values are treated as breaking changes.

## [Unreleased]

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

[Unreleased]: https://github.com/ricarcon/invstid/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/ricarcon/invstid/releases/tag/v0.1.0
