# Scope assessment

INVSTID was extracted from a larger private research system. This page
records which parts of that system have been published, which have not, and
why, as of version 0.5.0. It is updated with each release.

## Published

| Area | Release | Notes |
| --- | --- | --- |
| Seven core indicators, sessions, synthetic data, parity comparator, plotting | 0.1.0 | |
| Event-driven simulation engine | 0.2.0 | Generic execution semantics only |
| Research statistics | 0.3.0 | Quantiles, forward outcomes, conditional analysis, bootstrap, effect sizes, experiment tools |
| K-nearest-neighbour state space | 0.4.0 | Optional scikit-learn backend |
| ATR, SESO, DailyZ, Session VWAP, Impulse | 0.5.0 | Supplementary indicators; authorship established (Impulse confirmed by the owner) |
| Data-provider interface, candle building, bar validation and aggregation | 0.5.0 | Interface and reference implementations only |
| Terrain and heatmap models | 0.5.0 | User-supplied universe |
| Generic leg-sequence prediction | 0.5.0 | Outcome definitions and base-rate methods; generic ZigZag legs |

Every published calculation reproduces the original implementation on
synthetic data, or is new and tested independently; see
[validation](validation.md).

## Not published

| Component | Decision | Reason |
| --- | --- | --- |
| Trading strategies, setups, setup metrics, signal discovery and cross-setup studies | Kept private | Proprietary trading research |
| Strategy-specific settings, optimized parameters and research results | Kept private | Proprietary; not generally valid |
| Trained models and cached state spaces | Kept private | Proprietary outputs that also depend on market data |
| Execution rules, execution services and live, shadow and replay runtimes | Kept private | Execution layer; out of scope for a research toolkit |
| The original leg model, its features and its execution rules | Kept private | Publication rights not established; excluded by the owner. `invstid.legs` uses generic ZigZag legs instead |
| Research-specific classification rules built on the terrain | Kept private | Research-specific rules |
| Broker and market-data vendor clients | Not published | Third-party APIs and credentials; `BarProvider` is the extension point |
| Instrument universes and constituent lists, static and cached market data | Not published | Not ours to redistribute; examples use synthetic data |
| The original web service (API server, engine loop, caching, scheduling and administrative endpoints) | Not published | An application, not a library. Its state-space calculations are covered by `invstid.statespace` |
| CEDO indicator | Not published separately | Same construction as Stretch (EMA distance z-score with gap normalization); it differs only in defaults and EMA seeding. Can be added as a Stretch preset if wanted |
| Parameter optimizers (grid, genetic algorithm, simulated annealing) | Deferred | Generic, but they invite overfitting without the validation guidance of a later release; to be reviewed |
| Other application services | Deferred | Application-specific; not reviewed in detail |
| One-off analysis scripts and TradingView parity tooling | Not published | Ad hoc research scripts; their reusable parts are covered by `invstid.stats` and `invstid.parity` |
| Internal research infrastructure (paths, data tools, preservation) | Not published | Internal to the private system |

## Principles

- Publish methods, not results: definitions, estimators and tools, never
  research findings, fitted parameters or performance claims.
- Publish only what can be validated on synthetic data.
- Publish only code whose authorship and publication rights are established.
- Prefer a small, generic interface (such as `BarProvider`) to a published
  integration with a third-party service.
