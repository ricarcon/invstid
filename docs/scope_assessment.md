# Scope assessment

INVSTID was extracted from a larger private research system. This page
records which parts of that system have been published, which have not, and
why. It is the **final disposition as of version 1.0.0**: the extraction is
complete, and no further components are planned for publication.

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
| Parameter optimizers (grid search, genetic algorithm, simulated annealing) | 1.0.0 | Generic search over a user-supplied objective, published with walk-forward guidance; strategy-specific search spaces excluded |
| Validation and profiling methodology | 1.0.0 | [Case studies](case_studies/README.md): methods and indicator-only findings, with synthetic reproductions; no strategy results |

Every published calculation reproduces the original implementation on
synthetic data, or is new and tested independently; see
[validation](validation.md).

## Not published

| Component | Decision | Reason |
| --- | --- | --- |
| Trading strategies, setups, setup metrics, signal discovery and cross-setup studies | Kept private | Proprietary trading research |
| Strategy-specific settings, optimized parameters, search spaces and research results | Kept private | Proprietary; not generally valid |
| Performance results of any strategy | Kept private | Proprietary, and mostly in-sample; publishing them would imply claims the toolkit does not make |
| Trained models and cached state spaces | Kept private | Proprietary outputs that also depend on market data |
| Execution rules, execution services and live, shadow and replay runtimes | Kept private | Execution layer; out of scope for a research toolkit. The runtime embeds strategy logic, so an architecture write-up was not published either |
| The original leg model and indicator, their features and execution rules | Kept private | Publication rights not established; excluded by the owner. `invstid.legs` uses generic ZigZag legs instead |
| Profiling studies built on the original leg model or on strategy setups | Kept private | Depend on excluded components |
| Research-specific classification rules built on the terrain | Kept private | Research-specific rules |
| Strategy-specific simulation parity harnesses and their outputs | Kept private | Embed strategy logic; the method is described in a [case study](case_studies/simulation_validation.md) |
| Broker and market-data vendor clients, historical-data collectors | Not published | Third-party APIs and credentials; `BarProvider` is the extension point |
| Instrument universes and constituent lists, static and cached market data, platform exports | Not published | Not ours to redistribute; examples use synthetic data |
| The original web service (API server, engine loop, caching, scheduling, administrative endpoints) | Not published | An application, not a library. Its state-space calculations are covered by `invstid.statespace` |
| Other application features (an ETF index view, cumulative-volume-delta views) | Not published | Application views tied to live data feeds; the reusable calculations are covered by Crowding, `invstid.terrain` and `invstid.data` |
| CEDO indicator | Not published | Obsolete: the same construction as Stretch (EMA distance z-score with gap normalization), differing only in defaults and EMA seeding |
| Pine Script sources | Not published here | The indicators' definitions are documented in full; the Pine versions are not part of this Python package |
| One-off analysis scripts, legacy tools and TradingView parity scripts | Not published | Ad hoc research scripts, mostly obsolete; their reusable parts are covered by `invstid.stats`, `invstid.parity` and the case studies |
| Internal documentation (behaviour ledger, research notes) and research infrastructure (paths, data tools, preservation) | Not published | Internal to the private system, and they reference strategies |

## Principles

- Publish methods, not results: definitions, estimators and tools, never
  research findings about strategies, fitted parameters or performance
  claims. Indicator-only findings and validation results are published with
  their provenance and kept apart from synthetic illustrations.
- Publish only what can be validated on synthetic data.
- Publish only code whose authorship and publication rights are established.
- Prefer a small, generic interface (such as `BarProvider`) to a published
  integration with a third-party service.
- Do not build new research capabilities in the name of extraction.
