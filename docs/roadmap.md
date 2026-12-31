# Roadmap

INVSTID grew in small, independently useful releases. Each release kept
the conventions of v0.1: documented definitions, synthetic-data examples, and
tests that stand on their own. **The roadmap is complete.** Since v1.0.0 the
project is in maintenance mode: bug fixes, compatibility with new Python,
NumPy and pandas versions, and documentation corrections.

| Version | Theme | Scope |
| --- | --- | --- |
| v0.1.0 | Indicators | The seven INVSTID indicators, sessions, synthetic data, parity comparator, plotting |
| v0.2.0 | Simulation | An event-driven backtesting engine with explicit, documented execution semantics: fills, stops and targets, expiry, same-bar ambiguity policies, R-multiple accounting, explicit costs and performance summaries |
| v0.3.0 | Statistics | Research-analysis tools: block bootstrap for dependent data, effect sizes, distribution, forward-outcome and conditional analysis, experiment reproducibility, indicator profiling |
| v0.4.0 | State space | K-nearest-neighbour state-space analysis: find historically similar market states, summarize their outcomes and evaluate them out of sample |
| v0.5.0 | Advanced | Generic leg-sequence prediction, cross-sectional terrain and heatmap models, a data-provider interface, candle building, bar validation and aggregation, and five supplementary indicators (ATR, SESO, DailyZ, Session VWAP, Impulse). What remains unpublished, and why, is in the [scope assessment](scope_assessment.md) |
| **v1.0.0** | Platform | Parameter search (`invstid.optimize`), an end-to-end research workflow example, three case studies on validation and profiling methodology, a stable public API, and the final [scope assessment](scope_assessment.md) |

The [CHANGELOG](../CHANGELOG.md) records what actually shipped.

Out of scope for every release: trading strategies, signals or
recommendations, broker integrations, and redistribution of market data.
