# Roadmap

INVSTID grows in small, independently useful releases. Each release keeps
the conventions of v0.1: documented definitions, synthetic-data examples, and
tests that stand on their own.

| Version | Theme | Scope |
| --- | --- | --- |
| **v0.1.0** | Indicators | The seven INVSTID indicators, sessions, synthetic data, parity comparator, plotting |
| v0.2.0 | Simulation | An event-driven backtesting engine with explicit, documented execution semantics: fills, stops and targets, expiry, same-bar ambiguity policies, R-multiple accounting |
| v0.3.0 | Statistics | Research-analysis tools: block bootstrap for dependent data, effect sizes, conditional forward-outcome profiling |
| v0.4.0 | State space | K-nearest-neighbour state-space analysis: find historically similar market states and summarize their outcomes |
| v1.0.0 | Platform | The above integrated into a coherent research workflow with stable APIs |

Plans may change as the project evolves; the [CHANGELOG](../CHANGELOG.md)
records what actually shipped.

Out of scope for every release: trading strategies, signals or
recommendations, broker integrations, and redistribution of market data.
