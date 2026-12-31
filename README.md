# INVSTID

**An open-source toolkit for quantitative market research.**

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
![Python 3.10–3.13](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue.svg)

INVSTID turns OHLCV bars into a small set of well-defined, statistically
normalized measurements of market state: how stretched price is, how fast it
is moving, how one-sided participation has been. Every indicator is
documented down to its formula, tested against independent calculations, and
reproducible on the seeded synthetic data that ships with the package.

The seven indicators are the same ones presented on [INVSTID.com](https://invstid.com),
with the same default parameters. Since v0.2, an event-driven
[simulation engine](docs/simulation/overview.md) backtests ideas on bar data
with explicit, documented execution semantics; since v0.3,
[statistical tools](docs/statistics/overview.md) for dependent data help tell
patterns from noise; since v0.4, a [k-nearest-neighbour state space](docs/statespace/overview.md)
finds historical analogues of a market state and evaluates them out of sample;
since v0.5, [leg-sequence analysis](docs/legs/overview.md), cross-sectional
[terrain and heatmap models](docs/terrain/overview.md) and
[data tooling](docs/data.md) (provider interface, candle building, bar
validation) round out the research workflow. Version 1.0 adds
[parameter search](docs/optimize.md), an
[end-to-end research example](examples/13_research_workflow.py) and
[case studies](docs/case_studies/README.md) on how the components were
validated, and commits to a [stable public API](docs/architecture.md#public-api-and-stability).

**Status:** version 1.0 completes the roadmap. INVSTID is now in maintenance
mode: bug fixes, compatibility updates and documentation corrections.

![Price and the seven INVSTID indicators on synthetic 5-minute bars](docs/images/overview.png)

> **What this is not.** INVSTID is a research toolkit. It is not a trading
> system, a signal service or investment advice, and nothing in this
> repository claims that any indicator predicts returns. The examples use
> synthetic data, which has no predictive structure by construction.

## Indicators

| Indicator | Measures | Key output | Docs |
| --- | --- | --- | --- |
| **Stretch** | How unusually far price is from its trend EMA, normalized for overnight gaps | `stretch_z_adjusted` | [stretch](docs/indicators/stretch.md) |
| **Cumulative Stretch** | Magnitude *and persistence* of sustained extension | `cumulative_stretch` | [cumulative_stretch](docs/indicators/cumulative_stretch.md) |
| **ESZS** | Unusual separation between a fast and a slow EMA | `eszs_z_adjusted` | [eszs](docs/indicators/eszs.md) |
| **Vector** | Direction, speed and acceleration of the trend | `vector_velocity_bps` | [vector](docs/indicators/vector.md) |
| **Energy** | Accumulated balance of buying and selling pressure | `energy_z` | [energy](docs/indicators/energy.md) |
| **Crowding** | How one-sided recent volume has been, as a historical rank | `crowding_percentile` | [crowding](docs/indicators/crowding.md) |
| **Displacement** | Size of the current directional run relative to recent runs | `displacement_z_signed` | [displacement](docs/indicators/displacement.md) |

Five supplementary indicators, added in v0.5, follow the same conventions.
`add_indicators()` adds them only when named, so its default output is
unchanged.

| Indicator | Measures | Key output | Docs |
| --- | --- | --- | --- |
| **ATR** | Typical bar range including gaps (Wilder) | `atr` | [atr](docs/indicators/atr.md) |
| **SESO** | How unusual the slope of the trend EMA is | `seso_z` | [seso](docs/indicators/seso.md) |
| **DailyZ** | How unusual today's move so far is, against recent daily moves | `dailyz_z` | [dailyz](docs/indicators/dailyz.md) |
| **Session VWAP** | Session VWAP, z-score of the distance from it, bands and slopes | `vwap`, `vwap_stretch_z` | [vwap](docs/indicators/vwap.md) |
| **Impulse** | Candle body size against recent bodies of the same colour at the same time of day | `impulse_body_stress` | [impulse](docs/indicators/impulse.md) |

## Installation

Python 3.10 or later. The core needs only NumPy and pandas; plotting needs matplotlib
(`viz` extra), and the optional scikit-learn search backend needs the `ml` extra.

```bash
pip install "invstid[viz] @ git+https://github.com/ricarcon/invstid.git@v1.0.0"
```

For development:

```bash
git clone https://github.com/ricarcon/invstid.git
cd invstid
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest
```

## Quick start

```python
import invstid

bars = invstid.generate_ohlcv(3_000, seed=42)  # seeded synthetic 5-minute bars
frame = invstid.add_indicators(bars)  # all seven indicators, default parameters

frame[["timestamp_utc", "close", "stretch_z_adjusted", "vector_velocity_bps", "crowding_percentile"]].tail()
```

Your own data needs a `timestamp_utc` column plus the price and volume
columns each indicator uses (`open`, `high`, `low`, `close`, `volume`).
Each indicator can also be used on its own, with its own configuration:

```python
from invstid import StretchConfig, US_EQUITY_RTH, add_stretch_features, add_vector_features

stretch = add_stretch_features(bars, StretchConfig(window_size=50, session=US_EQUITY_RTH))
vector = add_vector_features(bars)
```

ESZS and Displacement also have streaming classes for bar-by-bar use:

```python
eszs = invstid.ESZS()
for bar in bars.itertuples():
    z = eszs.update(bar.timestamp_utc, bar.open, bar.close)  # None during warm-up
```

Plot price and any set of indicators:

```python
from invstid.plotting import plot_indicators

fig = plot_indicators(frame.tail(300), ["stretch", "vector", "crowding"])
fig.savefig("indicators.png", dpi=130)
```

## Simulation

`invstid.simulation` turns candidate trades into fills, exits and R-multiple
accounting, with every assumption explicit: when an order is active, what
counts as a fill, which exit came first when a bar touches both, and what
happens when the data ends. Every candidate is accounted for, filled or not.

```python
import invstid
from invstid.simulation import SignalStrategy, execution_metrics


def momentum(bars):
    return (bars["close"] - bars["close"].shift(50)).fillna(0)


bars = invstid.generate_ohlcv(5_000, seed=1)
result = SignalStrategy("momentum", momentum, stop_distance=8.0, target_r=2.0, hold_bars=24).run(bars)
print(execution_metrics(result.executions)["net_r"])
```

The engine supports immediate and resting limit fills, pending-order barriers
and expiry, absolute and R-multiple stops and targets, bar-count, duration and
boundary horizons, concurrency limits, and named policies for bars whose
order of events cannot be known. Costs and performance summaries are
separate, explicit steps. See the [overview](docs/simulation/overview.md),
the [execution contract](docs/simulation/execution_contract.md) and the
[limitations](docs/simulation/overview.md#limitations).

## Statistics

`invstid.stats` is built for time-ordered, dependent data: forward returns
and excursions, conditional tables, threshold transitions and excursions,
block and stationary bootstrap intervals, effect sizes, chronological splits
with gaps, and reproducibility records.

```python
import invstid
from invstid import stats

bars = invstid.add_indicators(invstid.generate_ohlcv(20_000, seed=1), ["stretch"])
profile = stats.profile_indicator(bars, "stretch_z_adjusted", horizons=(1, 12), bootstrap=True, seed=1)
print(profile.summary())
```

See the [statistics overview](docs/statistics/overview.md),
[bootstrap and effect sizes](docs/statistics/bootstrap_and_effect_sizes.md) and
[experiment design](docs/statistics/experiment_design.md). The case studies use
synthetic data and make no predictive claims.

## State space

`invstid.statespace` treats each bar's indicator values as a point in a
standardized state space and finds its nearest historical analogues:
inverse-distance-weighted label probabilities, entropy-based confidence,
outcome distributions, exclusion windows against self-matches, a
missing-value-tolerant mode, and out-of-sample evaluation against base rates.

```python
import invstid
from invstid import stats
from invstid.statespace import StateSpace

bars = invstid.add_indicators(invstid.generate_ohlcv(20_000, seed=1), ["stretch", "eszs", "vector"])
frame = stats.add_forward_outcomes(bars, 6, threshold=0.0005)
features = ["stretch_z_adjusted", "eszs_z_adjusted", "vector_velocity_bps"]

space = StateSpace.fit(frame, features, label="forward_label_6", outcomes=["forward_return_6"])
pos = 15_000
hood = space.query(frame.loc[pos, features], exclude_position=pos, exclude_window=6)
print(hood.metrics["prob_up"], hood.metrics["confidence"])
print(hood.neighbors.head())
```

See the [state-space overview](docs/statespace/overview.md).

## Leg sequences, terrain and data tooling

`invstid.legs` splits prices into alternating ZigZag legs, records what the
next leg did (did it undo the whole leg, how large and how long was it), and
estimates those outcomes from similar past legs: a base rate, buckets, or
nearest neighbours. `invstid.terrain` measures where each instrument of a
universe sits in its own recent distribution and assembles treemap heatmap
nodes. `invstid.data` defines a `BarProvider` interface for your own data
source, builds epoch-aligned candles from trades, and validates and
aggregates bars.

```python
import invstid
from invstid.legs import UnconditionalLegPredictor, next_leg_outcomes, zigzag_legs
from invstid.terrain import TerrainConfig, terrain_snapshot

bars = invstid.add_atr_features(invstid.generate_ohlcv(20_000, seed=3))
legs = zigzag_legs(bars, 0.004, scale="atr")
outcomes = next_leg_outcomes(legs).dropna(subset=["reversal", "magnitude_normalized"])
print(UnconditionalLegPredictor.fit(outcomes).predict().reversal_probability)

closes = {f"SYN{i}": invstid.generate_ohlcv(600, seed=i)["close"] for i in range(5)}
print(terrain_snapshot(closes, TerrainConfig(window=200)).peaks)
```

See [leg sequences](docs/legs/overview.md), [terrain and heatmap](docs/terrain/overview.md)
and [data tooling](docs/data.md). Which parts of the original research system
are and are not published is recorded in the [scope assessment](docs/scope_assessment.md).

## Research workflow and parameter search

`invstid.optimize` searches a parameter space for the values that maximize
an objective you supply, by grid, genetic algorithm or simulated annealing,
and records every evaluation. A search's best score is optimistic, so
search on training data and judge the result on data the search never saw:

```python
from invstid.optimize import grid_search

search = grid_search(lambda p: -((p["window"] - 40) ** 2), {"window": [20, 40, 60]})
search.best_params, search.evaluations  # {'window': 40} and every evaluated point
```

[`examples/13_research_workflow.py`](examples/13_research_workflow.py) runs
one reproducible study through the whole toolkit: synthetic data and an
experiment record, indicators, a chronological split, a bootstrap profile
with effect sizes, an out-of-sample state-space evaluation, a grid search of
a deliberately simple rule on the training part, and a held-out simulation
with costs. On random-walk data the training "edge" does not survive, which
is the point. See [parameter search](docs/optimize.md) and the
[case studies](docs/case_studies/README.md).

## Examples

| Script | Shows |
| --- | --- |
| [`examples/01_quickstart.py`](examples/01_quickstart.py) | Generate data, add all indicators, summarize |
| [`examples/02_plot_indicators.py`](examples/02_plot_indicators.py) | Price and indicator panels saved as PNG |
| [`examples/03_parity_check.py`](examples/03_parity_check.py) | Compare against a reference implementation or platform export |
| [`examples/04_sessions_and_streaming.py`](examples/04_sessions_and_streaming.py) | Session configuration for gap normalization; streaming use |
| [`examples/05_signal_strategy_backtest.py`](examples/05_signal_strategy_backtest.py) | A bar-close signal through `SignalStrategy`; ambiguity bounds, costs, performance summary |
| [`examples/06_resting_limit_orders.py`](examples/06_resting_limit_orders.py) | A custom `ExecutionSpec` with resting limits, barriers, expiry and full disposition accounting |
| [`examples/07_indicator_profile.py`](examples/07_indicator_profile.py) | Profile an indicator on training data, then test the most striking pattern out of sample |
| [`examples/08_bootstrap_and_effect_sizes.py`](examples/08_bootstrap_and_effect_sizes.py) | Interval coverage of iid and block bootstraps on dependent data; effect sizes |
| [`examples/09_state_space_analogues.py`](examples/09_state_space_analogues.py) | Nearest historical analogues of a state; out-of-sample evaluation against base rates |
| [`examples/10_leg_sequences.py`](examples/10_leg_sequences.py) | ZigZag legs, next-leg outcomes and a walk-forward comparison of leg predictors; a construction effect to beware of |
| [`examples/11_terrain_and_heatmap.py`](examples/11_terrain_and_heatmap.py) | Terrain of a synthetic universe; aligned z-scores; treemap heatmap nodes |
| [`examples/12_candles_from_trades.py`](examples/12_candles_from_trades.py) | Candles from a trade stream; validation, aggregation and a streaming provider |
| [`examples/13_research_workflow.py`](examples/13_research_workflow.py) | One study end to end: data, indicators, statistics, analogues, a searched rule, simulation, held-out evaluation |
| [`examples/case_studies/`](examples/case_studies/) | The synthetic halves of the three [case studies](docs/case_studies/README.md) |

```bash
python examples/01_quickstart.py
```

## Engineering and validation

- **Exact definitions.** Each indicator page states its formulas, parameters,
  warm-up length, missing-value behaviour and limitations.
- **Equivalence with the original implementations.** The indicators were
  extracted from the research codebase where they were developed. Reference
  outputs recorded from those original implementations on synthetic data are
  reproduced to within 4×10⁻¹⁴ (most columns exactly), including warm-up and
  labels. The simulation engine reproduces the original engine's records
  exactly on 265 synthetic execution scenarios, and the statistics extracted
  with them, like the state-space search, the terrain, heatmap, candle and
  leg-prediction code of v0.5 and the optimizers of v1.0, reproduce the
  original research functions; see [Validation](docs/validation.md).
- **Differential testing.** `SignalStrategy` is compared event by event with
  an independent plain-Python simulator; the
  [simulation case study](docs/case_studies/simulation_validation.md)
  describes the method and a defect it found.
- **Independent calculations.** Tests recompute the indicators with plain
  Python loops and the `statistics` module, and check hand-worked examples.
- **Reproducible data.** [Synthetic data](docs/synthetic_data.md) with
  sessions, overnight gaps, fat tails, volatility regimes and tick rounding,
  seeded for exact repeatability.
- **Parity tooling.** [`compare_to_reference`](docs/parity.md) quantifies
  agreement with another implementation or a charting-platform export, and
  reports warm-up and missing-row differences rather than hiding them.
- **Release validation.** Linting, the full test suite (including example
  runs) against current and minimum supported NumPy and pandas, the optional
  scikit-learn backend, and a wheel build installed in a clean environment,
  run locally by the maintainer before every merge and release. See
  [validation](docs/validation.md) for the platforms each release was
  tested on.

See the [architecture overview](docs/architecture.md) for how the package is organized.

## Documentation

- [Architecture](docs/architecture.md)
- Indicators: [Stretch](docs/indicators/stretch.md) · [Cumulative Stretch](docs/indicators/cumulative_stretch.md) · [ESZS](docs/indicators/eszs.md) · [Vector](docs/indicators/vector.md) · [Energy](docs/indicators/energy.md) · [Crowding](docs/indicators/crowding.md) · [Displacement](docs/indicators/displacement.md)
- Supplementary indicators: [ATR](docs/indicators/atr.md) · [SESO](docs/indicators/seso.md) · [DailyZ](docs/indicators/dailyz.md) · [Session VWAP](docs/indicators/vwap.md) · [Impulse](docs/indicators/impulse.md)
- [Sessions and gap normalization](docs/sessions.md)
- [Synthetic data](docs/synthetic_data.md)
- [Parity checks](docs/parity.md)
- [State space](docs/statespace/overview.md)
- [Leg sequences](docs/legs/overview.md) · [Terrain and heatmap](docs/terrain/overview.md) · [Data tooling](docs/data.md)
- [Parameter search](docs/optimize.md)
- Case studies: [Indicator validation and platform parity](docs/case_studies/indicator_validation.md) · [Statistical profiling](docs/case_studies/indicator_profiling.md) · [Simulation validation](docs/case_studies/simulation_validation.md)
- Statistics: [Overview](docs/statistics/overview.md) · [Bootstrap and effect sizes](docs/statistics/bootstrap_and_effect_sizes.md) · [Experiment design](docs/statistics/experiment_design.md)
- Simulation: [Overview](docs/simulation/overview.md) · [Execution contract](docs/simulation/execution_contract.md) · [Writing strategies](docs/simulation/strategies.md) · [Costs and performance](docs/simulation/costs_and_performance.md)
- [Validation and testing](docs/validation.md)
- [Scope assessment](docs/scope_assessment.md)
- [Roadmap](docs/roadmap.md)

## Roadmap

v0.1 provided indicators, data and validation tooling, v0.2 the simulation
and backtesting engine, v0.3 the statistics toolkit, v0.4 KNN state-space
analysis, v0.5 leg sequences, terrain models and data tooling, and v1.0
parameter search, the integrated workflow, case studies and a stable API.
The roadmap is complete; the project is in maintenance mode. See the
[roadmap](docs/roadmap.md).

## Contributing

Issues and pull requests are welcome. Please read [CONTRIBUTING.md](CONTRIBUTING.md)
and the [Code of Conduct](CODE_OF_CONDUCT.md). Report security issues as
described in [SECURITY.md](SECURITY.md).

## Citation

If INVSTID supports your research, please cite it using [CITATION.cff](CITATION.cff)
(GitHub shows a "Cite this repository" button).

## License and author

Apache License 2.0; see [LICENSE](LICENSE) and [NOTICE](NOTICE).

Designed and maintained by **Rick Contreras** ([rcontre.dev](https://rcontre.dev)).
The indicators are presented with interactive charts at [INVSTID.com](https://invstid.com).
