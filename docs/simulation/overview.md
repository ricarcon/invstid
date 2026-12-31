# Simulation: overview and architecture

`invstid.simulation` is an event-driven backtesting engine for bar data. Its
purpose is to make every execution assumption explicit: when an order becomes
active, what counts as a fill, which of two exits touched in the same bar came
first, what happens when the data runs out, and how each candidate trade is
accounted for, filled or not.

It is a research tool. It contains no trading strategy, signal or parameter
set; the two strategies in the examples are textbook demonstrations run on
synthetic data.

- [Execution contract](execution_contract.md): the exact semantics.
- [Writing strategies](strategies.md): `SignalStrategy` and custom `ExecutionSpec`s.
- [Costs and performance](costs_and_performance.md): explicit costs, equity curves and summaries.

## Quick start

```python
import invstid
from invstid.simulation import SignalStrategy, execution_metrics


def momentum(bars):
    return (bars["close"] - bars["close"].shift(50)).fillna(0)


bars = invstid.generate_ohlcv(5_000, seed=1)
strategy = SignalStrategy("momentum", momentum, stop_distance=8.0, target_r=2.0, hold_bars=24)
result = strategy.run(bars)
print(execution_metrics(result.executions)["net_r"])
```

## Lifecycle

Every candidate moves through the same states. The runner records where it
stopped and why.

```
DETECTED ──► PRE_ENTRY_VALIDATION ──► PENDING ──► FILLED ──► OPEN ──► CLOSED
   │                  │                   │           │          │
   │                  │                   │           │          └─ stop / target / invalidation /
   │                  │                   │           │             horizon / end of data
   │                  │                   │           └─ invalid geometry, ambiguous fill bar
   │                  │                   └─ expired, cancelled, invalidated, ambiguous,
   │                  │                      censored, rejected by the admission rule
   │                  └─ invalidated by a pre-entry window
   └─ blocked by the concurrency policy
```

## Components

```
src/invstid/simulation/
├── spec.py            ExecutionSpec, CandidateEvent, ReferenceFrame, policies and enums
├── runner.py          run(): the only lifecycle walker; RunResult
├── reference.py       Values frozen at detection (ReferenceFrame)
├── pre_entry.py       PreEntryWindow checks between detection and activation
├── fills.py           ImmediateFill and RestingLimitFill (barriers, conditions, admission, expiry)
├── expiration.py      DurationExpiration, ReferenceExpiration
├── stops_targets.py   absolute_stop, risk_multiple_target, geometry validation
├── chronology.py      Bar-level exit resolution in range and evidence modes
├── horizon.py         BarCountHorizon, DurationSinceFillHorizon, BoundaryHorizon
├── invalidation.py    Scheduled in-trade invalidation
├── timeslice.py       Time-window helpers over management data
├── accounting.py      ExecutionRecord, TradeRecord, execution_metrics, DataFrame export
├── strategy.py        SignalStrategy: a bar-close signal adapter
├── costs.py           CostModel, apply_costs
└── performance.py     equity_curve, drawdown, performance_summary
```

**The engine is strategy-agnostic.** A strategy is an `ExecutionSpec`: a set
of callables and policy objects that say which bars produce candidates, which
values to freeze at detection, how an order fills, where the stop and target
are, when the position must close, and how many positions may be open. The
runner never computes an indicator or decides a direction.

**Two data streams.** `run(signal_data, management_data, spec, tie_break)`
takes the bars that produce candidates and the bars used to manage orders and
positions. They may be the same frame or different resolutions (for example
hourly signals managed on five-minute bars).

**Frozen references.** Values a strategy needs later (entry level, stop,
expiry) are captured once at detection in a `ReferenceFrame`. Later bars
cannot change them, which rules out a common class of look-ahead errors.

**Explicit chronology.** OHLC bars do not say in which order the high and low
occurred. The default range-based mode resolves same-bar conflicts through the
caller's `tie_break`. The `ohlc_evidence` mode accepts only orderings the bar
proves, and applies a named `AmbiguityPolicy` to the rest.

**Reconciliation.** Every candidate yields one `ExecutionRecord`, so the
candidate count always equals the sum of dispositions. Unresolved fills are
counted, not dropped.

## Validation

The engine was extracted from a private research codebase. Its tests were
ported with it, and a reference-equivalence test replays 265 synthetic
scenarios (19,155 candidate records covering every disposition and exit
reason) against fixtures produced by the original implementation. See
[validation](../validation.md).

## Limitations

- **Bars only.** There is no tick, quote or order-book simulation. Intrabar
  paths are unknown; the evidence mode assumes only that prices are
  continuous within a bar.
- **No market impact or queue position.** A limit order fills when price
  touches it (within `touch_epsilon`), regardless of size or queue.
- **No portfolio layer.** Positions are measured in price points and R
  multiples of one unit. There is no position sizing, capital, margin or
  multi-instrument netting; concurrency rules only block candidates.
- **No implicit costs.** The engine applies no fees, slippage or rounding.
  Use `apply_costs` explicitly.
- **Single run.** Metrics describe one configuration. Comparing many
  configurations on the same data invites selection bias; the engine does
  nothing to correct for it.
- **Synthetic examples prove nothing about markets.** Results on random-walk
  data illustrate the API and its accounting, nothing more.
