# Writing strategies

There are two ways to describe a strategy to the engine:

1. **`SignalStrategy`**: for a signal evaluated at bar closes, entered at that
   close, with a stop distance, an R-multiple target and a time exit.
2. **A custom `ExecutionSpec`**: for anything else, such as resting limit
   orders, barriers, expiry, pre-entry checks, multiple data resolutions or
   custom horizons.

Both run through the same `run()` function and produce the same records.

## SignalStrategy

```python
from invstid.simulation import SignalStrategy


def crossover(bars):
    fast = bars["close"].ewm(span=20, adjust=False).mean()
    slow = bars["close"].ewm(span=80, adjust=False).mean()
    return (fast - slow).where(bars.index >= 80, 0)


def range_stop(bars):
    return 1.5 * (bars["high"] - bars["low"]).rolling(14).mean()


strategy = SignalStrategy("ema_cross", crossover, stop_distance=range_stop, target_r=1.0, hold_bars=48)
result = strategy.run(bars)
```

| Parameter | Meaning |
| --- | --- |
| `signal(bars)` | Series aligned with `bars`: positive to go long at that bar's close, negative to go short, 0 or NaN for nothing. Only the sign is used. |
| `stop_distance` | Positive number, or `stop_distance(bars)` returning a per-bar Series in price points. Bars with a missing or non-positive distance produce no candidate. |
| `target_r` | Target distance as a multiple of the initial risk (default 2.0). |
| `hold_bars` | Time exit at the close of the bar `hold_bars` after the signal bar (default 12). |
| `bar_minutes` | Bar duration; inferred from the median timestamp spacing if omitted. |
| `one_position_at_a_time` | Block new candidates while one is open (default `True`). |
| `edge_triggered` | Enter only when the signal changes to a non-zero value (default `True`); otherwise on every non-zero bar. |
| `execution_policy` | Default: evidence chronology, `CONSERVATIVE_STOP` for unorderable bars, opening-gap exits at the open. |

**Timing.** A signal on bar *i* is known at that bar's close. The candidate is
detected at the close, fills at the close price (`FillType.AT_TIME`), and is
managed from bar *i + 1*. Stop and target are measured from the fill:
`stop = fill − sign × distance`, `target = fill + sign × target_r × distance`.
A signal on the final bar is ignored, because nothing follows to manage it.

**Look-ahead is your responsibility.** The engine cannot know how your signal
was computed. Use only information available at each bar's close: rolling
windows and `shift(1)` are fine, centred windows and `shift(-1)` are not. The
test suite checks that changing future bars never changes past entries of the
example signals; you can apply the same check to your own.

`strategy.to_spec(prepared_bars)` returns the generated `ExecutionSpec`, a
good starting point for customization.

## Custom ExecutionSpec

`ExecutionSpec` names each decision the engine needs. Every field is a
callable or a policy object:

| Field | Role |
| --- | --- |
| `eligibility(signal_data)` | Returns the list of `CandidateEvent`s (ID, detection time and index, direction, metadata). |
| `reference_values(candidate, signal_data)` | Dictionary frozen at detection: entry levels, stops, expiry times. |
| `pre_entry_windows` | `PreEntryWindow`s checked between detection and activation. |
| `fill_model` | `ImmediateFill(time_fn, price_fn)` or `RestingLimitFill(...)`. |
| `stop_rule`, `target_rule` | `(fill_price, reference) -> price`; helpers `absolute_stop`, `risk_multiple_target`. |
| `horizon_policy` | `BarCountHorizon`, `DurationSinceFillHorizon` or `BoundaryHorizon`. |
| `expiration_policy` | `DurationExpiration` or `ReferenceExpiration` for pending orders. |
| `concurrency_policy` | `NoConcurrencyLimit` or `OneAtATimePerFamily`. |
| `execution_policy` | `ExecutionPolicy()` (range mode) or `ExecutionPolicy.ohlc_evidence(...)`. |
| `planned_geometry` | Optional planned entry, stop and target captured before the pending scan. |

[`examples/06_resting_limit_orders.py`](../../examples/06_resting_limit_orders.py)
builds a breakout-pullback spec: a limit order rests half a bar-range behind a
breakout close, is cancelled by a favorable "runaway" barrier, expires after
an hour (`ReferenceExpiration`), uses a stop frozen at detection with a 2R
target, and closes after at most four hours. Its output lists the
disposition of every candidate, including expired, cancelled and censored
orders.

```python
spec = ExecutionSpec(
    name="breakout_pullback",
    family_id="breakout_pullback",
    exit_timestamp_offset_minutes=5,
    eligibility=breakout_candidates,
    reference_values=reference_values,
    pre_entry_windows=[],
    fill_model=RestingLimitFill(
        gap_policy=GapFillPolicy.LIMIT_PRICE,
        barriers=(PendingBarrier("runaway", lambda c, r: r.values["runaway_level"], BarrierSide.FAVORABLE),),
        end_policy=PendingEndPolicy.REQUIRE_BOUNDARY,
        management_bar_minutes=5,
    ),
    stop_rule=absolute_stop("planned_stop"),
    target_rule=risk_multiple_target(absolute_stop("planned_stop"), 2.0),
    horizon_policy=DurationSinceFillHorizon(minutes=240, data_end_time=bars["timestamp_utc"].iloc[-1]),
    expiration_policy=ReferenceExpiration("expiry"),
    concurrency_policy=OneAtATimePerFamily("breakout_pullback"),
    execution_policy=ExecutionPolicy.ohlc_evidence(
        gap_exit_price=ExitPricePolicy.OPEN, ambiguity=AmbiguityPolicy.EXCLUDE
    ),
)
result = run(bars, bars, spec, tie_break=lambda stop, target: None)
```

## Choosing an execution policy

| Policy | Use it when |
| --- | --- |
| `ExecutionPolicy()` (range mode) | You supply an explicit `tie_break` and want the simplest bar-range semantics. |
| `ohlc_evidence(ambiguity=EXCLUDE)` | You want only outcomes the bars prove; unorderable fills stay unresolved and are reported. |
| `ohlc_evidence(ambiguity=CONSERVATIVE_STOP)` | You want every fill resolved, booking unorderable bars as stops. |
| `FEASIBLE_LOWER` and `FEASIBLE_UPPER` | Run both to bound how much same-bar ambiguity could move the result. |

Example 05 prints the feasible lower and upper bounds next to the default
result. If the range between them is wide relative to the result, the
result depends on bar ordering that the data cannot show, and a finer
management resolution is needed.

## Reading results

`run()` returns a `RunResult` with `executions` (one `ExecutionRecord` per
candidate) and `trades` (one `TradeRecord` per resolved trade).

- `execution_records_to_dataframe(result.executions)` gives one row per
  candidate, with status, fill, geometry, exit, points, R and ambiguity
  provenance.
- `execution_metrics(result.executions, conservative_unresolved=True)` gives
  the reconciled counts and R statistics, with and without a −1R assumption
  for unproven fills.
- `trades_to_dataframe(result.trades)` lists completed trades.

See [costs and performance](costs_and_performance.md) for what to do next.
