# Case study: simulation engine design and execution-contract validation

How the simulation engine was designed so that its results can be checked,
and how they were checked: by running it against independent
implementations and comparing them event by event before comparing any
totals.

This page has two kinds of content, kept apart:

- **Established findings** come from the original research, where the
  engine replaced earlier, strategy-specific simulators. Those simulators and
  their results are private; only the method and the defects it found are
  reported here, without strategy names or performance figures.
- **Illustrative results** are generated here, on synthetic data, by
  [`examples/case_studies/simulation_validation.py`](../../examples/case_studies/simulation_validation.py).
  They show the method and can be rerun by anyone. Their R totals compare
  implementations; on random-walk data they say nothing about performance.

## Design for checkability

The [execution contract](../simulation/execution_contract.md) defines the
engine's behaviour in writing, so that two implementations can be compared
against a third thing rather than against each other. Its main choices:

- **One lifecycle for every candidate**: detected, eligible, pending, filled,
  resolved, or a named disposition saying why not (blocked by concurrency,
  invalidated before entry, expired, unresolved). Nothing disappears from
  the accounting; `execution_metrics` reconciles every count.
- **Explicit policies instead of hidden defaults**: chronology (what a bar's
  OHLC can prove about order), ambiguity (bars that reach both stop and
  target), gap exits, fill models, horizons, expiry and concurrency are
  separate, named objects recorded in each execution record's `policy_ids`.
- **Bounds instead of guesses**: when OHLC data cannot order two events,
  the feasible-branch policies report the lowest and highest outcomes
  consistent with the bars.
- **Costs applied after simulation**: gross results are never modified;
  `apply_costs` adds net columns.

## Method

1. **Choose an oracle.** Use an implementation written independently of
   the engine: an earlier simulator, or a plain loop written from the
   contract. Run it unmodified.
2. **Compare event identity first.** The set of events in the oracle must
   equal the set in the engine, in both directions, before any field is
   compared. This includes the events that never trade, such as those
   invalidated before entry.
3. **Then compare per-event fields.** Discrete fields (times, exit reasons,
   flags, counts) exactly; prices and R within a stated tolerance, and
   report whether the tolerance was needed.
4. **Only then compare aggregates.** Totals can agree while events
   disagree, so an aggregate match proves little on its own.
5. **Exclude what the oracle does not model, and measure it separately.**
   Make the parity claim with that feature switched off on the engine; then
   measure its effect inside the engine, with every affected event
   identified.
6. **Root-cause every mismatch.** Fix the side that disagrees with the
   contract, or change the contract on purpose. Never adjust expected values.

## Established findings

The engine was compared with two earlier simulators, each run unmodified:
one as a subprocess exactly as its documentation described, the other
imported and called directly. The engine was driven by specifications whose
constants were extracted verbatim from each simulator.

- **Identity, fields and aggregates all matched exactly** for the first
  simulator: every event under both tie-break paths, every per-trade field
  and every summary table. No floating-point tolerance was needed, because
  both implementations performed the same arithmetic in the same order. A
  fresh run of the oracle was also compared byte for byte with its stored
  outputs to confirm that the oracle itself was deterministic.
- **The second simulator had no concurrency rule.** Parity was claimed with
  the engine's concurrency rule off, and matched exactly at event and
  aggregate level, including the set of events invalidated before entry.
  The rule was then measured inside the engine: it blocked 982 of 6,499
  events that would otherwise have filled (15%), each one identified and
  accounted for.
- **Five defects were found and fixed** during the comparison, each traced
  to the line in the oracle that defined the behaviour:
  1. *Exit timestamp convention.* The engine stamped exits at the bar's
     close; one oracle used the bar's open time. The convention became an
     explicit setting, `ExecutionSpec.exit_timestamp_offset_minutes`.
  2. *Fills counted as resolutions.* The engine recorded only resolved
     trades, so fills that ended unresolved were undercounted. Fills are now
     tracked when they happen (`RunResult.filled_event_ids`).
  3. *Data boundary checked locally.* A horizon window that crossed a
     session break was treated as reaching the end of the data. The check
     now uses the end of the whole dataset.
  4. *Pre-entry window unbounded.* After a holiday data gap, the
     specification's pre-entry window inspected the next available bar even
     though it lay beyond the order's expiry. The window is now bounded by
     the expiry.
  5. *Order of sequence-dependent statistics.* Maximum drawdown and losing
     streaks were computed in signal order; fills can lag signals, and the
     oracle used fill order. They now follow the oracle. In INVSTID the order
     is an explicit argument: `equity_curve` and `performance_summary` take
     a `time` column, by default `exit_time`.

Three of the five involve data gaps or time conventions, not arithmetic.

On extraction into INVSTID, the engine's own 140 tests were ported and 265
synthetic scenarios (19,155 candidate records) were replayed against the
original implementation with identical results; see
[validation](../validation.md#4-simulation-engine).

**Not established:** the engine has not been compared with any third-party
backtesting platform.

## Illustrative results (synthetic, generated here)

The script compares `SignalStrategy` with a plain-Python loop written from
its documented contract, on 40,000 synthetic 5-minute bars (1,164 trades).

| Check | Result |
| --- | --- |
| Identity | same 1,164 trades in both |
| Fields | fill and exit times and exit reasons: 0 differ; prices and R: max error 0 |
| Aggregates | trades, total R and maximum drawdown identical |
| Planted mismatch (oracle stamps exits at the bar open) | identity, prices and aggregates still agree; `exit_time` differs on all 1,164 trades by exactly one bar |
| Concurrency (not in the oracle) | one position at a time blocks 97 trades (8.3%), each identified |
| Unorderable bars | 9 of 1,164; total R bounded between the stop-first and target-first orderings |
| Causality | the 565 trades closed before a mid-sample cut-off are identical with and without the later bars |

The planted mismatch shows why the order of comparison matters: aggregates
alone would not have detected it, and the field comparison shows it is one
consistent convention, not scattered errors.

### Found while writing this case study

The first run of the script did **not** match. One of 1,164 trades
differed: a signal on the last bar before a weekend. The oracle exited at
the target, at the open of the first bar after the weekend, which gapped
through it. The engine held the trade to its time exit at +27 R.

The cause was in `SignalStrategy`, not in the oracle. It used
`BarCountHorizon`, which checks stops and targets over a wall-clock window
of `hold_bars × bar_minutes` but times out by bar count. Across a gap, the
window ends before the timeout bar, so the held bars after the gap were not
checked. `SignalStrategy` now ends the check at the timeout bar's close
(`HeldBarsHorizon`), identical to before whenever the held bars contain no
gap. The fix ships in 1.0.0 with a regression test; see the
[changelog](../../CHANGELOG.md). The earlier test of the same contract used
data on which no trade happened to span a gap.

Like three of the five established defects, it involved a data gap, not
arithmetic.

## Lessons

- Write the contract down; compare both implementations with it.
- Compare identity, then fields, then aggregates.
- Report whether a tolerance was needed, not only that results were within it.
- Switch off what the oracle cannot model and measure it separately.
- Test across session gaps, holidays and data boundaries specifically, and
  make sure the test data actually contains events that cross them.
- A matching total is the weakest evidence of all.

```bash
python examples/case_studies/simulation_validation.py
```
