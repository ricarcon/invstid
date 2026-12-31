# Execution contract

This page states exactly how `invstid.simulation.run` turns a strategy's
candidates into fills, exits and accounting. It is the reference for what the
engine does and does not infer from OHLC bars. For an introduction, start
with the [overview](overview.md) and the [strategy guide](strategies.md).

## Responsibilities

`run(signal_data, management_data, spec, tie_break)` is the only lifecycle
walker. `RestingLimitFill` owns pending-order traversal and fills;
`chronology.resolve_bar_exit` resolves one management bar inside the
runner's exit loop. Candidate construction, indicators, eligibility
thresholds and proposed geometry belong to the strategy (the
`ExecutionSpec`). A strategy never resolves fills or exits itself.

## Policies and defaults

| Choice | Default | Explicit alternatives |
|---|---|---|
| Candidate direction | `Direction.SHORT` | `Direction.LONG` |
| Exit chronology | `ExecutionPolicy()` (range-based) | `ExecutionPolicy.ohlc_evidence(...)` |
| Gap-improved entry | `FIRST_ELIGIBLE_OPEN` | `EVERY_OPEN`, `LIMIT_PRICE` |
| Pending deadline inclusion | `expiration_inclusive=True` | `False` for a half-open boundary |
| Pending scan ending before a known expiry | `LEGACY_EXPIRE` | `PendingEndPolicy.REQUIRE_BOUNDARY` |
| Evidence-mode ambiguity | `EXCLUDE` | `CONSERVATIVE_STOP`, `CALLER_TIE_BREAK`, `FEASIBLE_LOWER`, `FEASIBLE_UPPER` |
| Opening exit price (evidence mode) | must be chosen | `THRESHOLD` or `OPEN` |
| Close-dependent entry/target proof | disabled | `allow_close_proof=True` |

`SignalStrategy` chooses evidence chronology with `CONSERVATIVE_STOP` and
`OPEN` gap exits by default. Range-based chronology resolves a fill bar from
its full range and uses the caller's tie-break for same-bar stop/target
touches. Evidence-mode strategies should configure their pending, gap and
end policies explicitly as well as their exit policy; selecting evidence
chronology alone does not change the separate resting-order defaults.

## Direction and geometry

`CandidateEvent.direction` has sign +1 for LONG and -1 for SHORT. Favorable
extrema are the high for LONG and the low for SHORT; adverse extrema are
mirrored. There is one directional implementation, not separate long and
short loops.

`ExecutionSpec.planned_geometry(candidate, reference)` optionally returns
`PlannedGeometry(entry, stop, target)`, captured before pending traversal.
The plan may omit the target, but an active target is required after the
fill. The stop and target callbacks receive the actual fill price and the
frozen reference frame.

`absolute_stop(reference_key)` keeps a frozen absolute stop.
`risk_multiple_target(stop_rule, multiple)` computes

    target = actual_fill + multiple * (actual_fill - absolute_stop)

which mirrors automatically for shorts. Evidence mode validates finite prices,
strictly positive initial risk, an adverse stop and a favorable target. Invalid
planned geometry is rejected before a fill; invalid geometry after an actual
fill is a filled but unresolved `INVALID_GEOMETRY` disposition, never a
fabricated winner or loser.

Initial risk and normalized outcome:

    risk = abs(actual_fill - initial_stop)
    realized_points = direction_sign * (exit_price - actual_fill)
    realized_R = realized_points / risk

The engine applies no tick rounding, fees or implicit slippage. Costs are an
explicit, separate layer; see [costs and performance](costs_and_performance.md).

## Activation and strategy validation

`PreEntryWindow` validates a candidate between detection and activation. In
evidence mode completed observations cannot move activation backward; a
window whose condition returns PASS activates no earlier than that
observation bar's close, and later windows can postpone activation further.
Detection and activation times are both recorded.

`RestingLimitFill.admission_rule` is an optional strategy gate at a proposed
fill. It receives a `FillValidationContext` (candidate, reference frame,
completed management bars from detection up to but excluding the fill bar,
the fill bar's OHLC, and the engine's proposed fill) and returns an
`AdmissionDecision`: accept, reject permanently, or mark the qualification
ambiguous. It cannot choose a different fill price or time, or resolve an exit.

For an opening fill the rest of that bar is post-entry. For an intrabar limit
the open precedes entry but the order of the high and low is unknown.
Strategies may use these facts for qualification, but must not treat unknown
fill-bar extrema as observed before entry.

## Resting limits and pending retirement

The scan starts at activation, inclusive. LONG fills on `low <= limit`; SHORT
fills on `high >= limit`. `touch_epsilon` is explicit and non-negative
(default 1e-9; exact-comparison research may choose 0).

Fill types: `OPEN` means the order was marketable at the observed open;
`INTRABAR_LIMIT` means the first qualifying touch is inside the bar; `AT_TIME`
is a strategy-supplied immediate fill at an observable bar boundary. A custom
fill without chronology information is `UNKNOWN` and cannot produce an
evidence-mode resolved trade.

Opening-price improvement is separate from fill classification:

- `FIRST_ELIGIBLE_OPEN` improves only on the first eligible management bar;
- `EVERY_OPEN` improves on every examined pending bar;
- `LIMIT_PRICE` settles a marketable opening fill at the planned limit.

`PendingBarrier` has a name, a frozen price callback, a FAVORABLE or ADVERSE
side, a CANCELLED or INVALIDATED disposition and an optional `open_only` flag.
`PendingCondition` is a named predicate evaluated at OPEN (it receives only the
timestamp and open) or at CLOSE (after the bar has failed to fill; it cannot
retire a filled order retroactively).

The engine owns event order:

1. At an open, price barriers take priority in declaration order, then OPEN
   conditions, then a marketable fill. Every simultaneously breached opening
   barrier name is recorded. This is an explicit priority, not an inferred
   path through a gap.
2. Within a bar, a limit and a favorable retirement boundary touched in
   unknown order produce `PENDING_AMBIGUOUS`, not a filled winner.
3. An adverse boundary strictly beyond the entry cannot precede that entry on
   the continuous path from the open. A boundary between the open and the
   entry must precede the entry. Boundaries equal to the entry stay ambiguous.
4. Nested barriers on one side resolve at the nearest crossed level. Opposite
   boundaries in unknown order stay ambiguous. Equal nested levels keep
   declaration priority.
5. Cancellation, invalidation, ambiguous retirement and admission rejection
   are permanent for that candidate.

`ReferenceExpiration(key)` reads a strategy-supplied timestamp;
`DurationExpiration(hours)` is anchored at detection. Inclusion of the
deadline bar is set on the fill model. `REQUIRE_BOUNDARY` censors an unfilled
candidate as `PENDING_UNRESOLVED` when the data does not reach the expiry
boundary (or no expiry exists). Gaps in the data are never filled with
invented observations.

## Exits on the fill bar and on open positions

Range-based chronology resolves the fill bar from its full range. Evidence
chronology applies these rules:

- An opening fill exists before the rest of that bar.
- On an intrabar limit fill, crossing an adverse stop strictly beyond the
  entry proves entry then stop, unless a target touch leaves the order
  uncertain.
- Entry plus target in one bar is not by itself a winner; entry/target and
  entry/stop/target orderings are classified as ambiguous.
- Optional close proof: after an intrabar limit fill with no stop touch, a
  close at or beyond the target proves a post-entry target crossing.
- For an open position, an open at or beyond the stop or target resolves
  before the rest of the bar. Otherwise one threshold touch resolves the
  trade; both touches are ambiguous.

These proofs assume continuous prices within a bar; no tick sequence is
inferred from OHLC. Opening gaps are handled separately: `THRESHOLD` settles
at the exact stop or target despite a gap, `OPEN` uses the observed open.

Ambiguity policies in evidence mode:

- `EXCLUDE` keeps a filled, unresolved record and no `TradeRecord`.
- `CONSERVATIVE_STOP` assigns the stop (-1R) and records
  `assumed_resolution`, the ambiguity kind and the assumption.
- `CALLER_TIE_BREAK` applies the supplied tie-break but keeps the ambiguity flag.
- `FEASIBLE_LOWER` and `FEASIBLE_UPPER` run the pessimistic and optimistic
  feasible branch. Run both to bound an outcome. The pair is an event-wise
  bound only when opportunities are executed independently (no concurrency
  coupling). Branch-selected outcomes are marked `assumed_resolution`, so
  provable-outcome metrics do not count them as observed.

A scheduled in-trade invalidation is checked after stop and target on each
bar. An invalidation on an intrabar fill bar has unproven ordering and stays
unresolved in evidence mode.

Exit timestamps add `exit_timestamp_offset_minutes` to the resolving bar's
label: 0 reports the bar's own timestamp, the bar duration reports its close.
Concurrency uses those configured timestamps.

## Terminal boundaries

`BarCountHorizon(bars, bar_minutes)` exits at the close of the signal bar
`detected_index + bars`. `DurationSinceFillHorizon(minutes, data_end_time)`
exits at the last management bar at or before `fill_time + minutes`; if that
boundary lies beyond the data the trade is `INCOMPLETE_DATA_BOUNDARY`; if no
bar falls in the window it exits flat at the fill price.
`BoundaryHorizon(boundary, settlement_price=None)` scans bars that open before
the boundary and settles at the designated terminal close; without a supplied
settlement price the last observed bar must close exactly at the boundary,
otherwise the fill is unresolved. `ExecutionSpec.horizon_rule` binds a
different horizon per candidate. Stop and target exits take precedence over
terminal settlement.

## Reconciliation and accounting

Every candidate receives an `ExecutionRecord`: blocked, pre-entry invalidated,
pending, retired, geometry-invalid, unresolved and resolved alike. It keeps
planned geometry, the actual fill and fill type, the initial stop, the active
target, initial risk, activation and observation times, pending and exit
reasons, ambiguity provenance, points, R and policy identifiers.
`execution_records_to_dataframe` exports these fields.

`execution_metrics(records, conservative_unresolved=False)` applies to one
independent run with unique candidate IDs:

- **candidates**: rows returned by eligibility; **eligible**: passed pre-entry checks;
- **pending**: activated candidates that entered a resting-order scan;
- **filled**: every admitted fill, including unresolved outcomes;
- **resolved**: finite-R, observed outcomes; **unresolved**: the remaining
  fills, including outcomes assigned by an ambiguity policy.
  `policy_resolved` and `policy_metrics` include those assigned outcomes;
- cancellation, invalidation, expiration, pending ambiguity, pending
  censoring, rejection and invalid geometry are counted separately;
- gross negative R is a positive magnitude; `signed_negative_r` is signed;
- profit factor = gross positive R / gross negative R, `None` when there is no loss;
- mean R per resolved trade includes zero-R outcomes; mean R per admitted fill
  divides the same observed net R by all fills;
- `positive_r_win_rate` excludes zero-R outcomes from the denominator;
  `positive_r_win_rate_all_resolved` includes them;
- `target_vs_stop_win_rate` excludes time and terminal exits;
- undefined rates and means are `None`; rates are fractions.

The optional conservative sensitivity assigns -1R to each unproven fill, but
only when every such fill has a valid initial risk; otherwise the
conservative values are `None` and the count of fills without valid risk is
reported. No helper pools different configurations into one result or
changes a record's realized R.
