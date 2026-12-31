# Leg sequences

`invstid.legs` studies prices as a sequence of alternating up and down
*legs*: what tends to follow a leg, given what that leg and the legs before
it looked like. It provides a transparent ZigZag leg detector, the
definitions of the next leg's outcome, simple leg features and three
base-rate predictors.

```python
from invstid.legs import KNNLegPredictor, leg_features, next_leg_outcomes, zigzag_legs

legs = zigzag_legs(bars, 0.004, scale="atr")  # bars with an "atr" column
features = leg_features(legs, depth=2)
outcomes = next_leg_outcomes(legs)
```

Predictions are historical frequencies on the legs supplied. They are not
trading signals, and on their own they say nothing about whether a pattern
will persist.

## Legs: the ZigZag

A pivot is a swing high or low. While price rises, the running high is
tracked; when price falls from it by at least the reversal amount, the
running high is confirmed as a pivot and a falling phase begins (and the
other way round). The reversal amount is `threshold × extreme`
(`units="percent"`) or `threshold` (`units="points"`).

| Rule | Detail |
| --- | --- |
| Prices | Highs and lows by default; the close for both with `use_high_low=False` |
| Start | Before the first pivot both extremes are tracked; whichever is reversed first becomes the first pivot (if both on the same bar, the one formed first, the high on a tie) |
| Same bar | A bar that extends the running extreme cannot also reverse it; the reversal needs a later bar |
| Ties | The earlier bar stays the extreme |
| After a reversal | The new running extreme is the most extreme price after the pivot, up to the confirming bar |

Each leg runs from one pivot to the next and is **known only at its
`confirm_bar`**, the bar whose price confirmed the leg's end; that is never
earlier than `end_bar + 1`. The leg in progress at the end of the data is not
returned. With `scale="atr"` (or any column), each leg records that column's
value on its confirming bar, a causal normalizer.

Any other table of alternating legs with the columns `direction`,
`start_price`, `end_price`, `magnitude`, `duration_bars` and `confirm_bar`
(and optionally `start_time`, `end_time`, `scale`) works with the rest of the
module.

## Outcomes

For each leg A, `next_leg_outcomes` records the leg B that followed it:

| Column | Definition |
| --- | --- |
| `reversal` | B ends at or beyond A's start: B undid all of A |
| `magnitude` | Size of B |
| `magnitude_normalized` | Size of B divided by A's `scale` |
| `magnitude_relative` | Size of B divided by the size of A |
| `duration_bars`, `duration` | Length of B in bars and in time |
| `new_extreme` | B ends beyond the end of the previous leg in B's direction (a higher high or a lower low); missing for the first leg |
| `known_at_bar` | B's confirming bar: the outcome is not known before it |

B always runs opposite to A, so its direction carries no information;
`reversal` asks whether B undid A **entirely**. The last leg has no
outcome yet.

**Causality.** To predict at leg *i*, train only on legs with
`known_at_bar <= legs.confirm_bar[i]`. Example 10 shows the walk-forward
loop.

## Features

`leg_features(legs, depth)` describes the current leg (`lag0_`) and the
`depth - 1` legs before it: `direction` (+1/−1), `magnitude`,
`duration_bars`, `ratio` (size relative to the leg before) and, with a
`scale` column, `magnitude_normalized`. All are known at the current leg's
confirming bar. They are deliberately simple; add your own columns to the
same frame.

## Predictors

All three summarize historical outcomes in the same way and differ only in
which history they summarize:

| Predictor | History used |
| --- | --- |
| `UnconditionalLegPredictor.fit(outcomes)` | Every leg: the base rate |
| `BucketedLegPredictor.fit(features, outcomes, specs)` | Legs in the query's bucket. Buckets: `DirectionBuckets`, `ThresholdBuckets`, `QuantileBuckets` (cut points from the training data); a missing value has its own bucket. An unseen bucket raises `UnseenBucketError`; there is no silent fallback |
| `KNNLegPredictor.fit(features, outcomes, columns, k=25, ...)` | The `k` nearest legs |

The summary (`LegPrediction`) holds `support`, `reversal_probability`,
`continuation_probability` (its complement) and the quartiles of
`magnitude`, `magnitude_normalized`, `duration_bars` and `duration`. Quartiles
are `numpy.quantile` (linear); weighted quartiles use the extension
described in [statistics](../statistics/overview.md), which reproduces the
unweighted values exactly under equal weights.

**KNN distance.** Each distance feature is standardized with the mean and
population standard deviation of its finite training values (a feature with
zero spread contributes 0). The distance is the root mean square of the
differences over the features finite in *both* legs, and a leg is eligible
only if at least `ceil(min_overlap_fraction × features)` overlap. Ties are
broken by position. With `weighting="inverse_distance"` the weights are
`1 / (d + epsilon)`, normalized; if any selected neighbour is at distance 0,
only the zero-distance neighbours are used, equally weighted. A query with
no eligible leg raises `NoEligibleNeighborsError`.

## A construction effect to know about

`reversal` is true exactly when the next leg is at least as long as the
current one, and every ZigZag leg is at least the threshold long. A leg
barely above the threshold is therefore reversed almost always, and a long
leg rarely, **even on a random walk**. Conditional predictors that use leg
size beat the base rate for this reason alone. Example 10 prints the effect.
Before reading anything into leg statistics, compare them with the same
statistics on synthetic data generated with `invstid.generate_ohlcv`.

## What is not included

The original research used its own leg definitions, features and execution
rules. They are not part of INVSTID; see the
[scope assessment](../scope_assessment.md).

## Validation

The outcome definitions and the unconditional, bucketed, KNN and
inverse-distance KNN reductions reproduce the original prediction methods
exactly on synthetic ZigZag legs. The ZigZag detector and the features are
new and are tested on hand-built cases; see [validation](../validation.md).
