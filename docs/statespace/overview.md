# State space: k-nearest-neighbour analogues

`invstid.statespace` finds the historical market states most similar to a
given one and summarizes what followed them. A *state* is a vector of
feature values for one bar, typically a few INVSTID indicators. The
neighbours are *analogues*: past moments that looked alike on those
features.

The package is self-contained. It needs only NumPy and pandas, has no
server, data provider or broker code, and contains no strategy. An optional
scikit-learn backend speeds up large spaces (`pip install "invstid[ml]"`).

## Quick start

```python
import invstid
from invstid import stats
from invstid.statespace import StateSpace, StateSpaceConfig

bars = invstid.add_indicators(invstid.generate_ohlcv(20_000, seed=1), ["stretch", "eszs", "vector"])
frame = stats.add_forward_outcomes(bars, 6, threshold=0.0005)
features = ["stretch_z_adjusted", "eszs_z_adjusted", "vector_velocity_bps"]

space = StateSpace.fit(
    frame,
    features,
    label="forward_label_6",
    outcomes=["forward_return_6", "forward_mfe_6", "forward_mae_6"],
    config=StateSpaceConfig(k=100),
)
hood = space.query({"stretch_z_adjusted": 1.5, "eszs_z_adjusted": 0.4, "vector_velocity_bps": 0.1})
hood.neighbors.head()  # nearest analogues, with distance, weight, label, outcomes, features
hood.metrics  # probabilities, confidence, decisiveness, …
hood.outcomes["forward_return_6"]  # mean, quantiles, weighted quantiles
```

## Feature vectors

Any numeric columns can be features. Choose features that are:

- **comparable across time**: z-scores and percentiles rather than price levels;
- **known at the bar's close**: indicator values, not forward outcomes;
- **not redundant**: two near-identical features double that dimension's
  weight in the distance.

Every feature is standardized with the reference set's mean and population
standard deviation, so each contributes on the same scale.

## Fitting and missing values

`StateSpace.fit(frame, features, label=None, outcomes=(), config=None)`
stores every row that has its label and outcomes (rows at the end of the
data, whose forward windows are incomplete, are dropped). A `timestamp_utc`
column is carried into neighbour tables.

| `missing` | Reference rows | Scaling | Distance |
| --- | --- | --- | --- |
| `"complete"` (default) | All features present | Mean and std (ddof = 0); a zero-variance feature is centred, not scaled | Euclidean in standardized units |
| `"pairwise"` | At least one feature present | Fitted on each feature's finite values; a zero-variance feature standardizes to 0 | Root mean square of standardized differences over features present in both states |

In pairwise mode a reference is eligible only if at least
`ceil(min_overlap_fraction × n_features)` features (minimum 1) are present on
both sides; with none eligible, the query raises `NoEligibleNeighborsError`.
The root-mean-square form keeps distances computed on different numbers of
features comparable. Infinite values are rejected in both modes.

Neighbours are sorted by distance, with ties broken by position in the
fitted frame, so results are deterministic.

## Weights

| Setting | Weights |
| --- | --- |
| `weighting="inverse_distance"` (default) | `w_i = (1 / (d_i + ε)) / Σ_j (1 / (d_j + ε))`, with `ε = epsilon` (default 10⁻¹²) |
| `weighting="uniform"` | `w_i = 1 / k` |
| `exact_matches="dominate"` | If any neighbour is at distance 0, only those count, equally weighted |

With the default `exact_matches="include"`, a zero-distance neighbour gets
weight `1/ε` and dominates the neighbourhood. That size depends on the
arbitrary choice of `ε`. `"dominate"` makes it explicit instead: an exact
match decides, and ties between exact matches are shared equally. Either
way, querying a state that is itself in the space finds itself, which
leads to the next point.

## Exclusion: no self-matches, no overlapping outcomes

A state queried from the fitted frame matches itself at distance 0, and its
neighbours in time share most of its forward window. Both leak the answer.
Exclude them:

```python
pos = 15_000  # a row of the fitted frame
hood = space.query(frame.loc[pos, features], exclude_position=pos, exclude_window=6)
table = space.query_frame(frame, exclude_window=6)  # every row, each excluding its own window
```

`exclude_window` should be at least the outcome horizon.

## Summaries

With label `y_i ∈ {−1, 0, +1}` (for example `forward_label_h`):

| Metric | Definition |
| --- | --- |
| `prob_up`, `prob_flat`, `prob_down` | Total weight of neighbours with labels +1, 0, −1 |
| `bias` | `prob_up − prob_down` |
| `margin` | `abs(prob_up − prob_down)` |
| `directional_mass` | `1 − prob_flat` |
| `decisiveness` | Largest probability − second largest |
| `confidence` | `1 − H(p)/ln 3`, `H(p) = −Σ p ln p` (probabilities clipped at 10⁻¹² and renormalized): 1 when one label takes all the weight, 0 when all three are equal |
| `predicted_label` | 0 if `prob_flat` is at least both others, or `margin < margin_cutoff`; otherwise +1 if `prob_up ≥ prob_down`, else −1 |

For each outcome column, `hood.outcomes[name]` gives:
- unweighted statistics: `mean`, `abs_mean`, `std` (ddof = 0), and quantiles `p10`, `p25`, `p50`, `p75` and `p90`;
- weighted statistics: `weighted_mean`, and `weighted_p25`, `weighted_p50` and `weighted_p75`.

All quantiles use the linear convention, and the weighted quantiles follow
`invstid.stats.weighted_quantiles`. The unweighted statistics treat the
neighbourhood as a sample of analogues; the weighted ones let closer
analogues count more.

## Evaluation

Analogue summaries describe the past. Whether they say anything about the
future has to be measured on data the space has not seen:

```python
from invstid.statespace import evaluate_out_of_sample

train, test = stats.holdout_split(len(frame), 0.3, gap=6)
estimates, metrics = evaluate_out_of_sample(
    frame, features, train, test, label="forward_label_6", outcome="forward_return_6"
)
metrics["brier_skill"], metrics["rank_correlation"]
```

The baseline applies the training label frequencies to every test row.

| Metric | Meaning |
| --- | --- |
| `brier`, `brier_baseline`, `brier_skill` | Multiclass Brier score of the estimates and of the baseline; skill = `1 − brier/brier_baseline` (> 0 is better than the baseline) |
| `log_loss`, `log_loss_baseline` | Mean `−ln p(observed label)` |
| `accuracy`, `baseline_accuracy` | Share of correct `predicted_label`, and of always predicting the most frequent training label |
| `rank_correlation` | Spearman correlation between the neighbour mean outcome and the realized outcome |
| `mean_outcome_by_predicted_label` | Realized mean outcome for each predicted label |

`calibration_table(prob, occurred, bins)` compares predicted probabilities
with observed frequencies.

[`examples/09_state_space_analogues.py`](../../examples/09_state_space_analogues.py)
runs the whole workflow on synthetic data. Because the generator has no
predictive structure, the skill scores come out near zero, which is the
correct result. On real data, compare skill across a range of `k` and
feature sets on training data only, and confirm the chosen configuration
once on held-out data (see [experiment design](../statistics/experiment_design.md)).

## Backends

`backend="numpy"` (default) computes exact distances to every reference
state; with thousands of states and a few features this takes about a
millisecond per query. `backend="sklearn"` uses scikit-learn's tree search
(complete mode only) and is faster for large spaces. Both return the same
neighbours, except possibly the order of exactly tied distances at the k-th
neighbour.

## Validation

The complete mode reproduces the original classifier, including its
scikit-learn search, inverse-distance weights, probabilities, entropy
confidence, direction rule and outcome summaries. The pairwise mode
reproduces the original missing-tolerant analogue search, including scale
fitting, minimum overlap, tie-breaking, similarity, exact-match weighting
and weighted quantiles. Both were checked on stored synthetic inputs and
queries; see [validation](../validation.md).

## Limitations

- **Curse of dimensionality.** With many features, all distances become
  similar and "nearest" loses meaning. Keep the state small.
- **Non-stationarity.** Analogues from a different regime may not apply.
  The space does not weight by recency.
- **Dependence.** Neighbouring bars are near-duplicates; 100 neighbours may
  represent far fewer independent episodes. Inspect the neighbour
  timestamps.
- **No claims.** Summaries are descriptive. Nothing here shows that
  analogues predict outcomes in any market.
