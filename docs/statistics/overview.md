# Statistics: overview

`invstid.stats` holds the statistical tools for studying indicators and
simulated outcomes on time-ordered market data. The design assumptions are
that observations are **serially dependent**, that most apparent patterns are
**noise**, and that every study should be **reproducible**.

- [Bootstrap and effect sizes](bootstrap_and_effect_sizes.md)
- [Experiment design and reproducibility](experiment_design.md)

| Module | Contents |
| --- | --- |
| `distribution` | `quantiles`, `weighted_quantile(s)`, `describe_distribution` |
| `forward` | `add_forward_outcomes`: forward return, label, MFE and MAE per bar |
| `conditional` | `conditional_outcomes`, `threshold_transitions`, `excursions`, `run_hazard` |
| `bootstrap` | `bootstrap_ci`, `bootstrap_difference`, `block_length_sensitivity`, `bootstrap_indices` |
| `effect_size` | `cohens_d`, `hedges_g`, `cliffs_delta`, `probability_of_superiority` |
| `experiment` | `holdout_split`, `walk_forward_splits`, `fingerprint`, `ExperimentRecord` |
| `profiling` | `profile_indicator`, `IndicatorProfile` |
| `plotting` | `plot_distribution`, `plot_conditional_outcomes`, `plot_bootstrap` (needs the `viz` extra) |

Everything is importable from `invstid.stats` except the figures, which live
in `invstid.stats.plotting` so the core keeps no matplotlib dependency.

## Profiling an indicator

```python
import invstid
from invstid import stats

bars = invstid.add_indicators(invstid.generate_ohlcv(20_000, seed=1), ["stretch"])
profile = stats.profile_indicator(bars, "stretch_z_adjusted", horizons=(1, 12), bootstrap=True, seed=1)
print(profile.summary())
profile.forward[12]  # forward 12-bar return by Stretch bucket
profile.intervals[12]  # block-bootstrap intervals for those means
profile.transitions  # one-step behaviour beyond ±1 and ±2
profile.excursions  # how long and how deep excursions beyond ±1 and ±2 run
```

A profile answers descriptive questions: how the indicator is distributed,
how persistent it is, what it does once extreme, and how forward outcomes
vary across its range. [`examples/07_indicator_profile.py`](../../examples/07_indicator_profile.py)
profiles Stretch on training data, picks the most striking bucket and checks
it on held-out data. On synthetic data, which has no predictive structure,
the pattern does not hold up out of sample. That is the expected and correct
outcome.

## Distributions

`describe_distribution(values)` returns the count, mean, sample standard
deviation, extremes and quartiles, plus:

- `skewness = m3 / s³` and `excess_kurtosis = m4 / s⁴ − 3`, where `m_k` are
  central moments with divisor *n* and `s` is the sample standard deviation.
  This moment-ratio convention is slightly biased toward zero in small
  samples; it is not the adjusted Fisher–Pearson estimator.
- `within_1sd`, `within_2sd`, `within_3sd`: the fraction of observations within
  1, 2 and 3 standard deviations of the mean. For a normal sample these are
  about 0.683, 0.954 and 0.997. Centring and scaling an indicator does not
  make it normal; these fractions show how far its tails differ.
- `min_z`, `max_z`, `max_abs_z`: the most extreme standardized values.

**Quantile convention.** Unweighted quantiles use NumPy's default `linear`
method (Hyndman–Fan definition 7). Weighted quantiles extend that rule: with
values sorted and weights normalized, point *i* sits at
`p_i = (n·C_i − 1)/(n − 1)` where `C_i` is the cumulative weight, and the
quantile interpolates linearly between bracketing points. Equal weights give
`p_i = i/(n − 1)`, which is NumPy's own placement, so equal weights
reproduce `numpy.quantile` exactly and any difference comes from the weights.

## Forward outcomes

```python
frame = stats.add_forward_outcomes(bars, horizons=(1, 5, 20), threshold=0.0005)
```

For horizon *h* and bar *t*:

| Column | Definition |
| --- | --- |
| `forward_return_h` | `close[t+h] / close[t] − 1` |
| `forward_mfe_h` | `max(high[t+1..t+h]) / close[t] − 1` |
| `forward_mae_h` | `min(low[t+1..t+h]) / close[t] − 1` |
| `forward_label_h` | +1 above `threshold`, −1 below `−threshold`, else 0 (nullable integer) |

Excursions are long-side and measured from the close of bar *t*, when an
indicator computed on that bar becomes known. The last *h* rows are missing.
These columns use future data by construction: they are outcomes to study,
never inputs to a signal.

**Overlapping windows.** Forward returns over *h* > 1 bars share bars with
their neighbours, so consecutive values are strongly dependent even when the
underlying returns are not. Use a block bootstrap with a block length of at
least *h*, and a gap of at least *h* between training and test data.

## Conditional analysis

- `conditional_outcomes(condition, outcome, bins=None)`: count, mean,
  standard deviation, standard error, quartiles and fraction positive per
  bucket. Buckets are left-closed (`[a, b)`). Without bins, each distinct
  value is a bucket, which suits run lengths or labels. A bucket with one
  observation has an undefined (missing) standard deviation.
- `threshold_transitions(z, lower, upper)`: for bars beyond each threshold,
  the probability that the next value goes deeper, reverts or stays equal,
  and the mean one-step change.
- `excursions(z, threshold, side)`: every episode beyond a threshold, with
  its start, end, length and extremes. An excursion already in progress at
  the start of the data is skipped (its start is unobserved); one still open
  at the end is flagged `open_at_end`.
- `run_hazard(lengths)`: `p(k)`, survival `S(k) = P(L ≥ k)` and hazard
  `h(k) = p(k)/S(k)`, the probability that an episode which has lasted *k*
  ends at *k*. Remove censored (open) episodes first.

Scanning many buckets, thresholds and horizons and reporting the most
striking is a multiple-comparisons problem. Treat a striking bucket as a
hypothesis and test it out of sample (see
[experiment design](experiment_design.md)).

## Validation

The quantile conventions, distribution diagnostics, forward outcomes,
transitions, excursions, hazards and per-bucket summaries were extracted
from the private research code where they were developed. On the stored
synthetic inputs they reproduce that code exactly, or to its printed
precision where the original only printed results. The bootstrap, effect
sizes, experiment tools and profiler are new and are checked against
independent calculations. See [validation](../validation.md).

## Limitations

- These tools describe data; they do not establish that any pattern will
  persist. Nothing in this package or its examples claims predictive power.
- Standard errors in `conditional_outcomes` assume independent observations.
  Use the bootstrap intervals for overlapping or autocorrelated outcomes.
- Bootstrap intervals are approximate. In short, strongly dependent series
  they can still be too narrow (see example 08).
