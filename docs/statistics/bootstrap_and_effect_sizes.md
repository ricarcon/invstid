# Bootstrap and effect sizes

## Why a block bootstrap

The ordinary bootstrap resamples single observations, which assumes they are
independent. Indicator values, volatility, overlapping forward returns and
consecutive trade outcomes are not independent, and the iid bootstrap then
gives intervals that are too narrow. In
[`examples/08_bootstrap_and_effect_sizes.py`](../../examples/08_bootstrap_and_effect_sizes.py),
nominal 95% intervals for the mean of an autocorrelated series contain the
true mean only about 60% of the time with the iid bootstrap, against close
to 90% with block bootstraps.

Block bootstraps resample contiguous runs of observations, keeping the
dependence inside each block.

```python
from invstid import stats

result = stats.bootstrap_ci(values, method="stationary", block_length=20, n_resamples=2000, seed=1)
result.estimate, result.lower, result.upper, result.standard_error
```

| Method | Resampling |
| --- | --- |
| `iid` | Single observations with replacement (Efron). Only for independent data. |
| `moving` | Fixed-length blocks starting at uniform positions `0 .. n−b` (Künsch, 1989). |
| `circular` | As `moving`, with the series wrapped into a circle so every observation is equally likely (Politis and Romano, 1992). |
| `stationary` | Uniform starts on the circle and geometric block lengths with mean `b` (Politis and Romano, 1994). The default. |

**Intervals** are percentile intervals of the resampled statistic.
Resamples on which the statistic is undefined (NaN) are excluded.
`standard_error` is the standard deviation of the resampled statistics.

**Block length.** The default `ceil(n^(1/3))` is a rule of thumb for the
order of the optimal length, not an optimum for any particular series. Use
at least the forward horizon for overlapping returns, and check sensitivity:

```python
stats.block_length_sensitivity(values, block_lengths=[1, 5, 10, 20, 40], seed=1)
```

If intervals keep widening as blocks grow, the shorter blocks are missing
dependence.

**Inputs.** A one-dimensional array in time order, a 2-D array of
observations (rows), or a DataFrame (rows resampled together; the statistic
receives a DataFrame), so that correlations or ratios can be bootstrapped:

```python
stats.bootstrap_ci(frame, lambda f: f["x"].corr(f["y"]), seed=1)
```

**Two samples.** `bootstrap_difference(a, b, statistic)` resamples each
sample independently and gives an interval for `statistic(a) − statistic(b)`.
For paired observations, bootstrap the paired differences with
`bootstrap_ci` instead.

**Reproducibility.** Every function accepts `seed` (an integer or a
`numpy.random.Generator`), and the same seed gives the same result.

## Effect sizes

A large sample makes almost any difference statistically clear. Effect
sizes say how large it is on a scale that does not grow with the sample.

| Function | Definition |
| --- | --- |
| `cohens_d(a, b)` | `(mean(a) − mean(b)) / s_pooled`, with `s_pooled² = ((n_a−1)s_a² + (n_b−1)s_b²)/(n_a+n_b−2)` |
| `cohens_d(a, reference=0)` | `(mean(a) − reference) / s_a`: for R outcomes, mean R per unit of dispersion |
| `hedges_g(a, b)` | `d · J(df)` with the exact correction `J(df) = Γ(df/2) / (√(df/2) · Γ((df−1)/2))` |
| `cliffs_delta(a, b)` | `P(A > B) − P(A < B)` over all pairs; robust to outliers and scale |
| `probability_of_superiority(a, b)` | `P(A > B) + P(A = B)/2`; equals the AUC and `(δ + 1)/2` |

Cliff's delta is computed by sorting, so it handles large samples.

Conventional labels such as "small" or "large" come from behavioural science
and are not meaningful for market data, so none are provided. Report an
effect size together with an interval:

```python
stats.bootstrap_ci(r_outcomes, lambda x: stats.cohens_d(x), block_length=10, seed=1)
```

Example 08 shows two samples whose difference in means is clearly non-zero
(the interval excludes zero by a wide margin), while a random draw from one
beats a random draw from the other only 52% of the time.

## References

- Efron, B. (1979). Bootstrap methods: another look at the jackknife. *Annals of Statistics* 7(1).
- Künsch, H. R. (1989). The jackknife and the bootstrap for general stationary observations. *Annals of Statistics* 17(3).
- Politis, D. N. and Romano, J. P. (1992). A circular block-resampling procedure for stationary data. In *Exploring the Limits of Bootstrap*, Wiley.
- Politis, D. N. and Romano, J. P. (1994). The stationary bootstrap. *Journal of the American Statistical Association* 89(428).
- Hedges, L. V. (1981). Distribution theory for Glass's estimator of effect size and related estimators. *Journal of Educational Statistics* 6(2).
- Cliff, N. (1993). Dominance statistics: ordinal analyses to answer ordinal questions. *Psychological Bulletin* 114(3).
