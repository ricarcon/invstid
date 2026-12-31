# Crowding

**The relative concentration of directional volume pressure.**

![Crowding on synthetic data](../images/crowding.png)

Crowding builds on the established idea of volume delta but expresses it as
a historical **rank** rather than a raw total. "Unusually one-sided" then
means the same thing in every session and every instrument.

```python
from invstid import add_crowding_features

frame = add_crowding_features(bars)
```

## Definition

$$
\delta_t = \begin{cases} +\text{volume}_t & \text{close}_t > \text{open}_t\\ -\text{volume}_t & \text{close}_t < \text{open}_t \\ 0 & \text{otherwise}\end{cases}
\qquad
C_t = \sum_{j=0}^{D-1}\delta_{t-j}
$$

$$
S_t = \text{EMA}_{m}(C)_t \quad(\text{seeded with the first value})
$$

$$
P_t = 100 \cdot \frac{\#\{\,j \in \text{window}_t : S_j \le S_t\,\}}{\#\,\text{window}_t}
$$

where $\text{window}_t$ holds $S_t$ and up to $R-1$ previous values, ignoring
missing ones. Diagnostics: a z-score of $S$ over $R$ bars (missing when
flat), the rate of change of $P$, its acceleration and the slope of that
acceleration, each lightly EMA-smoothed.

## Parameters

| Parameter | Default | Meaning |
| --- | --- | --- |
| `delta_window` | 100 | Bars $D$ of signed volume summed |
| `percentile_window` | 252 | Ranking window $R$ |
| `smooth_length` | 5 | Smoothing $m$ of the rolling delta |
| `roc_length`, `roc_smooth_length` | 3, 3 | Rate of change of the percentile and its smoothing |
| `roc_dead_zone` | 0.25 | Rate of change treated as flat |
| `accel_slope_length`, `accel_slope_smooth` | 1, 2 | Acceleration slope and smoothing |
| `accel_dead_zone`, `accel_slope_dead_zone` | 0.0, 0.0 | Magnitudes treated as flat |
| `crowded_threshold` | 80 | Crowded zone: ≥ 80 or ≤ 20 |
| `extreme_threshold` | 95 | Extreme zone: ≥ 95 or ≤ 5 |

## Output columns

| Column | Content |
| --- | --- |
| `crowding_percentile` | **The indicator value**, $P \in (0, 100]$ |
| `crowding_state` | `Extreme long crowding` / `Crowded long` / `Neutral` / `Crowded short` / `Extreme short crowding` |
| `crowding_extreme_long`, `crowding_crowded_long`, `crowding_extreme_short`, `crowding_crowded_short`, `crowding_long_zone`, `crowding_short_zone` | Zone flags |
| `crowding_bar_delta`, `crowding_rolling_cvd`, `crowding_smoothed_cvd` | $\delta$, $C$, $S$ |
| `crowding_zscore` | z-score of $S$ |
| `crowding_roc_raw`, `crowding_roc`, `crowding_accel`, `crowding_accel_slope_raw`, `crowding_accel_slope` | Dynamics of $P$ |
| `crowding_roc_*`, `crowding_accel_*`, `crowding_*_strengthening`, `crowding_*_weakening` | Flags derived from the dynamics |

"Long" and "short" describe the dominance of buying or selling volume. They
do not refer to anyone's positions.

## Warm-up and missing values

- $C$ and $P$ are defined from bar $D$ (100). **Until bar $D + R - 1$ (351) the
  percentile ranks against fewer than $R$ values**, so early readings are less
  stable. Discard at least the first 351 bars when comparing across periods.
- `crowding_zscore` is defined from bar 351.

## Interpretation

Readings near 0 mean selling volume has been as dominant as it ever was in
the trailing window; near 100, buying volume. Crowding can stay pinned near
an extreme through a sustained one-sided move. It describes participation,
not an imminent reversal.

## Limitations

- Bars are classified by candle body (close versus open) with their full volume. This is a coarse proxy for true buy and sell volume.
- The percentile is bounded and non-linear: moves near the extremes compress.
- Ranks are relative to the trailing window, so a regime shift re-bases them.

## Validation

- Reproduces the original implementation exactly on the synthetic reference datasets.
- An independent recomputation of the percentile and z-score, and zone partition checks, are in the test suite.
- **TradingView comparison (development, not reproducible here):** on 493 bars of 15-minute index-futures data, the percentile matched TradingView's output of the same Pine script with correlation 0.99985. It was identical on 92% of bars. On the 435 bars whose prices and volumes were identical in both feeds, correlation was 0.99992; the remaining differences were not investigated further. See [Validation](../validation.md).
