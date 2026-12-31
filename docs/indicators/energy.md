# Energy

**The accumulated balance of buying and selling pressure over time.**

![Energy on synthetic data](../images/energy.png)

Each bar contributes volume-weighted pressure according to where it closed
within its range. Energy accumulates those contributions over many bars and
scores the balance against its own history. It can show, for example, a
decline that continues without the build-up of selling pressure that drove
its first leg. It is the successor to an earlier per-bar measure, Impulse.

```python
from invstid import add_energy_features, EnergyConfig

frame = add_energy_features(bars, EnergyConfig(tick_size=0.25))
```

## Definition

Per bar, with range floored at one tick:

$$
\text{CLV}_t = \frac{(\text{close}_t - \text{low}_t) - (\text{high}_t - \text{close}_t)}{\max(\text{high}_t - \text{low}_t,\ \text{tick})} \in [-1, 1]
$$

$$
\Delta_t = \text{volume}_t \cdot \text{CLV}_t, \qquad
p_t = \frac{\Delta_t}{\max(\text{SMA}_Z(\text{volume})_t,\ 1)}
$$

Impulse is the z-score of pressure (standard deviation floored at $10^{-6}$):

$$
i_t = \frac{p_t - \text{SMA}_Z(p)_t}{\max(\sigma_Z(p)_t,\ 10^{-6})}
$$

Energy accumulates positive and negative impulse separately and scores the balance:

$$
G_t = \sum_{j=0}^{E-1} \max(i_{t-j}, 0), \quad
R_t = \sum_{j=0}^{E-1} \max(-i_{t-j}, 0), \quad
N_t = G_t - R_t
$$

$$
\text{Energy}_t = \frac{N_t - \text{SMA}_{Y}(N)_t}{\max(\sigma_{Y}(N)_t,\ 10^{-6})}
$$

All standard deviations are population standard deviations. `energy_smooth`
is an EMA of Energy, seeded with a simple average.

Alternative `delta_mode` values replace $\Delta_t$ with the full signed
volume: `"Up/down close"` by close-to-close direction, `"Candle body"` by
close versus open.

## Parameters

| Parameter | Default | Meaning |
| --- | --- | --- |
| `delta_mode` | `"Close location"` | How each bar's pressure is signed |
| `z_len` | 50 | Window $Z$ for volume normalization and the impulse z-score |
| `energy_len` | 20 | Bars $E$ accumulated |
| `energy_z_len` | 100 | Window $Y$ for the Energy z-score |
| `energy_extreme_threshold` | 1.75 | Threshold for the extreme flags |
| `energy_smooth_len` | 5 | Smoothing EMA length |
| `tick_size` | 0.25 | Minimum price increment; only used for zero-range bars |

## Output columns

| Column | Content |
| --- | --- |
| `energy_z` | **The indicator value** |
| `energy_smooth` | EMA of `energy_z` |
| `energy_extreme_positive`, `energy_extreme_negative` | `energy_z` ≥ +threshold, ≤ −threshold |
| `energy_impulse_z` | Per-bar impulse $i$ |
| `energy_green`, `energy_red`, `energy_net` | $G$, $R$, $N$ |
| `energy_bar_range`, `energy_close_location`, `energy_delta_volume`, `energy_volume_norm`, `energy_flow_pressure`, `energy_flow_mean`, `energy_flow_stdev`, `energy_mean`, `energy_stdev` | Intermediate terms |

## Warm-up and missing values

- `energy_impulse_z` from bar $2Z - 1$ (99), `energy_net` from bar 118, `energy_z` from bar 217 with defaults.
- Missing inputs propagate through the rolling windows; affected values are missing until the gap leaves every window.

## Interpretation

- Positive: recent bars have closed high in their ranges on above-normal
  participation, more than usual for this market. Beyond ±1.75 is extreme
  on the defaults.
- Energy can diverge from price: a new low on weaker selling pressure shows
  up as Energy rising toward zero.

## Scope of this release

The original research version of Energy also computed rule-based flags on
top of these series, for use in private trading research. Those layers are
intentionally **not** part of INVSTID, which publishes the indicator itself.

## Limitations

- Bar-level close location is a coarse proxy for buying and selling volume; it is not order-flow data.
- Needs reliable volume. Instruments with sparse or synthetic volume give noisy results.
- `tick_size` must match the instrument for zero-range bars to be handled sensibly.

## Validation

- Reproduces the original implementation on the synthetic reference datasets (max difference 4×10⁻¹⁴, from floating-point summation order).
- An independent recomputation of impulse and Energy, and checks of each `delta_mode`, are in the test suite.
- **TradingView comparison (development, not reproducible here):** on 493 bars of 15-minute index-futures data, `energy_z` matched TradingView's output of the same Pine script with correlation 0.99954 and mean absolute error 0.016. A residual difference of similar size remained on the bars whose prices were identical in both feeds; its cause was not isolated, so agreement is close but not exact. See [Validation](../validation.md).
