# SESO: Slope Extremity Signal Oscillator

**How unusual the slope of the trend average is, compared with its recent slopes.**

Price can be far from its average while the average itself is flat, or close
to it while the average climbs steeply. SESO measures the second: the slope of
a long EMA, expressed as a z-score against its own history. It is a
supplementary indicator: `add_indicators()` adds it only when named.

```python
from invstid import SESO, SESOConfig, add_seso_features

frame = add_seso_features(bars)  # batch: seso_ema, seso_slope, seso_z

seso = SESO()  # streaming
value = seso.update(close)  # None during warm-up
```

## Definition

The EMA is **seeded with the first close** ($\alpha = 2/(L+1)$). Its slope is
the least-squares slope of the last $S$ EMA values against $0, 1, \dots, S-1$:

$$
\text{slope}_t = \frac{\sum_i (i - \bar i)(e_i - \bar e)}{\sum_i (i - \bar i)^2}
$$

in price units per bar, and

$$
z_t = \frac{\text{slope}_t - \overline{\text{slope}}_{t,W}}{\sigma_{t,W}(\text{slope})}
$$

with the population standard deviation over the last $W$ slopes; 0 when
$\sigma < 10^{-12}$.

## Parameters

| Parameter | Default | Meaning |
| --- | --- | --- |
| `ema_length` | 200 | EMA length $L$ |
| `slope_length` | 20 | EMA values in the slope regression $S$ |
| `window_size` | 50 | Slopes in the z-score window $W$ |
| `eps_std` | 1e-12 | Standard deviation below which the window counts as flat |

## Output columns (batch)

| Column | Content |
| --- | --- |
| `seso_z` | **The indicator value** |
| `seso_slope` | EMA slope, price units per bar |
| `seso_ema` | The EMA |

## Warm-up and missing values

- Slopes exist from bar $S - 1$; the z-score from bar $S + W - 2$ (bar 68 with defaults).
- The first-value seed means a 200-bar EMA takes several hundred bars to
  converge; early values reflect the seed.
- In batch mode a bar with a missing close is skipped.

## Interpretation and limitations

- Large positive values: the trend average is rising unusually fast relative
  to recent behaviour; large negative values, falling unusually fast.
- The slope is in price units, so a change in price level or volatility
  shifts the scale until the window adapts.

## Validation

Reproduces the original implementation exactly on the synthetic reference
datasets.
