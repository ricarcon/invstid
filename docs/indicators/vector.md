# Vector

**The direction, speed and acceleration of the trend.**

![Vector on synthetic data](../images/vector.png)

Vector measures how fast the trend EMA is moving, in basis points per bar,
and whether that motion is strengthening or weakening. Positive and negative
readings are opposite directions; the magnitude is the speed. It is the
successor to an earlier slope oscillator, SESO.

```python
from invstid import add_vector_features, VectorConfig

frame = add_vector_features(bars)
```

## Definition

With EMAs **seeded with the first value**:

$$
v^{\text{raw}}_t = 10^4 \cdot \frac{\text{EMA}_{L}(\text{close})_t - \text{EMA}_{L}(\text{close})_{t-1}}{\text{EMA}_{L}(\text{close})_{t-1}}
$$

$$
v_t = \text{EMA}_{m}(v^{\text{raw}})_t, \qquad
a_t = \text{EMA}_{k}(v_t - v_{t-1}), \qquad
F_t = \frac{|a_t| - \overline{|a|}_{t,Q}}{\sigma_{t,Q}(|a|)}
$$

($v$ and $a$ are unsmoothed if `smooth_velocity` / `smooth_acceleration`
are `False`; $F$ is missing when its window is flat.)

## Parameters

| Parameter | Default | Meaning |
| --- | --- | --- |
| `ema_length` | 20 | Trend EMA length $L$ |
| `smooth_velocity`, `velocity_smoothing_length` | `True`, 5 | Velocity smoothing $m$ |
| `smooth_acceleration`, `acceleration_smoothing_length` | `True`, 3 | Acceleration smoothing $k$ |
| `flat_velocity_threshold`, `flat_acceleration_threshold` | 0.0, 0.0 | Magnitudes treated as flat |
| `moderate_velocity_threshold` | 0.15 | Start of "Moderate" motion (bps/bar) |
| `established_velocity_threshold` | 0.35 | Start of "Established" motion (bps/bar) |
| `force_z_window` | 50 | Window $Q$ for the force z-score |
| `elevated_force_threshold`, `high_force_threshold` | 0.5, 1.5 | Stress levels of $F$ |

## Output columns

| Column | Content |
| --- | --- |
| `vector_velocity_bps` | **The indicator value**, $v$ |
| `vector_acceleration_bps` | $a$ |
| `vector_force_z` | $F$, how unusual the current acceleration magnitude is |
| `vector_ema`, `vector_velocity_bps_raw`, `vector_acceleration_bps_raw`, `vector_acceleration_magnitude` | Intermediate series |
| `vector_direction` | `Bullish` / `Bearish` / `Neutral` (sign of $v$) |
| `vector_motion` | `Near Zero` / `Moderate` / `Established` ($\lvert v\rvert$ against the thresholds) |
| `vector_thrust` | `Strengthening` (signs of $v$ and $a$ agree) / `Weakening` (disagree) / `Stable` |
| `vector_stress` | `Normal` / `Elevated` / `High` ($F$ against the thresholds) |
| `vector_state` | Combined label, e.g. `Bullish Continuation`, `Bearish Fade`, `Bullish Exhaustion Risk` |
| `vector_*` booleans | The conditions behind the labels |

The labels are descriptive summaries of the current bar. `Exhaustion Risk`
means strengthening motion with unusually high acceleration; it is a
description, not a forecast or a signal.

## Warm-up and missing values

- Values exist from the second bar, but a first-value-seeded EMA needs
  roughly $3L$ bars to forget its seed. Treat the first ~60 bars as warm-up.
- $F$ is defined from bar $Q + 2$ onward (52 with defaults).
- Missing closes are carried by the EMAs.

## Interpretation

Velocity of ±0.35 bps/bar and beyond marks established directional motion
on the default settings. Acceleration of the opposite sign to velocity is
"Weakening": still moving, but slowing.

## Limitations

- Basis points per bar depend on bar size: the same trend reads larger on 15-minute bars than on 1-minute bars. Thresholds are not portable across timeframes.
- Derived from closes only; it ignores ranges and volume.

## Validation

- Reproduces the original implementation exactly on the synthetic reference datasets, including every label.
- An independent recomputation of velocity, acceleration and force is in the test suite.
- **TradingView comparison (development, not reproducible here):** on 493 bars of 15-minute index-futures data, velocity matched TradingView's output of the same Pine script with correlation 0.9999974 and mean absolute error 0.0013 bps/bar. On the 438 bars whose prices were identical in both data feeds, correlation was 0.9999992. The reference data cannot be redistributed. See [Validation](../validation.md).
