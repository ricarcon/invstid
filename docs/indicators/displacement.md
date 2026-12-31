# Displacement

**The relative magnitude of directional price movements.**

![Displacement on synthetic data](../images/displacement.png)

Displacement measures the run currently under way from its own starting
point, rather than over a fixed look-back, and compares its size with recent
runs. It resets as soon as a run breaks, so it describes the current move,
not the recent average.

```python
from invstid import Displacement, add_displacement_features

frame = add_displacement_features(bars)  # batch

d = Displacement()  # streaming
value = d.update(close)  # DisplacementValue(displacement, z_abs, z_signed, direction)
```

## Definition

A **run** is a sequence of closes moving in one direction.

- If $\text{close}_t > \text{close}_{t-1}$, the direction is up. If the previous
  run was down, a new run starts at $\text{close}_t$.
- If $\text{close}_t < \text{close}_{t-1}$, the direction is down. If the previous
  run was up, a new run starts at $\text{close}_t$.
- If $\text{close}_t = \text{close}_{t-1}$, the direction is flat and a new run starts at $\text{close}_t$.

$$
D_t = \text{close}_t - \text{start of the current run}
$$

$$
z_t = \frac{|D_t| - \mu_t}{\sigma_t}, \qquad
z^{\pm}_t = \begin{cases} +z_t & \text{up run}\\ -z_t & \text{down run}\\ 0 & \text{flat}\end{cases}
$$

where $\mu_t$ and $\sigma_t$ are the mean and population standard deviation of
$|D|$ over the last $W$ bars, **including the current bar** (a zero is
recorded on the first bar). $z = 0$ when $\sigma = 0$.

Example: closes 101.25, 101.35, 101.82, 101.78. The up run starts at 101.25
and reaches $D = +0.57$ on the third bar. The fourth bar closes lower, so a
down run starts at 101.78 with $D = 0$.

## Parameters

| Parameter | Default | Meaning |
| --- | --- | --- |
| `window` | 200 | Bars in the rolling statistics of $\lvert D\rvert$ |

## Output columns

| Column | Content |
| --- | --- |
| `displacement_z_signed` | **The indicator value**, $z^{\pm}$ |
| `displacement_z` | $z$ (unsigned) |
| `displacement` | $D$ in price units |
| `displacement_direction` | +1 up, −1 down, 0 flat |

## Warm-up and missing values

- $z$ is defined from the second bar, but the statistics cover fewer than
  $W$ bars until bar $W$ (200). Treat the first 200 bars as warm-up.
- In batch mode a bar with a missing close is skipped and does not change the state. `Displacement.update` rejects NaN.

## Interpretation

- Large magnitudes mark runs far longer than typical. Because the measure
  resets on every reversal, the reading drops back toward zero quickly when
  a run breaks.
- On the bar that starts a new run, $D = 0$, so the z-score is small (often
  slightly negative in magnitude) and carries the new run's sign. This is
  part of the definition.

## Limitations

- Every one-bar reversal starts a new run, so noisy data fragments runs. Use bars long enough for the noise level you care about.
- Measured in price units before standardization. A volatility regime shift changes the reference distribution until the window adapts.
- The running-sum variance is computed incrementally ($E[x^2] - E[x]^2$, floored at 0), as in the original implementation.

## Validation

- Reproduces the original implementation exactly on the synthetic reference datasets.
- Streaming and batch outputs are identical. The worked example above and an independent window-statistics check are in the test suite.
- There is no TradingView version of this indicator; the Python implementation is canonical.
