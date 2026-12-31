# Cumulative Stretch

**The magnitude and persistence of sustained market extension.**

![Cumulative Stretch on synthetic data](../images/cumulative_stretch.png)

A single extreme bar moves Cumulative Stretch only a little; large readings
come from extension that *persists*. It sums a slower Stretch over the last
few bars.

```python
from invstid import add_cumulative_stretch_features

frame = add_cumulative_stretch_features(bars)
```

## Definition

Let $s_t$ be [Stretch](stretch.md) $z^{\text{adj}}_t$ computed with the
Stretch configuration in `CumulativeStretchConfig.stretch`: by default
EMA 50 and a **200-bar** z-score window, not Stretch's own default of 20.
With $N$ = `cumulative_window`:

$$
\text{CS}_t = \sum_{i=0}^{N-1} s_{t-i}, \qquad \text{AS}_t = \frac{\text{CS}_t}{N}
$$

$\text{AS}$ (`average_stretch`) is a fixed rescaling of
$\text{CS}$, provided for readability. The two are one signal, not two.

## Parameters

| Parameter | Default | Meaning |
| --- | --- | --- |
| `stretch` | `StretchConfig(ema_length=50, window_size=200)` | Configuration of the underlying Stretch, including its [session](../sessions.md) |
| `cumulative_window` | 10 | Bars summed |

## Output columns

| Column | Content |
| --- | --- |
| `cumulative_stretch` | **The indicator value**, $\text{CS}$ |
| `average_stretch` | $\text{CS} / N$ |
| `cumulative_stretch_base_z` | The underlying Stretch series $s$ |

The underlying Stretch's intermediate columns are not returned, so
Cumulative Stretch and Stretch can be added to the same frame without their
columns clashing.

## Warm-up and missing values

- $s$ is first defined on bar $50 + 200 - 1 = 249$; $\text{CS}$ on bar 258 with defaults.
- A missing $s$ inside the window makes $\text{CS}$ missing until it leaves the window.

## Interpretation

- The sign gives the direction of extension and the magnitude its intensity × duration.
- With $N = 10$ and $s$ typically within ±3, readings beyond about ±20
  indicate extension that has been both strong and sustained.

## Limitations

- Summation smooths and lags: CS peaks after the most extreme individual bars.
- Inherits Stretch's dependence on the chosen session for gap normalization.
- A descriptive measure of extension. It says nothing by itself about what
  price does next.

## Validation

- Reproduces the original research implementation exactly on the synthetic
  reference datasets; the rolling accumulation is also checked against a
  hand-worked example and against an independent rolling sum of Stretch.
- Agreement with a TradingView version has **not** been formally established
  for the full calculation.
