# ATR: Average True Range

**The typical bar range, including gaps, in price units.**

ATR is a standard volatility scale. INVSTID uses it to normalize other
quantities, such as the size of a leg in [`invstid.legs`](../legs/overview.md).
It is a supplementary indicator: `add_indicators()` adds it only when named.

```python
from invstid import ATR, ATRConfig, add_atr_features

frame = add_atr_features(bars)  # batch: atr_true_range, atr

atr = ATR(ATRConfig(length=14))  # streaming
value = atr.update(high, low, close)  # None during warm-up
```

## Definition

$$
\text{TR}_t = \max(h_t - l_t,\ |h_t - c_{t-1}|,\ |l_t - c_{t-1}|), \qquad \text{TR}_0 = h_0 - l_0
$$

With Wilder smoothing (the default), the first ATR is the mean of the first
$L$ true ranges, and afterwards

$$
\text{ATR}_t = \frac{(L-1)\,\text{ATR}_{t-1} + \text{TR}_t}{L}.
$$

With `wilder=False` the ATR is the simple mean of the last $L$ true ranges.

## Parameters

| Parameter | Default | Meaning |
| --- | --- | --- |
| `length` | 14 | Number of true ranges $L$ |
| `wilder` | `True` | Wilder smoothing; `False` for a simple moving average |

## Output columns (batch)

| Column | Content |
| --- | --- |
| `atr` | **The indicator value** |
| `atr_true_range` | True range of the bar |

## Warm-up and missing values

- Defined from bar $L - 1$ (the 14th bar with defaults).
- In batch mode a bar with a missing high, low or close is skipped and does not change the state.

## Validation

Reproduces the original implementation exactly on the synthetic reference
datasets. Hand-computed cases for both smoothing modes are in the test suite.
