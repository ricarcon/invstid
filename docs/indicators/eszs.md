# ESZS: EMA Spread Z-Score

**Unusual separation between a fast and a slow moving average.**

![ESZS on synthetic data](../images/eszs.png)

Moving-average spreads are a familiar idea. ESZS expresses the spread
statistically, as a z-score against its own history, and adjusts it for
overnight gaps. Separation can then be compared across instruments and
regimes.

```python
from invstid import ESZS, ESZSConfig, add_eszs_features

frame = add_eszs_features(bars)  # batch

eszs = ESZS()  # streaming
value = eszs.update(timestamp, open_price, close_price)  # None during warm-up
```

## Definition

Both EMAs are **seeded with the first close** ($\alpha = 2/(L+1)$):

$$
\text{spread}_t = \text{EMA}_{S}(\text{close})_t - \text{EMA}_{L}(\text{close})_t
$$

$$
z^{\text{raw}}_t = \frac{\text{spread}_t - \overline{\text{spread}}_{t,W}}{\sigma_{t,W}(\text{spread})}
$$

with population standard deviation over the last $W$ spreads; 0 when
$\sigma < 10^{-12}$.

**Gap normalization.** On the first bar of each new day, the gap
$g = \ln(\text{open} / \text{previous day's last close})$ is recorded. Once
$K$ gaps exist, the latest gap is scored against them,
$g^z = (g_{\text{latest}} - \bar g)/\sigma(g)$, and

$$
z^{\text{adj}}_t = z^{\text{raw}}_t - \mathbb{1}[\text{same sign}]\cdot a\cdot\text{clip}(g^z,-c,c)\cdot 0.5^{\,n/h}
$$

where $n$ is the number of bars since the day's first bar. The construction
mirrors [Stretch](stretch.md), with two differences preserved from the
original implementation. ESZS keeps only days that have a previous close in
its gap window, and it uses the most recent gap even on later bars of the day.

**What is a "day"?** By default the UTC calendar date of the bar timestamp.
That was the original behaviour, and it suits data whose sessions align with
UTC midnight. For exchange sessions that do not, set
`ESZSConfig(session=...)` (for example `CME_EQUITY_FUTURES`); see
[sessions](../sessions.md).

## Parameters

| Parameter | Default | Meaning |
| --- | --- | --- |
| `short_length` | 9 | Fast EMA length |
| `long_length` | 50 | Slow EMA length |
| `window_size` | 200 | Spread z-score window |
| `use_gap_norm` | `True` | Apply gap normalization |
| `gap_lookback` | 20 | Days in the gap z-score window |
| `gap_half_life` | 5.0 | Bars for the adjustment to halve |
| `gap_cap` | 3.0 | Cap on the absolute gap z-score |
| `gap_alpha` | 0.8 | Fraction of the capped gap z-score removed |
| `session` | `None` | `None` = UTC calendar days; or a `Session` |

## Output columns (batch)

| Column | Content |
| --- | --- |
| `eszs_z_adjusted` | **The indicator value** |
| `eszs_z_raw` | Spread z-score before gap normalization |
| `eszs_gap_adjustment` | The subtracted adjustment |
| `eszs_spread` | Fast EMA − slow EMA (in price units) |

The streaming `ESZS.update` returns `eszs_z_adjusted` and exposes
`last_z_raw`, `last_gap_adjustment` and `last_spread`.

## Warm-up and missing values

- Defined from bar $W$ (bar 200 with defaults); `update` returns `None` before that.
- The first-value EMA seed means the slow EMA needs a few multiples of its
  length to converge; the 200-bar window covers most of that.
- In batch mode a bar with a missing open or close is skipped and does not change the state.

## Interpretation

- Positive: the fast average is unusually far above the slow one relative to
  recent history (an unusually strong advance); negative, the reverse.
- A move back toward zero without a sign change indicates that the trend is
  pausing rather than reversing.

## Limitations

- Spread is in price units, so a regime change in volatility shifts the z-score until the window adapts.
- The default UTC-day boundary is arbitrary for instruments whose sessions do not start at UTC midnight. Prefer an explicit `session`.

## Validation

- Reproduces the original implementation exactly on the synthetic reference datasets.
- Streaming and batch outputs are identical; an independent calculation of the
  spread z-score with the `statistics` module is in the test suite.
- Agreement with the TradingView version of ESZS has **not** been formally established.
