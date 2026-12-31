# Stretch

**How unusually far price is from its underlying trend, normalized and adjusted for overnight gaps.**

![Stretch on synthetic data](../images/stretch.png)

Stretch measures the distance between the close and a trend EMA as a
fraction of the EMA, then scores that distance against its own recent
behaviour. Because the result is a z-score rather than a distance in points,
readings are comparable across instruments, price levels and volatility
regimes. It is the successor to an earlier oscillator, CEDO.

```python
from invstid import add_stretch_features, StretchConfig

frame = add_stretch_features(bars)  # defaults below
frame = add_stretch_features(bars, StretchConfig(window_size=50))  # custom
```

## Definition

Let $W$ = `window_size` and $L$ = `ema_length`.

$$
\text{EMA}_t = \alpha\,\text{close}_t + (1-\alpha)\,\text{EMA}_{t-1},\quad \alpha = \frac{2}{L+1}
$$

seeded with the simple average of the first $L$ closes (the EMA is undefined before bar $L$).

$$
d_t = \frac{\text{close}_t - \text{EMA}_t}{\text{EMA}_t}, \qquad
z^{\text{raw}}_t = \frac{d_t - \bar d_{t,W}}{\sigma_{t,W}(d)}
$$

where $\bar d_{t,W}$ and $\sigma_{t,W}$ are the mean and **population**
standard deviation of the last $W$ values of $d$. When the window is flat
($\sigma = 0$), $z^{\text{raw}} = 0$.

### Overnight gap normalization

A large overnight gap moves price far from the EMA at the open even though
nothing unusual happened during the session. Stretch removes part of that
effect for a few bars after each session opens. For each
[session](../sessions.md) $s$:

$$
g_s = \ln\frac{\text{open of } s}{\text{close of } s-1}, \qquad
g^z_s = \frac{g_s - \bar g_{s,K}}{\sigma_{s,K}(g)}
$$

over the last $K$ = `gap_lookback` sessions (0 when flat). On the $n$-th
bar of session $s$ ($n = 0$ at the first bar):

$$
\text{adj}_t =
\begin{cases}
a \cdot \text{clip}(g^z_s, -c, c) \cdot 0.5^{\,n/h} & \text{if } g^z_s \text{ and } z^{\text{raw}}_t \text{ have the same sign}\\
0 & \text{otherwise}
\end{cases}
$$

$$
z^{\text{adj}}_t = z^{\text{raw}}_t - \text{adj}_t
$$

with $a$ = `gap_alpha`, $c$ = `gap_cap`, $h$ = `gap_half_life`. The
adjustment only ever pulls Stretch back toward zero in the gap's direction,
by at most $a \cdot c$, and halves every $h$ bars.

## Parameters

| Parameter | Default | Meaning |
| --- | --- | --- |
| `ema_length` | 50 | Trend EMA length (SMA-seeded) |
| `window_size` | 20 | Rolling window for the z-score |
| `use_gap_norm` | `True` | Apply the overnight gap adjustment |
| `gap_lookback` | 20 | Sessions in the gap z-score window |
| `gap_half_life` | 5.0 | Bars for the adjustment to halve (0 disables the decay weight) |
| `gap_cap` | 3.0 | Cap on the absolute gap z-score |
| `gap_alpha` | 0.8 | Fraction of the capped gap z-score removed |
| `extreme_threshold` | 2.0 | Threshold for the extreme flags |
| `session` | `CME_EQUITY_FUTURES` | Session calendar used to find gaps ([sessions](../sessions.md)) |

## Output columns

| Column | Content |
| --- | --- |
| `stretch_z_adjusted` | **The indicator value**, $z^{\text{adj}}$ |
| `stretch_z_raw` | $z^{\text{raw}}$, before gap normalization |
| `stretch_extreme_up`, `stretch_extreme_down` | $z^{\text{adj}} > +T$, $z^{\text{adj}} < -T$ with $T$ = `extreme_threshold` |
| `stretch_ema`, `stretch_dist`, `stretch_dist_avg`, `stretch_dist_std` | EMA, $d$, and its rolling mean and standard deviation |
| `stretch_gap_raw_daily`, `stretch_gap_mean_daily`, `stretch_gap_std_daily`, `stretch_gap_z_daily` | Session gap $g$, its rolling statistics and $g^z$ |
| `stretch_bars_from_open`, `stretch_gap_weight` | $n$ and $0.5^{n/h}$ |
| `stretch_same_direction`, `stretch_gap_z_capped`, `stretch_gap_base`, `stretch_gap_adjustment` | Intermediate terms of $\text{adj}$ |

## Warm-up and missing values

- $z^{\text{raw}}$ is first defined on bar $L + W - 1$ (bar 69 with defaults).
- The gap adjustment needs $K + 1$ sessions (21 with defaults); until then it is 0 and $z^{\text{adj}} = z^{\text{raw}}$.
- A missing close is skipped by the EMA (the previous value is carried) and makes $d$ missing for that bar, so z-scores whose window contains it are missing.

## Interpretation

- Near 0: price is about as far from the EMA as usual. Beyond ±2 (the
  extreme flags): unusually far above or below the trend relative to the
  last $W$ bars.
- Stretch measures *relative* distance. A quiet market can produce extreme
  readings from small moves, because the window's dispersion is small.
- Stretch can fall back toward zero without price reversing, because the EMA
  catches up with price.

## Limitations

- The 20-bar default window makes Stretch a short-memory measure. Extremes
  are frequent and are not, by themselves, rare events.
- Gap normalization needs the [session](../sessions.md) that matches the
  data. On regular-hours-only data, any opening time between the close and the
  next open behaves the same.
- Holidays and half days are treated like any other session boundary.

## Validation

- The implementation reproduces the original research implementation on
  three synthetic datasets (CME-style sessions, US-equity sessions and edge
  cases) exactly; see [Validation](../validation.md).
- An independent plain-Python calculation of $z^{\text{raw}}$, the session gaps
  and $z^{\text{adj}}$ is part of the test suite.
- Agreement with a TradingView version of Stretch has **not** been formally
  established. Use [`compare_to_reference`](../parity.md) to check against
  your own platform export.
