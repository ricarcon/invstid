# Impulse

**How large a candle's body is compared with recent bodies of the same colour at the same time of day.**

Candle bodies are much larger at some times of day, such as the US open, than
at others, such as overnight. Impulse compares each body with recent bodies
of the same colour in the same time-of-day bucket. A value of 100 means a
green body as large as the 95th percentile of recent green bodies in that
bucket; -100 means the same for a red body. It is a supplementary indicator:
`add_indicators()` adds it only when named.

It is unrelated to the per-bar pressure z-score inside
[Energy](energy.md), which that page also calls impulse.

```python
from invstid import Impulse, ImpulseConfig, add_impulse_features

frame = add_impulse_features(bars)  # batch: impulse_body_stress, thresholds, bucket, extreme flags

impulse = Impulse()  # streaming
value = impulse.update(timestamp, open_price, close_price)  # ImpulseValue; NaN while undefined
value.body_stress, value.extreme_upside, value.bucket_name
```

## Definition

For bar $t$ with body $b_t = |c_t - o_t|$, in time-of-day bucket $k_t$:

$$
U_t = P_p\left(\text{last } L \text{ green bodies in } k_t\right), \qquad
D_t = P_p\left(\text{last } L \text{ red bodies in } k_t\right)
$$

$$
\text{stress}_t =
\begin{cases}
\phantom{-}100\, b_t / U_t & \text{green bar } (c_t > o_t) \\
-100\, b_t / D_t & \text{red bar } (c_t < o_t) \\
\phantom{-}0 & \text{doji } (c_t = o_t)\text{, when } \texttt{doji\_as\_zero}
\end{cases}
$$

$P_p$ is the $p$-th percentile with linear interpolation between the
closest ranks, as TradingView's `array.percentile_linear_interpolation`
computes it. A bar is an **extreme upside** bar when $\text{stress}_t \ge 100$
and an **extreme downside** bar when $\text{stress}_t \le -100$.

**No look-ahead.** Each bar is scored against the history that existed before
it. Only then is its body added to the history of its bucket and colour.
Green, red and doji bars are kept apart, and dojis are never added to a
history.

**Buckets.** Time-of-day buckets are defined in local time (`America/New_York`
by default) and cover the US equity and equity-index futures day:

| Bucket | Name | Local time |
| --- | --- | --- |
| 1 | Evening | 18:00-24:00 |
| 2 | Overnight | 00:00-03:00 |
| 3 | Europe / early pre-market | 03:00-08:30 |
| 4 | Late pre-market | 08:30-09:30 |
| 5 | Opening hour | 09:30-10:30 |
| 6 | Morning | 10:30-12:00 |
| 7 | Midday | 12:00-14:00 |
| 8 | Afternoon | 14:00-16:00 |
| 9 | After hours | 16:00-17:00 |

Bars from 17:00 to 18:00 fall outside every bucket. They are not scored, do
not update any history, and have bucket 0. The buckets are available as
`invstid.indicators.impulse.IMPULSE_BUCKETS`.

## Parameters

| Parameter | Default | Meaning |
| --- | --- | --- |
| `lookback` | 100 | Bodies kept per bucket and colour, $L$ (at least 20) |
| `percentile` | 95.0 | Percentile $p$ that defines the thresholds (50 to 99.9) |
| `doji_as_zero` | `True` | Give dojis a stress of 0; otherwise NaN |
| `timezone` | `"America/New_York"` | Time zone in which the buckets are defined |

## Output columns (batch)

| Column | Content |
| --- | --- |
| `impulse_body_stress` | **The indicator value**, in percent of the threshold for the bar's colour |
| `impulse_upside_threshold` | $U_t$, the green-body threshold for the bar's bucket |
| `impulse_downside_threshold` | $D_t$, the red-body threshold for the bar's bucket |
| `impulse_bucket` | Bucket number, 0 outside every bucket |
| `impulse_bucket_name` | Bucket name, or `Outside defined buckets` |
| `impulse_extreme_upside` | `stress >= 100` |
| `impulse_extreme_downside` | `stress <= -100` |

## Warm-up and missing values

- A threshold is NaN until its bucket and colour have $L$ bodies, so each of
  the 18 bucket and colour pairs warms up separately. A bucket that has one
  bar a day needs about $2L$ days of data before both thresholds exist.
- The stress of a green or red bar is NaN while the threshold for its colour
  is NaN or zero.
- A bar with a missing open or close is not scored and leaves the state
  unchanged.

## Validation

Reproduces the original implementation exactly on the synthetic reference
datasets, which include bars across daylight-saving changes, under default
and shorter lookbacks. The same holds on two larger generated datasets with
five parameter settings and on unsorted input with missing prices. The
bucket names were changed to neutral descriptions; the buckets themselves are
unchanged.
