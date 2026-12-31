# Synthetic data

`invstid.generate_ohlcv` produces seeded, statistically plausible intraday
bars. It exists so that every example, test and figure in this repository
can be reproduced without licensed market data.

```python
from invstid import SyntheticMarket, generate_ohlcv

futures = generate_ohlcv(5_000, seed=1)  # 23h sessions, 5-minute bars
equity = generate_ohlcv(5_000, market=SyntheticMarket.us_equity_rth(), seed=1)
custom = generate_ohlcv(2_000, market=SyntheticMarket(bar_minutes=15, gap_volatility=0.006), seed=3)
```

Output columns: `timestamp_utc` (bar opening time, UTC), `open`, `high`,
`low`, `close` (on the tick grid) and `volume` (integers).

## Model

For bar $t$ in a session, with regime multiplier $m_{r_t}$:

$$
\ln \text{close}_t = \ln \text{close}_{t-1} + g_t + \mu + \sigma\, m_{r_t}\, \varepsilon_t
$$

- $\varepsilon_t$ is Student-t with `tail_df` degrees of freedom, scaled to
  unit variance (or normal if `tail_df=None`).
- $r_t$ is a Markov chain over `volatility_regimes` that stays in its
  current regime with probability `regime_persistence`.
- $g_t \sim N(0, \text{gap\_volatility}^2)$ on the first bar of each session
  and 0 otherwise; the open of that bar includes the gap.
- High and low extend beyond the body by half-normal wicks scaled to $\sigma\, m_{r_t}$.
- Prices are rounded to `tick_size` (open and close to the nearest tick,
  high up and low down), so some bars have unchanged closes or zero bodies.
- Volume follows a U-shaped intraday profile, multiplied by log-normal noise
  and by $1 + \tfrac{1}{2}|\varepsilon_t|$, so larger moves trade more.

## Parameters

| Parameter | Default (futures preset) | `us_equity_rth()` |
| --- | --- | --- |
| `timezone` | America/New_York | same |
| `session_open`, `session_minutes` | 18:00, 1380 | 09:30, 390 |
| `session_weekdays` (day the session opens; Mon = 0) | Sun–Thu | Mon–Fri |
| `bar_minutes` | 5 | 5 |
| `start_price`, `tick_size` | 20,000, 0.25 | 450, 0.01 |
| `drift_per_bar`, `volatility_per_bar` | 0, 0.0008 | 0, 0.0012 |
| `volatility_regimes`, `regime_persistence` | (0.6, 1.0, 1.8), 0.995 | same |
| `tail_df` | 5 | same |
| `gap_volatility` | 0.003 | 0.006 |
| `mean_volume`, `volume_dispersion` | 1,500, 0.5 | 50,000, 0.5 |

## Reproducibility

The same `seed` and parameters give identical output within a NumPy
version (tests assert this). NumPy does not guarantee identical random
streams across major versions, so tests that need fixed numbers store the
generated data as fixtures rather than regenerating it.

## What synthetic data is for, and what it is not for

Use it to exercise code, check edge cases, study how an indicator responds to
gaps, volatility regimes or fat tails, and build reproducible examples.

**Do not** use it to judge whether an indicator or rule "works". Returns are
independent by construction, so there is nothing to predict, and any
apparent edge in a backtest on this data is noise or a bug.
