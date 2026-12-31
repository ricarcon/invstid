# DailyZ

**How unusual today's move so far is, compared with recent daily moves.**

DailyZ compares the move since the previous session's close with the
distribution of recent close-to-close moves. A value of 2 means the session
has so far moved two standard deviations more than a typical day. It is a
supplementary indicator: `add_indicators()` adds it only when named.

```python
from invstid import DailyZ, DailyZConfig, add_dailyz_features

frame = add_dailyz_features(bars)  # batch: dailyz_change_pct, dailyz_z

dz = DailyZ()  # streaming
value = dz.update(timestamp, close)  # None during warm-up
```

## Definition

$$
\text{change}_t = 100\left(\frac{c_t}{C_{s-1}} - 1\right), \qquad
\text{cc}_s = 100\left(\frac{C_s}{C_{s-1}} - 1\right)
$$

where $C_s$ is the close of the last bar of session $s$, and

$$
z_t = \frac{\text{change}_t - \overline{\text{cc}}}{\sigma(\text{cc})}
$$

over the last $W$ completed sessions, with the population standard
deviation; 0 when $\sigma < 10^{-12}$.

**Sessions.** By default a session ends at 16:00 New York time, the US
equity close, so every bar from 16:00 one day to 16:00 the next belongs to one
session; daylight-saving changes are handled by the time zone. Pass
`DailyZConfig(session=Session(...))` to change the boundary; see
[sessions](../sessions.md).

## Parameters

| Parameter | Default | Meaning |
| --- | --- | --- |
| `window` | 20 | Completed close-to-close changes in the window $W$ |
| `session` | `Session("America/New_York", 16, 0)` | Session boundary |
| `eps_std` | 1e-12 | Standard deviation below which the window counts as flat |

## Output columns (batch)

| Column | Content |
| --- | --- |
| `dailyz_z` | **The indicator value** |
| `dailyz_change_pct` | Move since the previous session's close, in percent |

## Warm-up and missing values

- `change` exists from the first bar of the second session; the z-score
  needs $W$ completed changes, i.e. $W + 2$ sessions.
- A session's close is its last *observed* bar; a session that ends early in
  the data (for example the most recent one) is closed by the first bar of the
  next session.
- In batch mode a bar with a missing close is skipped.

## Validation

Reproduces the original implementation exactly on the synthetic reference
datasets, whose bars cross daylight-saving changes.
