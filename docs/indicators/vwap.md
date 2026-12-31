# Session VWAP

**The volume-weighted average price since the session opened, how unusual the distance from it is, and bands around it.**

Session VWAP is a standard reference price. This version adds the
z-score of the relative distance from it (the VWAP counterpart of
[Stretch](stretch.md)), standard-deviation bands of the residual, and the
slopes and accelerations of the VWAP and its outer bands. It is a
supplementary indicator: `add_indicators()` adds it only when named.

```python
from invstid import VWAPConfig, add_vwap_features
from invstid.sessions import Session

frame = add_vwap_features(bars)  # CME sessions (18:00 New York)
frame = add_vwap_features(bars, VWAPConfig(session=Session("UTC", 0, 0)))  # UTC days
```

## Definition

With the typical price $p_t = (h_t + l_t + c_t)/3$ and volume $v_t$, summed
from the first bar of the session:

$$
\text{VWAP}_t = \frac{\sum p_i v_i}{\sum v_i}
\qquad (\text{undefined while } \textstyle\sum v_i = 0)
$$

$$
d_t = \frac{c_t - \text{VWAP}_t}{\text{VWAP}_t}, \qquad
z_t = \frac{d_t - \bar d_{t,D}}{\sigma_{t,D}(d)}
$$

$$
r_t = c_t - \text{VWAP}_t, \qquad \sigma^{\text{band}}_t = \sigma_{t,B}(r), \qquad
\text{bands} = \text{VWAP}_t \pm 1\sigma^{\text{band}}_t,\ \pm 2\sigma^{\text{band}}_t
$$

with population standard deviations; $z_t$ is undefined while its window is
incomplete or flat. Slopes are $(x_t - x_{t-L})/L$ in price units per bar and
accelerations are the one-bar change of a slope.

The distance and band windows roll across session boundaries, as the rolling
windows of the Pine original do; only the VWAP itself resets each session.

## Parameters

| Parameter | Default | Meaning |
| --- | --- | --- |
| `distance_window` | 20 | Window $D$ for the distance z-score |
| `band_window` | 20 | Window $B$ for the band standard deviation |
| `slope_lookback` | 3 | Bars $L$ for slopes |
| `session` | `CME_EQUITY_FUTURES` | Session over which the VWAP accumulates |

## Output columns (batch)

| Column | Content |
| --- | --- |
| `vwap` | **The session VWAP** |
| `vwap_stretch_z` | **Z-score of the relative distance from VWAP** |
| `vwap_session` | Session label |
| `vwap_dist`, `vwap_dist_avg`, `vwap_dist_std` | Relative distance and its rolling mean and standard deviation |
| `vwap_residual`, `vwap_band_sigma` | Close minus VWAP, and its rolling standard deviation |
| `vwap_upper_1sigma`, `vwap_lower_1sigma`, `vwap_upper_2sigma`, `vwap_lower_2sigma` | Bands |
| `vwap_room_below_points`, `vwap_room_above_points` | Close minus the lower 2σ band; upper 2σ band minus close |
| `vwap_slope`, `vwap_acceleration` | VWAP slope and acceleration |
| `vwap_upper_2sigma_slope`, `vwap_upper_2sigma_acceleration`, `vwap_lower_2sigma_slope`, `vwap_lower_2sigma_acceleration` | Band slopes and accelerations |

## Limitations

- Bars with zero volume contribute nothing; a session that has seen no
  volume yet has no VWAP.
- Because the windows span sessions, the first bars of a session compare a
  freshly reset VWAP with distances measured against the previous session's
  VWAP.

## Validation

Reproduces the original implementation exactly on the synthetic reference
datasets, for the CME, New York calendar-day and UTC-day sessions.
