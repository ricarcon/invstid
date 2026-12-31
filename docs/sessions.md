# Sessions and gap normalization

[Stretch](indicators/stretch.md), [Cumulative Stretch](indicators/cumulative_stretch.md)
and [ESZS](indicators/eszs.md) reduce the effect of overnight gaps for a few
bars after each session opens. To do that they need to know where sessions
begin.

```python
from invstid import Session, CME_EQUITY_FUTURES, US_EQUITY_RTH, StretchConfig, ESZSConfig

StretchConfig(session=US_EQUITY_RTH)  # 09:30 New York
ESZSConfig(session=CME_EQUITY_FUTURES)  # 18:00 New York
StretchConfig(session=Session("Europe/London", 8, 0))  # any time zone and opening time
```

## How sessions are assigned

A `Session` has a time zone and a daily opening time. Each session runs from
one opening time to the next, so every bar belongs to exactly one session,
and daylight-saving changes are handled by the time zone. Weekends and
holidays need no calendar: a session simply has no bars while the market is
closed, and the first bar afterwards starts the next session.

For each session the gap is `ln(first open / previous session's last close)`.

| Preset | Opening time | Typical data |
| --- | --- | --- |
| `CME_EQUITY_FUTURES` (Stretch default) | 18:00 America/New_York | Index futures trading ~23 hours (e.g. MNQ, ES) |
| `US_EQUITY_RTH` | 09:30 America/New_York | Regular-hours US stocks and ETFs |

## Choosing a session

Use the session that matches your data. Examples:

- **23-hour futures data.** The real gap is at the evening reopen; use
  `CME_EQUITY_FUTURES`. A 09:30 session would measure an ordinary intraday
  bar instead (see `examples/04_sessions_and_streaming.py`).
- **Regular-hours equity data** (09:30–16:00). Any opening time between 16:00
  and 09:30 gives the same partition. `US_EQUITY_RTH` and `CME_EQUITY_FUTURES`
  produce identical results.
- **Equity data with pre- and post-market bars.** Choose the opening time you
  consider the start of the trading day.

## ESZS default

For compatibility with its original implementation, ESZS uses the **UTC
calendar date** as its day boundary unless a `session` is given. For most
exchange data an explicit session is preferable.

## Limitations

Holidays, early closes and exchange-specific special sessions are not
modelled; they are treated like any other boundary between bars.
