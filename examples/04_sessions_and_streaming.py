"""Session configuration and bar-by-bar (streaming) use.

    python examples/04_sessions_and_streaming.py

1. Gap normalization measures the jump between one session's close and the
   next session's open, so the session must match the data. On synthetic
   23-hour futures data the real gaps happen at the 18:00 New York reopen.
   A session that opens at 09:30 measures an ordinary intraday bar instead.
   (For regular-hours-only data, any opening time between the 16:00 close
   and the 09:30 open gives identical results.)
2. ESZS and Displacement have streaming classes for live use. Feed one bar
   at a time, in order; the values equal the batch functions.
"""

from __future__ import annotations

import numpy as np

import invstid


def gap_summary(frame, label: str) -> None:
    per_session = frame.loc[frame["stretch_bars_from_open"] == 0, "stretch_gap_raw_daily"].dropna()
    print(f"  {label:<28} sessions {len(per_session):>3}   std of measured gap {per_session.std():.5f}")


def main() -> None:
    futures = invstid.generate_ohlcv(12_000, seed=5)  # about 43 sessions of 5-minute bars

    print("Stretch gap measurement on 23-hour futures data")
    gap_summary(invstid.add_stretch_features(futures), "CME session (18:00 open)")
    gap_summary(
        invstid.add_stretch_features(futures, invstid.StretchConfig(session=invstid.US_EQUITY_RTH)),
        "US equity session (09:30)",
    )
    print("  The synthetic overnight gaps have a standard deviation of 0.003; only the matching session finds them.\n")

    eszs = invstid.ESZS(invstid.ESZSConfig(session=invstid.CME_EQUITY_FUTURES))
    displacement = invstid.Displacement()
    streamed_eszs, streamed_disp = [], []
    for bar in futures.itertuples(index=False):
        value = eszs.update(bar.timestamp_utc, bar.open, bar.close)
        streamed_eszs.append(np.nan if value is None else value)
        z = displacement.update(bar.close).z_signed
        streamed_disp.append(np.nan if z is None else z)

    batch_eszs = invstid.add_eszs_features(futures, invstid.ESZSConfig(session=invstid.CME_EQUITY_FUTURES))
    batch_disp = invstid.add_displacement_features(futures)
    same_eszs = np.array_equal(batch_eszs["eszs_z_adjusted"], streamed_eszs, equal_nan=True)
    same_disp = np.array_equal(batch_disp["displacement_z_signed"], streamed_disp, equal_nan=True)
    print(f"Streaming ESZS equals batch ESZS exactly: {same_eszs}")
    print(f"Streaming Displacement equals batch Displacement exactly: {same_disp}")


if __name__ == "__main__":
    main()
