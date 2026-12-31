"""Quick start: generate synthetic bars, add all seven indicators, inspect the latest values.

python examples/01_quickstart.py
"""

from __future__ import annotations

import invstid

COLUMNS = {
    "stretch_z_adjusted": "Stretch",
    "cumulative_stretch": "Cumulative Stretch",
    "eszs_z_adjusted": "ESZS",
    "vector_velocity_bps": "Vector (bps/bar)",
    "energy_z": "Energy",
    "crowding_percentile": "Crowding (percentile)",
    "displacement_z_signed": "Displacement",
}


def main() -> None:
    bars = invstid.generate_ohlcv(3_000, seed=42)
    frame = invstid.add_indicators(bars)

    print(f"{len(bars):,} synthetic 5-minute bars, {bars['timestamp_utc'].iloc[0]} to {bars['timestamp_utc'].iloc[-1]}")
    print(f"{frame.shape[1] - bars.shape[1]} indicator columns added\n")

    latest = frame.iloc[-1]
    print("Latest bar")
    for column, label in COLUMNS.items():
        print(f"  {label:<22} {latest[column]:>9.3f}")
    print(f"  {'Vector state':<22} {latest['vector_state']:>9}")
    print(f"  {'Crowding state':<22} {latest['crowding_state']:>9}")

    print("\nSummary statistics (after warm-up)")
    print(frame[list(COLUMNS)].rename(columns=COLUMNS).describe().round(3).to_string())


if __name__ == "__main__":
    main()
