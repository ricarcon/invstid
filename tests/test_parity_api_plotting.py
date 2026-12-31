from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import invstid
from invstid import add_indicators, add_vector_features, compare_to_reference, load_reference_csv
from invstid.plotting import PANELS, plot_indicators

# --- Parity -----------------------------------------------------------------


def _reference_from(computed: pd.DataFrame, noise: float = 0.0, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ref = computed[["timestamp_utc", "vector_velocity_bps", "vector_velocity_positive"]].copy()
    ref = ref.rename(columns={"vector_velocity_bps": "Velocity", "vector_velocity_positive": "Up"})
    ref["Velocity"] = ref["Velocity"] + rng.normal(0, noise, len(ref)) if noise else ref["Velocity"]
    return ref


def test_parity_identical_series(bars):
    computed = add_vector_features(bars)
    result = compare_to_reference(
        computed, _reference_from(computed), {"vector_velocity_bps": "Velocity", "vector_velocity_positive": "Up"}
    )
    m = result.metrics
    assert (m["max_abs_error"] == 0).all()
    assert m.loc["vector_velocity_bps", "comparable_rows"] == computed["vector_velocity_bps"].notna().sum()
    assert m.loc["vector_velocity_bps", "pearson"] == pytest.approx(1.0)
    assert result.passed(0.0)
    assert result.within("vector_velocity_bps", 1e-9) == 100.0
    assert "| column |" in result.to_markdown()


def test_parity_detects_differences_and_missing_rows(bars):
    computed = add_vector_features(bars)
    reference = _reference_from(computed, noise=1e-3).iloc[100:].copy()
    reference.loc[reference.index[:5], "Velocity"] = np.nan
    result = compare_to_reference(computed, reference, {"vector_velocity_bps": "Velocity"})
    row = result.metrics.loc["vector_velocity_bps"]
    assert row["matched_rows"] == len(reference)
    assert row["reference_missing"] == 5
    assert 1e-4 < row["max_abs_error"] < 1e-2
    assert row["within_1e-09_pct"] < 1.0 and row["within_0.01_pct"] == 100.0
    assert not result.passed(1e-6)
    assert result.passed(1e-2)


def test_parity_input_errors(bars):
    computed = add_vector_features(bars)
    reference = _reference_from(computed)
    with pytest.raises(ValueError, match="at least one"):
        compare_to_reference(computed, reference, {})
    with pytest.raises(ValueError, match="reference frame is missing"):
        compare_to_reference(computed, reference, {"vector_velocity_bps": "Nope"})
    with pytest.raises(ValueError, match="duplicate"):
        compare_to_reference(computed, pd.concat([reference, reference]), {"vector_velocity_bps": "Velocity"})


@pytest.mark.parametrize("unit", ["s", "ms", "iso"])
def test_load_reference_csv_time_formats(tmp_path, unit):
    times = pd.to_datetime(["2024-01-02 14:30", "2024-01-02 14:35"], utc=True)
    seconds = (times - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(seconds=1)
    if unit == "s":
        column = seconds
    elif unit == "ms":
        column = seconds * 1000
    else:
        column = times.strftime("%Y-%m-%dT%H:%M:%SZ")
    path = tmp_path / "ref.csv"
    pd.DataFrame({"time": column, "x": [1.0, 2.0]}).to_csv(path, index=False)
    loaded = load_reference_csv(path)
    assert list(loaded["timestamp_utc"]) == list(times)
    with pytest.raises(ValueError):
        load_reference_csv(path, time_column="missing")


# --- Public API ---------------------------------------------------------------


def test_public_api_and_version():
    assert invstid.__version__ == "0.1.0"
    for name in invstid.__all__:
        assert hasattr(invstid, name), name


def test_add_indicators_all_without_collisions(bars):
    before = bars.copy()
    frame = add_indicators(bars)
    pd.testing.assert_frame_equal(bars, before)
    assert frame.columns.is_unique
    for spec in PANELS.values():
        assert spec.column in frame.columns
    added = [c for c in frame.columns if c not in bars.columns]
    prefixes = (
        "stretch_",
        "cumulative_stretch",
        "average_stretch",
        "eszs_",
        "vector_",
        "energy_",
        "crowding_",
        "displacement",
    )
    assert all(c.startswith(prefixes) for c in added)


def test_add_indicators_equals_each_indicator_alone(bars):
    """Applying all indicators to one frame must not change any indicator's values."""
    combined = add_indicators(bars)
    for name, function in invstid.INDICATORS.items():
        alone = function(bars)
        for column in alone.columns.difference(bars.columns):
            pd.testing.assert_series_equal(combined[column], alone[column], check_names=False, obj=f"{name}.{column}")


def test_add_indicators_selection_and_errors(bars):
    frame = add_indicators(bars, ["vector"], {"vector": invstid.VectorConfig(ema_length=10)})
    assert "vector_velocity_bps" in frame and "stretch_z_adjusted" not in frame
    with pytest.raises(ValueError, match="Unknown"):
        add_indicators(bars, ["nope"])
    with pytest.raises(ValueError, match="not selected"):
        add_indicators(bars, ["vector"], {"energy": invstid.EnergyConfig()})


def test_empty_frame_is_handled():
    empty = invstid.generate_ohlcv(1, seed=0).iloc[0:0]
    frame = add_indicators(empty)
    assert len(frame) == 0
    assert "stretch_z_adjusted" in frame.columns


def test_short_series_returns_all_missing(bars):
    frame = add_indicators(bars.iloc[:30])
    assert frame["crowding_percentile"].isna().all()
    assert frame["stretch_z_adjusted"].isna().all()


# --- Plotting ---------------------------------------------------------------


def test_plot_all_indicators_computes_missing_columns(bars):
    fig = plot_indicators(bars.iloc[:300], title="Synthetic")
    assert len(fig.axes) == 1 + len(PANELS)
    fig.savefig(__import__("io").BytesIO(), format="png")


def test_plot_subset_line_mode(bars):
    frame = add_indicators(bars, ["stretch", "crowding"])
    fig = plot_indicators(frame, ["stretch", "crowding"], candles=False)
    assert len(fig.axes) == 3
    assert fig.axes[2].get_ylim() == (-3.0, 103.0)


def test_plot_unknown_indicator(bars):
    with pytest.raises(ValueError):
        plot_indicators(bars, ["nope"])
