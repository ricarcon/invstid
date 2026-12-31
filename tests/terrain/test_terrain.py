"""Terrain and heatmap models.

The reference tests compare with outputs of the original (pre-release)
implementations on a synthetic universe; see ``tests/fixtures/README.md``.

Floating-point values are compared to a relative tolerance of 1e-9: the
results are bit-for-bit identical on the platform that produced the fixtures,
but summation order differs between platforms, Python versions and NumPy
builds. Identifiers, positions, bins, counts and labels are compared exactly.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from invstid.terrain import (
    TerrainConfig,
    heatmap_baseline,
    heatmap_nodes,
    rolling_zscore,
    terrain_snapshot,
    terrain_summary,
    terrain_timeseries,
)
from tests.conftest import FIXTURES

EXACT = {"float_precision": "round_trip"} if int(pd.__version__.split(".")[0]) < 3 else {}
REF = FIXTURES / "reference"
SETTINGS = [(60, 25), (252, 40), (20, 7)]
RTOL, ATOL = 1e-9, 1e-12


def _close(actual, expected, err_msg: str = "") -> None:
    np.testing.assert_allclose(actual, expected, rtol=RTOL, atol=ATOL, equal_nan=True, err_msg=err_msg)


def _read(name: str) -> pd.DataFrame:
    return pd.read_csv(REF / f"{name}.csv.gz", **EXACT)


@pytest.fixture(scope="module")
def universe_closes() -> dict[str, pd.Series]:
    frame = _read("terrain_input")
    frame["timestamp_utc"] = pd.to_datetime(frame["timestamp_utc"], utc=True)
    return {
        name: group.set_index("timestamp_utc")["close"].rename(None)
        for name, group in frame.groupby("instrument", sort=False)
    }


# --- equivalence with the original implementation ------------------------------------------------


@pytest.mark.parametrize(("window", "bins"), SETTINGS)
def test_snapshot_matches_reference(universe_closes, window: int, bins: int) -> None:
    reference = _read("terrain_snapshot_reference")
    reference = reference[(reference["window"] == window) & (reference["bins"] == bins)].set_index("instrument")
    snap = terrain_snapshot(universe_closes, TerrainConfig(window=window, bins=bins))
    summary_row = reference.loc["__summary__"]
    reference = reference.drop(index="__summary__")
    assert list(snap.instruments) == list(reference.index)
    density_columns = [f"d{j:02d}" for j in range(bins)]
    _close(snap.density.to_numpy(), reference[density_columns].to_numpy())
    np.testing.assert_array_equal(snap.peaks["peak_bin"].to_numpy(), reference["peak_bin"].to_numpy())
    for column in ("peak_intensity", "peak_z", "tail_mass_pos", "tail_mass_neg"):
        _close(snap.peaks[column].to_numpy(dtype=float), reference[column].to_numpy(dtype=float), column)
    _close(snap.current_z.to_numpy(), reference["current_z"].to_numpy())
    _close([snap.bin_edges[0], snap.bin_edges[-1]], [summary_row["tail_mass_pos"], summary_row["tail_mass_neg"]])
    _close(
        [snap.summary.concentration, snap.summary.top_k_share, snap.summary.entropy],
        [summary_row["current_z"], summary_row["peak_intensity"], summary_row["peak_z"]],
    )


def test_timeseries_matches_reference(universe_closes) -> None:
    reference = _read("terrain_timeseries_reference")
    closes = {k: v for k, v in universe_closes.items() if k != "SHORT"}
    result = terrain_timeseries(closes, 60)
    assert list(result.index) == list(pd.to_datetime(reference["timestamp_utc"], utc=True))
    _close(result.to_numpy(), reference[list(result.columns)].to_numpy())


def test_heatmap_matches_reference(universe_closes) -> None:
    universe = _read("heatmap_universe")
    reference = _read("heatmap_reference")
    snap = terrain_snapshot(universe_closes, TerrainConfig(window=60, bins=25))
    frames = []
    for as_of, expected in reference.groupby("as_of", sort=False):
        nodes = heatmap_nodes(universe, universe_closes, snapshot=snap, as_of=pd.Timestamp(as_of))
        _assert_nodes_equal(nodes, expected.drop(columns="as_of"))
        frames.append(nodes)
    _assert_nodes_equal(heatmap_baseline(frames), _read("heatmap_baseline_reference"))


def _assert_nodes_equal(actual: pd.DataFrame, expected: pd.DataFrame) -> None:
    expected = expected.reset_index(drop=True)
    assert list(actual["id"]) == list(expected["id"])
    assert list(actual["parent"].fillna("")) == list(expected["parent"].fillna(""))
    for column in ("price", "daily_return", "weekly_return", "z_score", "terrain_rank", "color_value", "size_value"):
        a = actual[column].astype("float64").to_numpy(na_value=np.nan)
        e = expected[column].astype("float64").to_numpy(na_value=np.nan)
        if column == "terrain_rank":
            np.testing.assert_array_equal(a, e, err_msg=column)
        else:
            _close(a, e, column)


# --- behaviour ----------------------------------------------------------------------------------


def test_rolling_zscore_definition() -> None:
    prices = pd.Series([1.0, 2.0, 3.0, 3.0, 3.0, 3.0, 10.0])
    z = rolling_zscore(prices, 3)
    assert z.iloc[:2].isna().all()
    assert z.iloc[2] == pytest.approx((3 - 2) / 1.0)
    assert z.iloc[4] == 0.0 and z.iloc[5] == 0.0  # flat window
    window = prices.iloc[4:7]
    assert z.iloc[6] == pytest.approx((10 - window.mean()) / window.std(ddof=1))
    with pytest.raises(ValueError):
        rolling_zscore(prices, 1)


def test_snapshot_densities_and_tails(universe_closes) -> None:
    snap = terrain_snapshot(universe_closes, TerrainConfig(window=60, bins=25))
    np.testing.assert_allclose((snap.density * snap.bin_width).sum(axis=1), 1.0)
    assert snap.peaks["peak_intensity"].equals(snap.density.max(axis=1).rename("peak_intensity"))
    assert ((snap.peaks["tail_mass_pos"] >= 0) & (snap.peaks["tail_mass_pos"] <= 1 + 1e-12)).all()
    assert snap.notes == ("SHORT: series too short for window=60; z-scores defaulted to [0.0]",)
    assert snap.current_z["SHORT"] == 0.0


def test_snapshot_accepts_frame(universe_closes) -> None:
    frame = pd.DataFrame({k: v for k, v in universe_closes.items() if k in ("SYN01", "SYN02")})
    by_frame = terrain_snapshot(frame, TerrainConfig(window=60))
    by_mapping = terrain_snapshot({k: frame[k] for k in frame}, TerrainConfig(window=60))
    pd.testing.assert_frame_equal(by_frame.density, by_mapping.density)
    with pytest.raises(ValueError):
        terrain_snapshot({})


def test_summary_dispersion() -> None:
    peaks = pd.DataFrame({"peak_intensity": [3.0, 1.0, 0.0, 0.0]}, index=["a", "b", "c", "d"])
    summary = terrain_summary(peaks, top_n=2, top_k=2)
    assert list(summary.hot["instrument"]) == ["a", "b"] and list(summary.cold["instrument"]) == ["c", "d"]
    assert summary.concentration == 0.75 and summary.top_k_share == 1.0
    assert summary.entropy == pytest.approx(-(0.75 * math.log(0.75) + 0.25 * math.log(0.25)) / math.log(4))
    flat = terrain_summary(pd.DataFrame({"peak_intensity": [0.0, 0.0]}, index=["a", "b"]))
    assert flat.concentration == 0.5 and flat.entropy == pytest.approx(1.0)
    single = terrain_summary(pd.DataFrame({"peak_intensity": [2.0]}, index=["a"]))
    assert single.entropy == 0.0 and single.concentration == 1.0


def test_timeseries_requires_shared_timestamps() -> None:
    a = pd.Series(np.arange(10.0), index=pd.date_range("2024-01-01", periods=10))
    b = pd.Series(np.arange(10.0) ** 2, index=pd.date_range("2024-01-05", periods=10))
    ts = terrain_timeseries({"a": a, "b": b}, 3)
    assert ts.index.min() >= pd.Timestamp("2024-01-07") and ts.notna().all().all()
    assert terrain_timeseries({"a": a, "b": b.iloc[:2]}, 3).empty


def test_heatmap_options() -> None:
    idx = pd.date_range("2024-01-01", periods=8, tz="UTC")
    closes = {"AAA": pd.Series(np.linspace(100, 107, 8), index=idx), "BBB": pd.Series([50.0], index=idx[:1])}
    universe = pd.DataFrame({"symbol": ["AAA", "BBB"], "sector": ["S", "S"], "market_cap": [1.0, 2.0]})
    nodes = heatmap_nodes(universe, closes, color_by="weekly_return", size_by="equal_weight", group_by=None)
    assert list(nodes["type"]) == ["leaf", "leaf"] and (nodes["size_value"] == 1.0).all()
    aaa = nodes.set_index("symbol").loc["AAA"]
    assert aaa["daily_return"] == pytest.approx((107 / 106 - 1) * 100)
    assert aaa["color_value"] == pytest.approx((107 / 102 - 1) * 100)
    bbb = nodes.set_index("symbol").loc["BBB"]
    assert bbb["price"] == 50.0 and np.isnan(bbb["daily_return"])
    grouped = heatmap_nodes(universe, closes)
    assert list(grouped["id"]) == ["S", "S_BBB", "S_AAA"]  # group first, then leaves by market cap
    early = heatmap_nodes(universe, closes, as_of=idx[2])
    assert early.set_index("label").loc["AAA", "price"] == 102.0
    for bad in ({"color_by": "x"}, {"size_by": "x"}, {"group_by": "industry"}):
        with pytest.raises(ValueError):
            heatmap_nodes(universe, closes, **bad)
    with pytest.raises(ValueError, match="aware"):
        heatmap_nodes(universe, closes, as_of="2024-01-03")
    with pytest.raises(ValueError):
        heatmap_baseline([])


def test_summary_of_empty_universe() -> None:
    empty = terrain_summary(pd.DataFrame({"peak_intensity": []}))
    assert empty.hot.empty and empty.concentration == 0.0 and empty.top_k_share == 0 and empty.entropy == 0.0
