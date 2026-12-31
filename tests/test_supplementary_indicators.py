"""ATR, SESO, DailyZ, Session VWAP and Impulse.

The equivalence tests compare with outputs the original (pre-release)
implementations produced for the synthetic reference datasets; see
``tests/fixtures/README.md``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import invstid
from invstid import (
    ATR,
    INDICATORS,
    SESO,
    SUPPLEMENTARY_INDICATORS,
    ATRConfig,
    DailyZ,
    DailyZConfig,
    Impulse,
    ImpulseConfig,
    SESOConfig,
    VWAPConfig,
    add_atr_features,
    add_dailyz_features,
    add_impulse_features,
    add_indicators,
    add_seso_features,
    add_vwap_features,
)
from invstid.indicators.impulse import IMPULSE_BUCKETS, bucket_of, percentile_linear
from invstid.indicators.seso import linear_regression_slope
from invstid.sessions import Session
from tests.conftest import FIXTURES, REFERENCE_DATASETS, assert_series_close

EXACT = {"float_precision": "round_trip"} if int(pd.__version__.split(".")[0]) < 3 else {}

VWAP_COLUMNS = [
    "vwap",
    "vwap_dist",
    "vwap_dist_avg",
    "vwap_dist_std",
    "vwap_stretch_z",
    "vwap_residual",
    "vwap_band_sigma",
    "vwap_upper_1sigma",
    "vwap_lower_1sigma",
    "vwap_upper_2sigma",
    "vwap_lower_2sigma",
    "vwap_room_below_points",
    "vwap_room_above_points",
    "vwap_slope",
    "vwap_acceleration",
    "vwap_upper_2sigma_slope",
    "vwap_upper_2sigma_acceleration",
    "vwap_lower_2sigma_slope",
    "vwap_lower_2sigma_acceleration",
]


def _load(dataset: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    bars = pd.read_csv(FIXTURES / "reference" / f"{dataset}_input.csv.gz", **EXACT)
    reference = pd.read_csv(FIXTURES / "reference" / f"{dataset}_supplementary_reference.csv.gz", **EXACT)
    bars["timestamp_utc"] = pd.to_datetime(bars["timestamp_utc"], utc=True)
    reference["timestamp_utc"] = pd.to_datetime(reference["timestamp_utc"], utc=True)
    return bars, reference


@pytest.mark.parametrize("dataset", REFERENCE_DATASETS)
def test_supplementary_indicators_match_reference(dataset: str) -> None:
    bars, reference = _load(dataset)
    result = add_indicators(bars, ["atr", "seso", "dailyz", "vwap"])
    assert (result["timestamp_utc"].to_numpy() == reference["timestamp_utc"].to_numpy()).all()
    for column in ["atr", "seso_z", "dailyz_z", *VWAP_COLUMNS]:
        # Bit-for-bit on the fixture platform; the tolerance absorbs platform summation-order differences.
        assert_series_close(result[column], reference[column], rtol=1e-9, atol=1e-12)


def test_default_indicator_set_is_unchanged(bars: pd.DataFrame) -> None:
    assert list(INDICATORS) == ["stretch", "cumulative_stretch", "eszs", "vector", "energy", "crowding", "displacement"]
    default = add_indicators(bars)
    assert not any(c.startswith(("atr", "seso", "dailyz", "vwap", "impulse")) for c in default.columns)
    assert set(SUPPLEMENTARY_INDICATORS) == {"atr", "seso", "dailyz", "vwap", "impulse"}
    with pytest.raises(ValueError, match="Unknown indicator"):
        add_indicators(bars, ["atr", "nope"])


def test_atr_wilder_and_simple() -> None:
    atr = ATR(ATRConfig(length=3))
    assert atr.update(10, 8, 9) is None  # tr 2
    assert atr.update(12, 9, 11) is None  # tr max(3, 3, 0) = 3
    assert atr.update(11, 10, 10.5) == pytest.approx((2 + 3 + 1) / 3)
    assert atr.update(14, 11, 13) == pytest.approx((2.0 * 2 + 3.5) / 3)  # tr = |14 - 10.5| = 3.5
    simple = ATR(ATRConfig(length=2, wilder=False))
    simple.update(10, 8, 9)
    assert simple.update(12, 9, 11) == pytest.approx(2.5)
    assert simple.update(11, 10, 10.5) == pytest.approx(2.0)
    with pytest.raises(ValueError):
        ATRConfig(length=0)


def test_atr_frame_skips_missing_bars(bars: pd.DataFrame) -> None:
    gapped = bars.copy()
    gapped.loc[5, "high"] = np.nan
    out = add_atr_features(gapped)
    assert np.isnan(out.loc[5, "atr_true_range"])
    assert out["atr"].iloc[:13].isna().all() and out["atr"].iloc[14:].notna().all()


def test_linear_regression_slope() -> None:
    assert linear_regression_slope([1.0]) is None
    assert linear_regression_slope([1.0, 3.0, 5.0, 7.0]) == pytest.approx(2.0)
    assert linear_regression_slope([4.0, 4.0, 4.0]) == 0.0


def test_seso_warm_up_and_flat_window() -> None:
    cfg = SESOConfig(ema_length=3, slope_length=3, window_size=4)
    seso = SESO(cfg)
    values = [seso.update(100.0) for _ in range(10)]
    assert values[: 3 + 4 - 2] == [None] * 5
    assert values[5:] == [0.0] * 5  # constant price: flat slopes give 0
    with pytest.raises(TypeError):
        seso.update("100")
    with pytest.raises(ValueError):
        SESOConfig(slope_length=1)


def test_seso_frame_columns(bars: pd.DataFrame) -> None:
    out = add_seso_features(bars)
    assert out["seso_slope"].first_valid_index() == 19
    assert out["seso_z"].first_valid_index() == 19 + 49


def test_dailyz_session_changes() -> None:
    dz = DailyZ(DailyZConfig(window=2))
    # Sessions end at 16:00 New York (21:00 UTC in winter).
    assert dz.update("2025-01-06 15:00:00", 100.0) is None
    assert dz.update("2025-01-06 22:00:00", 101.0) is None  # second session; first change is now measurable
    assert dz.last_change_pct == pytest.approx(1.0)
    dz.update("2025-01-07 22:00:00", 102.01)  # change +1% vs 101; one completed change (+1%)
    dz.update("2025-01-08 22:00:00", 100.0)  # completed: +1%, +1%
    assert dz.last_change_pct == pytest.approx((100.0 / 102.01 - 1) * 100)
    value = dz.update("2025-01-08 23:00:00", 103.0)
    assert value == 0.0  # both completed changes equal: flat window


def test_dailyz_frame(bars: pd.DataFrame) -> None:
    out = add_dailyz_features(bars, DailyZConfig(window=3))
    assert out["dailyz_change_pct"].notna().any() and out["dailyz_z"].notna().any()
    first_change = out["dailyz_change_pct"].first_valid_index()
    assert out["dailyz_z"].first_valid_index() > first_change


def test_vwap_session_reset_and_bands(bars: pd.DataFrame) -> None:
    out = add_vwap_features(bars, VWAPConfig(session=Session("UTC", 0, 0)))
    first_rows = out.groupby(out["vwap_session"]).head(1).index
    typical = (bars["high"] + bars["low"] + bars["close"]) / 3
    np.testing.assert_allclose(out.loc[first_rows, "vwap"], typical.loc[first_rows])
    valid = out["vwap_band_sigma"].notna()
    np.testing.assert_allclose(
        (out["vwap_upper_2sigma"] - out["vwap_lower_2sigma"])[valid], 4 * out["vwap_band_sigma"][valid]
    )
    with pytest.raises(ValueError):
        VWAPConfig(slope_lookback=0)


def test_vwap_zero_volume_is_undefined(bars: pd.DataFrame) -> None:
    zero = bars.copy()
    zero["volume"] = 0.0
    assert add_vwap_features(zero)["vwap"].isna().all()


def test_top_level_exports() -> None:
    for name in (
        "ATR",
        "SESO",
        "DailyZ",
        "Impulse",
        "ImpulseConfig",
        "add_atr_features",
        "add_vwap_features",
        "add_impulse_features",
        "SUPPLEMENTARY_INDICATORS",
    ):
        assert hasattr(invstid, name)


IMPULSE_REFERENCE_CONFIGS = {
    "l100": ImpulseConfig(),
    "l20": ImpulseConfig(lookback=20, percentile=90.0),
    "l20nodoji": ImpulseConfig(lookback=20, percentile=80.0, doji_as_zero=False),
}


@pytest.mark.parametrize("dataset", REFERENCE_DATASETS)
@pytest.mark.parametrize("key", list(IMPULSE_REFERENCE_CONFIGS))
def test_impulse_matches_reference(dataset: str, key: str) -> None:
    bars = pd.read_csv(FIXTURES / "reference" / f"{dataset}_input.csv.gz", **EXACT)
    reference = pd.read_csv(FIXTURES / "reference" / f"{dataset}_impulse_reference.csv.gz", **EXACT)
    out = add_impulse_features(bars, IMPULSE_REFERENCE_CONFIGS[key])
    assert (out["impulse_bucket"].to_numpy() == reference["bucket"].to_numpy()).all()
    for column in ("body_stress", "upside_threshold", "downside_threshold"):
        assert_series_close(out[f"impulse_{column}"], reference[f"{key}_{column}"], rtol=0.0, atol=0.0)
    stress = reference[f"{key}_body_stress"]
    assert (out["impulse_extreme_upside"] == (stress >= 100.0)).all()
    assert (out["impulse_extreme_downside"] == (stress <= -100.0)).all()


def test_impulse_buckets_and_percentile() -> None:
    minutes = (0, 179, 180, 509, 510, 569, 570, 629, 630, 719, 720)
    assert [bucket_of(m) for m in minutes] == [2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7]
    assert [bucket_of(m) for m in (839, 840, 959, 960, 1019, 1020, 1079, 1080, 1439)] == [7, 8, 8, 9, 9, 0, 0, 1, 1]
    assert [b[0] for b in IMPULSE_BUCKETS] == list(range(1, 10))
    assert percentile_linear([3.0, 1.0, 2.0, 4.0], 50.0) == pytest.approx(2.5)
    assert percentile_linear([5.0], 95.0) == 5.0
    assert np.isnan(percentile_linear([], 95.0))


def _ny(hour: int, minute: int, day: int = 8) -> pd.Timestamp:
    return pd.Timestamp(2024, 1, day, hour, minute, tz="America/New_York").tz_convert("UTC")


def test_impulse_scores_before_updating_history() -> None:
    impulse = Impulse(ImpulseConfig(lookback=20))
    # Twenty green bodies 1..20 in the Midday bucket, one per day at 12:30 New York.
    for day, body in enumerate(range(1, 21), start=1):
        value = impulse.update(_ny(12, 30, day), 100.0, 100.0 + body)
        assert np.isnan(value.body_stress) and np.isnan(value.upside_threshold)
    value = impulse.update(_ny(12, 30, 22), 100.0, 120.0)
    assert value.upside_threshold == pytest.approx(19.05)  # 95th percentile of 1..20: 19 + 0.05 * (20 - 19)
    assert value.body_stress == pytest.approx(20.0 / 19.05 * 100.0) and value.extreme_upside
    assert value.bucket == 7 and value.bucket_name == "Midday"
    assert np.isnan(value.downside_threshold) and not value.extreme_downside
    # Only now is the scored body (20) added, replacing body 1: the window is 2..20 plus 20.
    after = impulse.update(_ny(12, 45, 22), 100.0, 100.0)
    assert after.upside_threshold == pytest.approx(20.0)
    assert after.body_stress == 0.0  # doji
    # Other buckets keep separate histories.
    assert np.isnan(impulse.update(_ny(10, 0, 22), 100.0, 130.0).upside_threshold)


def test_impulse_outside_buckets_and_doji_option() -> None:
    impulse = Impulse(ImpulseConfig(lookback=20, doji_as_zero=False))
    outside = impulse.update(_ny(17, 30), 100.0, 100.0)
    assert outside.bucket == 0 and outside.bucket_name == "Outside defined buckets"
    assert np.isnan(outside.body_stress)
    assert np.isnan(impulse.update(_ny(12, 0), 100.0, 100.0).body_stress)
    assert np.isnan(impulse.update("2024-01-08 17:00:00", 100.0, float("nan")).body_stress)
    with pytest.raises(ValueError):
        ImpulseConfig(lookback=19)
    with pytest.raises(ValueError):
        ImpulseConfig(percentile=99.95)
    with pytest.raises(Exception):  # noqa: B017 - zoneinfo raises its own error type
        ImpulseConfig(timezone="Not/AZone")


def test_impulse_streaming_matches_frame(bars: pd.DataFrame) -> None:
    config = ImpulseConfig(lookback=20, percentile=90.0)
    frame = add_impulse_features(bars, config)
    impulse = Impulse(config)
    rows = zip(frame["timestamp_utc"], frame["open"], frame["close"], strict=True)
    streamed = [impulse.update(t, o, c).body_stress for t, o, c in rows]
    assert_series_close(pd.Series(streamed), frame["impulse_body_stress"], rtol=0.0, atol=0.0)
    assert frame["impulse_body_stress"].notna().sum() > len(frame) // 2
    assert set(frame["impulse_bucket"]) <= set(range(10))
