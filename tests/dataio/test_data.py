"""Provider interface, candle building, bar validation and aggregation."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

import invstid
from invstid.data import (
    Bar,
    BarProvider,
    BarValidationError,
    CandleBuilder,
    CSVBarProvider,
    FrameBarProvider,
    SyntheticBarProvider,
    aggregate_bars,
    build_candles,
    floor_to_grid,
    normalize_bars,
    price_on_grid,
    validate_bars,
)
from tests.conftest import FIXTURES

EXACT = {"float_precision": "round_trip"} if int(pd.__version__.split(".")[0]) < 3 else {}
REF = FIXTURES / "reference"


def _read(name: str) -> pd.DataFrame:
    frame = pd.read_csv(REF / f"{name}.csv.gz", **EXACT)
    frame["timestamp_utc"] = pd.to_datetime(frame["timestamp_utc"], utc=True, format="ISO8601")
    return frame


# --- equivalence with the original implementations -------------------------------------------


def test_candles_match_reference() -> None:
    trades = _read("data_trades_input")
    reference = _read("data_candles_reference")
    candles = build_candles(trades, 120)
    assert len(candles) == len(reference)
    assert (candles["timestamp_utc"] == reference["timestamp_utc"]).all()
    for column in ("open", "high", "low", "close", "volume"):
        np.testing.assert_array_equal(candles[column].to_numpy(), reference[column].to_numpy(), err_msg=column)


def test_aggregation_matches_reference() -> None:
    one_minute = _read("data_1m_input")
    reference = _read("data_2m_reference")
    two_minute = aggregate_bars(one_minute, 120, sum_columns=("trade_count",))
    assert (two_minute["timestamp_utc"] == reference["timestamp_utc"]).all()
    for column in ("open", "high", "low", "close", "volume", "trade_count", "bar_count"):
        np.testing.assert_array_equal(
            two_minute[column].to_numpy(dtype=float), reference[column].to_numpy(dtype=float), err_msg=column
        )


# --- candles ----------------------------------------------------------------------------------


def _ts(text: str) -> datetime:
    return pd.Timestamp(text, tz="UTC").to_pydatetime()


def test_candle_builder_emits_on_next_interval() -> None:
    builder = CandleBuilder(60)
    assert builder.on_trade(10.0, 1, _ts("2024-01-02 10:00:05")) is None
    assert builder.on_trade(11.0, 2, _ts("2024-01-02 10:00:30")) is None
    assert builder.on_trade(9.5, 3, _ts("2024-01-02 10:00:59.9")) is None
    candle = builder.on_trade(10.25, 4, _ts("2024-01-02 10:03:00"))  # skips two empty minutes
    assert candle == {
        "timestamp_utc": pd.Timestamp("2024-01-02 10:00", tz="UTC"),
        "open": 10.0,
        "high": 11.0,
        "low": 9.5,
        "close": 9.5,
        "volume": 6.0,
        "trades": 3,
    }
    last = builder.flush()
    assert last["timestamp_utc"] == pd.Timestamp("2024-01-02 10:03", tz="UTC") and last["trades"] == 1
    assert builder.flush() is None


def test_candle_builder_ignores_bad_trades() -> None:
    builder = CandleBuilder(60)
    for price in (None, float("nan"), float("inf"), "x"):
        assert builder.on_trade(price, 1, _ts("2024-01-02 10:00:00")) is None
    assert builder.on_trade(10.0, 1, None) is None
    assert builder.flush() is None
    with pytest.raises(ValueError):
        CandleBuilder(0)


def test_build_candles_include_last_and_columns() -> None:
    trades = pd.DataFrame(
        {
            "timestamp_utc": ["2024-01-02 10:00:01", "2024-01-02 10:01:01", "2024-01-02 10:01:02"],
            "price": [1.0, 2.0, 3.0],
            "size": [1, 1, 1],
        }
    )
    assert len(build_candles(trades, 60)) == 1
    full = build_candles(trades, 60, include_last=True)
    assert full["close"].tolist() == [1.0, 3.0] and full["trades"].tolist() == [1, 2]
    with pytest.raises(ValueError, match="Missing"):
        build_candles(trades.drop(columns="size"), 60)


def test_floor_to_grid() -> None:
    assert floor_to_grid("2024-01-02 10:03:59.9", 120) == pd.Timestamp("2024-01-02 10:02", tz="UTC")
    assert floor_to_grid(pd.Timestamp("2024-01-02 05:03", tz="America/New_York"), 3600) == pd.Timestamp(
        "2024-01-02 10:00", tz="UTC"
    )
    with pytest.raises(ValueError):
        floor_to_grid("2024-01-02", 0)


# --- validation and normalization ---------------------------------------------------------------


def _bars(**changes: object) -> pd.DataFrame:
    row = {"timestamp_utc": "2024-01-02 10:00", "open": 10.0, "high": 11.0, "low": 9.0, "close": 10.5, "volume": 5}
    row.update(changes)
    return pd.DataFrame([row])


@pytest.mark.parametrize(
    ("changes", "issue"),
    [
        ({"timestamp_utc": "2024-01-02 10:00:30"}, "boundary"),
        ({"timestamp_utc": None}, "timestamp"),
        ({"volume": -1}, "volume"),
        ({"volume": None}, "volume"),
        ({"open": 12.0}, "ohlc"),
        ({"close": 8.0}, "ohlc"),
        ({"high": None}, "ohlc"),
    ],
)
def test_validate_bars_reports_each_rule(changes: dict, issue: str) -> None:
    issues = validate_bars(_bars(**changes), 60)
    assert issues["issue"].tolist() == [issue]


def test_validate_incomplete_duplicate_and_grid() -> None:
    assert validate_bars(_bars(), 60, now="2024-01-02 10:01").empty
    assert validate_bars(_bars(), 60, now="2024-01-02 10:00:59")["issue"].tolist() == ["incomplete"]
    doubled = pd.concat([_bars(), _bars()], ignore_index=True)
    assert validate_bars(doubled, 60)["row"].tolist() == [1]
    assert validate_bars(_bars(close=10.3), 60, tick_size=0.25)["issue"].tolist() == ["off_grid"]
    assert validate_bars(_bars(), 60, tick_size=0.25).empty


def test_normalize_bars(bars: pd.DataFrame) -> None:
    shuffled = bars.sample(frac=1.0, random_state=0)
    clean = normalize_bars(shuffled, 300, tick_size=0.25)
    assert clean["timestamp_utc"].is_monotonic_increasing
    assert (clean["close_time_utc"] - clean["timestamp_utc"] == pd.Timedelta(minutes=5)).all()
    assert clean["volume"].dtype == float
    with pytest.raises(BarValidationError) as excinfo:
        normalize_bars(_bars(open=20.0), 60)
    assert excinfo.value.issues["issue"].tolist() == ["ohlc"]
    with pytest.raises(ValueError, match="Missing"):
        validate_bars(bars.drop(columns="volume"), 60)


def test_price_on_grid() -> None:
    assert price_on_grid(5000.25, 0.25) and not price_on_grid(5000.3, 0.25)
    assert price_on_grid(0.30000000000000004, 0.1)
    assert price_on_grid(3.14159, 0.0)


# --- aggregation --------------------------------------------------------------------------------


def test_aggregate_bars_rules(bars: pd.DataFrame) -> None:
    hourly = aggregate_bars(bars, 3600)
    first_hour = bars[bars["timestamp_utc"] < hourly["timestamp_utc"].iloc[1]]
    row = hourly.iloc[0]
    assert row["open"] == first_hour["open"].iloc[0] and row["close"] == first_hour["close"].iloc[-1]
    assert row["high"] == first_hour["high"].max() and row["low"] == first_hour["low"].min()
    assert row["volume"] == first_hour["volume"].sum() and row["bar_count"] == len(first_hour)
    assert ((hourly["timestamp_utc"].dt.minute == 0) & (hourly["timestamp_utc"].dt.second == 0)).all()
    assert hourly["bar_count"].sum() == len(bars)
    with pytest.raises(ValueError):
        aggregate_bars(bars, 0)


# --- providers ----------------------------------------------------------------------------------


def test_frame_provider_round_trip(bars: pd.DataFrame, tmp_path) -> None:
    provider = FrameBarProvider(bars)
    first = next(iter(provider.stream()))
    assert isinstance(first, Bar) and first.timestamp_utc == bars["timestamp_utc"].iloc[0]
    frame = provider.to_frame()
    pd.testing.assert_frame_equal(frame, bars.astype({"volume": float}), check_dtype=False)
    path = tmp_path / "bars.csv"
    bars.to_csv(path, index=False)
    assert len(CSVBarProvider(path).to_frame()) == len(bars)


def test_frame_provider_skips_missing_prices(bars: pd.DataFrame) -> None:
    gapped = bars.head(10).copy()
    gapped.loc[3, "close"] = np.nan
    assert len(list(FrameBarProvider(gapped).stream())) == 9


def test_synthetic_provider_matches_generator() -> None:
    frame = SyntheticBarProvider(50, seed=4).to_frame()
    expected = invstid.generate_ohlcv(50, seed=4)
    np.testing.assert_array_equal(frame["close"].to_numpy(), expected["close"].to_numpy())


def test_custom_provider() -> None:
    class Constant(BarProvider):
        def stream(self):
            for minute in range(3):
                ts = pd.Timestamp(datetime(2024, 1, 2, 10, minute, tzinfo=timezone.utc))
                yield Bar(ts, 1.0, 1.0, 1.0, 1.0, 0.0)

    frame = Constant().to_frame()
    assert len(frame) == 3 and normalize_bars(frame, 60)["close"].eq(1.0).all()
    with pytest.raises(TypeError):
        BarProvider()  # type: ignore[abstract]


def test_candle_builder_accepts_nanosecond_timestamps() -> None:
    builder = CandleBuilder(60)
    builder.on_trade(1.0, 1, pd.Timestamp("2024-01-02 10:00:00.000000001", tz="UTC"))
    candle = builder.on_trade(2.0, 1, pd.Timestamp("2024-01-02 10:01:00.000000001", tz="UTC"))
    assert candle["timestamp_utc"] == pd.Timestamp("2024-01-02 10:00", tz="UTC")
