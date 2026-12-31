"""Leg detection, outcomes, features and predictors.

The reference tests compare with outputs of the original (pre-release)
prediction methods on synthetic ZigZag legs; see ``tests/fixtures/README.md``.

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

import invstid
from invstid.legs import (
    BucketedLegPredictor,
    BucketSpec,
    DirectionBuckets,
    KNNLegPredictor,
    NoEligibleNeighborsError,
    QuantileBuckets,
    ThresholdBuckets,
    UnconditionalLegPredictor,
    UnseenBucketError,
    leg_features,
    next_leg_outcomes,
    summarize_outcomes,
    zigzag_legs,
)
from tests.conftest import FIXTURES

EXACT = {"float_precision": "round_trip"} if int(pd.__version__.split(".")[0]) < 3 else {}
REF = FIXTURES / "reference"
DISTANCE = (
    "lag0_magnitude_normalized",
    "lag0_ratio",
    "lag1_magnitude_normalized",
    "lag1_ratio",
    "lag2_ratio",
    "lag0_duration_bars",
)
SUMMARY = [
    "support",
    "reversal_probability",
    "continuation_probability",
    *[f"{n}_{q}" for n in ("magnitude", "magnitude_normalized", "duration_bars") for q in ("p25", "p50", "p75")],
]


def _read(name: str) -> pd.DataFrame:
    return pd.read_csv(REF / f"{name}.csv.gz", **EXACT)


@pytest.fixture(scope="module")
def legs() -> pd.DataFrame:
    frame = _read("legs_input")
    for column in ("start_time", "end_time", "confirm_time"):
        frame[column] = pd.to_datetime(frame[column], utc=True)
    return frame


@pytest.fixture(scope="module")
def history(legs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    features = leg_features(legs, depth=3)
    outcomes = next_leg_outcomes(legs)
    return features, features.iloc[:-1], outcomes.iloc[:-1]


def _assert_summary(prediction, expected: pd.Series) -> None:
    actual = prediction.as_dict()
    assert actual["support"] == expected["support"]
    for name in SUMMARY[1:]:
        assert actual[name] == pytest.approx(expected[name], rel=1e-9, abs=1e-12, nan_ok=True), name
    for q in ("p25", "p50", "p75"):
        seconds = actual[f"duration_{q}"].total_seconds()
        assert seconds == pytest.approx(expected[f"duration_{q}"].total_seconds(), abs=1e-6)


def _durations(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    for q in ("p25", "p50", "p75"):
        frame[f"duration_{q}"] = pd.to_timedelta(frame[f"duration_{q}"])
    return frame


# --- equivalence with the original implementation ------------------------------------------------


def test_outcomes_match_reference(legs: pd.DataFrame) -> None:
    reference = _read("legs_outcomes_reference")
    outcomes = next_leg_outcomes(legs).iloc[:-1].reset_index(drop=True)
    assert (outcomes["reversal"].astype(bool) == reference["reversal"]).all()
    assert (outcomes["next_direction"] == reference["next_direction"]).all()
    for column in ("magnitude", "magnitude_normalized", "magnitude_relative", "duration_bars"):
        np.testing.assert_array_equal(outcomes[column].to_numpy(), reference[column].to_numpy(), err_msg=column)
    np.testing.assert_array_equal(outcomes["duration"].dt.total_seconds(), reference["duration_seconds"])
    expected_extreme = reference["new_extreme"].map({True: True, False: False, "True": True, "False": False})
    assert outcomes["new_extreme"].isna().tolist() == expected_extreme.isna().tolist()
    defined = outcomes["new_extreme"].notna()
    assert (outcomes.loc[defined, "new_extreme"].astype(bool) == expected_extreme[defined].astype(bool)).all()


def test_unconditional_and_bucketed_match_reference(history) -> None:
    features, train_features, train_outcomes = history
    reference = _durations(_read("legs_bucketed_reference"))
    unconditional = UnconditionalLegPredictor.fit(train_outcomes).predict()
    _assert_summary(unconditional, reference[reference["leg"] == -2].iloc[0])
    bucketed = BucketedLegPredictor.fit(
        train_features,
        train_outcomes,
        [
            BucketSpec("lag0_direction", DirectionBuckets()),
            BucketSpec("lag0_ratio", ThresholdBuckets(1.0, "contraction", "expansion")),
            BucketSpec("lag0_magnitude_normalized", QuantileBuckets((1 / 3, 2 / 3), ("low", "medium", "high"))),
        ],
    )
    cuts = reference[reference["leg"] == -1].iloc[0]
    assert bucketed.specs[2].strategy.cutpoints == (cuts["cut0"], cuts["cut1"])
    per_leg = reference[reference["leg"] >= 0].set_index("leg")
    for i in range(len(features)):
        expected = per_leg.loc[i]
        if expected["support"] == 0:
            with pytest.raises(UnseenBucketError):
                bucketed.predict(features.iloc[i])
        else:
            _assert_summary(bucketed.predict(features.iloc[i]), expected)


@pytest.mark.parametrize(
    ("k", "overlap", "weighting"),
    [(15, 0.5, "uniform"), (40, 0.75, "uniform"), (15, 0.5, "inverse_distance"), (60, 1.0, "inverse_distance")],
)
def test_knn_matches_reference(history, k: int, overlap: float, weighting: str) -> None:
    _, train_features, train_outcomes = history
    queries = _read("legs_queries")
    reference = _durations(_read("legs_knn_reference"))
    reference = reference[
        (reference["k"] == k) & (reference["min_overlap_fraction"] == overlap) & (reference["weighting"] == weighting)
    ].set_index("query")
    knn = KNNLegPredictor.fit(
        train_features, train_outcomes, DISTANCE, k=k, min_overlap_fraction=overlap, weighting=weighting
    )
    for qi in range(len(queries)):
        if qi not in reference.index:
            with pytest.raises(NoEligibleNeighborsError):
                knn.predict(queries.iloc[qi])
            continue
        expected = reference.loc[qi]
        prediction = knn.predict(queries.iloc[qi])
        _assert_summary(prediction, expected)
        assert list(prediction.neighbors["position"]) == [int(x) for x in expected["neighbors"].split()]
        expected_distances = [float(x) for x in expected["distances"].split()]
        assert list(prediction.neighbors["distance"]) == pytest.approx(expected_distances, rel=1e-9, abs=1e-12)


# --- ZigZag -------------------------------------------------------------------------------------


def _bars(highs, lows=None) -> pd.DataFrame:
    highs = np.asarray(highs, dtype=float)
    lows = highs if lows is None else np.asarray(lows, dtype=float)
    return pd.DataFrame(
        {
            "timestamp_utc": pd.date_range("2024-01-02", periods=len(highs), freq="min", tz="UTC"),
            "open": (highs + lows) / 2,
            "high": highs,
            "low": lows,
            "close": (highs + lows) / 2,
            "volume": 1.0,
        }
    )


def test_zigzag_points_on_closes() -> None:
    closes = [10, 11, 12, 11.5, 10, 9, 9.5, 11, 12, 13, 12]
    legs = zigzag_legs(_bars(closes), 2.0, units="points", use_high_low=False)
    # Low 10 (bar 0) is confirmed at bar 2 (12 >= 10 + 2), high 12 (bar 2) at bar 4 (10 <= 12 - 2),
    # low 9 (bar 5) at bar 7 (11 >= 9 + 2); the rise to 13 is not confirmed.
    assert legs[["direction", "start_bar", "end_bar", "confirm_bar"]].values.tolist() == [
        ["up", 0, 2, 4],
        ["down", 2, 5, 7],
    ]
    assert legs.loc[1, "displacement"] == -3.0 and legs.loc[1, "duration_bars"] == 3


def test_zigzag_percent_alternates_and_confirms_later(bars: pd.DataFrame) -> None:
    legs = zigzag_legs(bars, 0.003)
    assert len(legs) > 10
    assert (legs["direction"].iloc[1:].to_numpy() != legs["direction"].iloc[:-1].to_numpy()).all()
    assert (legs["confirm_bar"] > legs["end_bar"]).all()
    assert (legs["start_bar"].iloc[1:].to_numpy() == legs["end_bar"].iloc[:-1].to_numpy()).all()
    up = legs["direction"] == "up"
    assert (legs.loc[up, "end_price"].to_numpy() == bars["high"].to_numpy()[legs.loc[up, "end_bar"]]).all()
    assert (legs.loc[~up, "end_price"].to_numpy() == bars["low"].to_numpy()[legs.loc[~up, "end_bar"]]).all()
    # Each confirmed pivot was reversed by at least the threshold.
    confirm_lows = bars["low"].to_numpy()[legs.loc[up, "confirm_bar"]]
    assert (confirm_lows <= legs.loc[up, "end_price"].to_numpy() * (1 - 0.003)).all()


def test_zigzag_extension_takes_precedence() -> None:
    # Bar 2 makes a new high (106) and a low (100) more than 2 points below it: the extension
    # counts first, so the high is confirmed only by bar 4.
    highs = [100, 103, 106, 105, 104.5, 106]
    lows = [100, 101, 100, 104.5, 103, 105]
    legs = zigzag_legs(_bars(highs, lows), 2.0, units="points")
    assert legs[["direction", "start_bar", "end_bar", "confirm_bar"]].values.tolist() == [
        ["up", 0, 2, 4],
        ["down", 2, 4, 5],
    ]


def test_zigzag_start_up_tie_prefers_the_high() -> None:
    # Bar 2 sets both the running high and the running low; bar 3 reverses both. The high wins the tie.
    legs = zigzag_legs(_bars([100, 101, 103, 102.0, 102], [100, 100.5, 99, 100.0, 101]), 0.02)
    assert legs[["direction", "start_bar", "end_bar", "confirm_bar"]].values.tolist() == [["down", 2, 3, 4]]


def test_zigzag_scale_and_validation(bars: pd.DataFrame) -> None:
    with_atr = invstid.add_atr_features(bars)
    legs = zigzag_legs(with_atr, 0.003, scale="atr")
    expected = with_atr["atr"].to_numpy()[legs["confirm_bar"]]
    np.testing.assert_array_equal(legs["scale"].to_numpy(), expected)
    with pytest.raises(ValueError):
        zigzag_legs(bars, 0)
    with pytest.raises(ValueError):
        zigzag_legs(bars, 0.01, units="atr")
    gapped = bars.copy()
    gapped.loc[3, "low"] = np.nan
    with pytest.raises(ValueError, match="missing"):
        zigzag_legs(gapped, 0.01)


# --- outcomes and features ----------------------------------------------------------------------


def _toy_legs() -> pd.DataFrame:
    prices = [100.0, 110.0, 104.0, 112.0, 95.0, 101.0]
    rows = []
    for i in range(len(prices) - 1):
        start, end = prices[i], prices[i + 1]
        rows.append(
            {
                "direction": "up" if end > start else "down",
                "start_price": start,
                "end_price": end,
                "magnitude": abs(end - start),
                "duration_bars": 2 + i,
                "confirm_bar": 10 * (i + 1),
                "scale": 2.0,
            }
        )
    return pd.DataFrame(rows)


def test_next_leg_outcomes_definitions() -> None:
    legs = _toy_legs()
    out = next_leg_outcomes(legs)
    # leg 0 up 100->110, next 110->104 stays above 100: no reversal; leg 1 down 110->104, next 104->112
    # passes 110: reversal; leg 2 up 104->112, next 112->95 passes 104: reversal; leg 3, next 95->101: no
    assert out["reversal"].tolist()[:4] == [False, True, True, False]
    assert out["reversal"].isna().tolist() == [False] * 4 + [True]
    assert out.loc[2, "magnitude"] == 17.0 and out.loc[2, "magnitude_relative"] == 17.0 / 8.0
    assert out.loc[2, "magnitude_normalized"] == 8.5 and out.loc[2, "known_at_bar"] == 40
    # new extreme: leg 1's successor ends at 112 > 110 (higher high); leg 0 has no predecessor
    assert pd.isna(out.loc[0, "new_extreme"]) and bool(out.loc[1, "new_extreme"])
    assert bool(out.loc[2, "new_extreme"])  # 95 < 104: lower low
    assert "duration" not in out.columns


def test_leg_features_lags() -> None:
    legs = _toy_legs()
    features = leg_features(legs, depth=2)
    assert features.loc[2, "lag0_direction"] == 1.0 and features.loc[2, "lag1_direction"] == -1.0
    assert features.loc[2, "lag0_ratio"] == 8.0 / 6.0 and features.loc[2, "lag1_magnitude"] == 6.0
    assert features.loc[2, "lag1_magnitude_normalized"] == 3.0
    assert features.iloc[0][["lag1_magnitude", "lag0_ratio"]].isna().all()
    with pytest.raises(ValueError):
        leg_features(legs, depth=0)
    same = legs.copy()
    same.loc[1, "direction"] = "up"
    with pytest.raises(ValueError, match="alternate"):
        next_leg_outcomes(same)


# --- predictors ---------------------------------------------------------------------------------


def test_summarize_outcomes_weighted_and_validation() -> None:
    outcomes = next_leg_outcomes(_toy_legs()).iloc[:-1]
    plain = summarize_outcomes(outcomes)
    assert plain.reversal_probability == 0.5 and plain.support == 4
    assert plain.magnitude.p50 == float(np.quantile(outcomes["magnitude"], 0.5))
    equal = summarize_outcomes(outcomes, [0.25] * 4)
    assert equal.magnitude == plain.magnitude and equal.reversal_probability == plain.reversal_probability
    skewed = summarize_outcomes(outcomes, [0.1, 0.1, 0.7, 0.1])
    assert skewed.reversal_probability == pytest.approx(0.8)
    with pytest.raises(ValueError, match="sum to 1"):
        summarize_outcomes(outcomes, [0.5] * 4)
    with pytest.raises(ValueError, match="without an outcome"):
        summarize_outcomes(next_leg_outcomes(_toy_legs()))


def test_bucketed_table_and_unseen(history) -> None:
    _, train_features, train_outcomes = history
    model = BucketedLegPredictor.fit(train_features, train_outcomes, [BucketSpec("lag0_direction", DirectionBuckets())])
    table = model.table()
    assert set(table["lag0_direction"]) == {"up", "down"}
    assert table["support"].sum() == len(train_outcomes)
    with pytest.raises(UnseenBucketError):
        model.predict({"lag0_direction": float("nan")})
    with pytest.raises(ValueError):
        model.predict({"lag0_direction": math.inf})
    with pytest.raises(ValueError):
        QuantileBuckets().bucket(1.0)


def test_knn_zero_distance_and_validation(history) -> None:
    _, train_features, train_outcomes = history
    knn = KNNLegPredictor.fit(train_features, train_outcomes, DISTANCE, k=10, weighting="inverse_distance")
    exact = knn.predict(train_features.iloc[100])
    assert (exact.neighbors["distance"] == 0.0).all() and exact.neighbors["weight"].sum() == pytest.approx(1.0)
    uniform = KNNLegPredictor.fit(train_features, train_outcomes, DISTANCE, k=10).predict(train_features.iloc[100])
    assert uniform.support == 10 and uniform.method == "knn"
    for bad in ({"k": 0}, {"weighting": "x"}, {"min_overlap_fraction": 0.0}, {"epsilon": 0.0}):
        with pytest.raises(ValueError):
            KNNLegPredictor.fit(train_features, train_outcomes, DISTANCE, **bad)
    with pytest.raises(ValueError, match="same index"):
        KNNLegPredictor.fit(train_features.iloc[1:], train_outcomes, DISTANCE)
