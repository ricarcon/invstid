"""Mathematical equivalence with the original implementations.

``tests/fixtures/reference`` holds synthetic input bars and the outputs the
original (pre-release) implementation of each indicator produced for them,
recorded once at extraction with pandas 2.3. Matching them shows that
packaging, refactoring and renaming did not change any calculation. See
``tests/fixtures/README.md`` for the datasets and column mapping.
"""

from __future__ import annotations

import pandas as pd
import pytest

from invstid import (
    CumulativeStretchConfig,
    StretchConfig,
    add_crowding_features,
    add_cumulative_stretch_features,
    add_displacement_features,
    add_energy_features,
    add_eszs_features,
    add_stretch_features,
    add_vector_features,
)
from invstid.sessions import US_EQUITY_RTH
from tests.conftest import REFERENCE_DATASETS, assert_series_close, load_reference


def _stretch_config(dataset: str, **kwargs) -> StretchConfig:
    if dataset == "equity_rth":
        kwargs["session"] = US_EQUITY_RTH
    return StretchConfig(**kwargs)


def _compare(result: pd.DataFrame, reference: pd.DataFrame, columns: list[str]) -> None:
    assert (result["timestamp_utc"].to_numpy() == reference["timestamp_utc"].to_numpy()).all()
    for column in columns:
        assert_series_close(result[column], reference[column])


@pytest.mark.parametrize("dataset", REFERENCE_DATASETS)
def test_stretch_matches_reference(dataset: str) -> None:
    bars, reference = load_reference(dataset)
    result = add_stretch_features(bars, _stretch_config(dataset))
    _compare(
        result,
        reference,
        [
            "stretch_ema",
            "stretch_dist",
            "stretch_z_raw",
            "stretch_gap_z_daily",
            "stretch_bars_from_open",
            "stretch_gap_adjustment",
            "stretch_z_adjusted",
            "stretch_extreme_up",
            "stretch_extreme_down",
        ],
    )


@pytest.mark.parametrize("dataset", REFERENCE_DATASETS)
def test_cumulative_stretch_matches_reference(dataset: str) -> None:
    bars, reference = load_reference(dataset)
    config = CumulativeStretchConfig(stretch=_stretch_config(dataset, ema_length=50, window_size=200))
    result = add_cumulative_stretch_features(bars, config)
    _compare(result, reference, ["cumulative_stretch_base_z", "cumulative_stretch", "average_stretch"])


@pytest.mark.parametrize("dataset", REFERENCE_DATASETS)
def test_eszs_matches_reference(dataset: str) -> None:
    bars, reference = load_reference(dataset)
    _compare(add_eszs_features(bars), reference, ["eszs_z_adjusted"])


@pytest.mark.parametrize("dataset", REFERENCE_DATASETS)
def test_vector_matches_reference(dataset: str) -> None:
    bars, reference = load_reference(dataset)
    _compare(
        add_vector_features(bars),
        reference,
        [
            "vector_velocity_bps_raw",
            "vector_velocity_bps",
            "vector_acceleration_bps",
            "vector_force_z",
            "vector_direction",
            "vector_motion",
            "vector_thrust",
            "vector_stress",
            "vector_state",
        ],
    )


@pytest.mark.parametrize("dataset", REFERENCE_DATASETS)
def test_energy_matches_reference(dataset: str) -> None:
    bars, reference = load_reference(dataset)
    _compare(
        add_energy_features(bars),
        reference,
        [
            "energy_close_location",
            "energy_delta_volume",
            "energy_flow_pressure",
            "energy_impulse_z",
            "energy_net",
            "energy_z",
            "energy_smooth",
            "energy_extreme_positive",
            "energy_extreme_negative",
        ],
    )


@pytest.mark.parametrize("dataset", REFERENCE_DATASETS)
def test_crowding_matches_reference(dataset: str) -> None:
    bars, reference = load_reference(dataset)
    _compare(
        add_crowding_features(bars),
        reference,
        [
            "crowding_rolling_cvd",
            "crowding_smoothed_cvd",
            "crowding_percentile",
            "crowding_zscore",
            "crowding_roc",
            "crowding_accel",
            "crowding_accel_slope",
            "crowding_state",
        ],
    )


@pytest.mark.parametrize("dataset", REFERENCE_DATASETS)
def test_displacement_matches_reference(dataset: str) -> None:
    bars, reference = load_reference(dataset)
    _compare(
        add_displacement_features(bars),
        reference,
        ["displacement", "displacement_z", "displacement_z_signed", "displacement_direction"],
    )
