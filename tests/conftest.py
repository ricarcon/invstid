from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

FIXTURES = Path(__file__).parent / "fixtures"
REFERENCE_DATASETS = ("futures", "equity_rth", "edge")


def load_reference(name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Synthetic input bars and the reference outputs recorded for them."""
    bars = pd.read_csv(FIXTURES / "reference" / f"{name}_input.csv.gz")
    reference = pd.read_csv(FIXTURES / "reference" / f"{name}_reference.csv.gz")
    bars["timestamp_utc"] = pd.to_datetime(bars["timestamp_utc"], utc=True)
    reference["timestamp_utc"] = pd.to_datetime(reference["timestamp_utc"], utc=True)
    return bars, reference


def assert_series_close(actual: pd.Series, expected: pd.Series, *, rtol: float = 1e-9, atol: float = 1e-9) -> None:
    """Equal NaN pattern and values within tolerance (booleans and labels compared exactly)."""
    actual = actual.reset_index(drop=True)
    expected = expected.reset_index(drop=True)
    assert len(actual) == len(expected)
    if pd.api.types.is_bool_dtype(actual) or pd.api.types.is_bool_dtype(expected):
        assert (actual.astype(bool) == expected.astype(bool)).all(), f"{actual.name}: boolean mismatch"
        return
    if not pd.api.types.is_numeric_dtype(actual) or not pd.api.types.is_numeric_dtype(expected):
        assert (actual.astype(str) == expected.astype(str)).all(), f"{actual.name}: label mismatch"
        return
    a = actual.to_numpy(dtype=float)
    e = expected.to_numpy(dtype=float)
    nan_a, nan_e = np.isnan(a), np.isnan(e)
    assert (nan_a == nan_e).all(), f"{actual.name}: NaN pattern differs at {np.flatnonzero(nan_a != nan_e)[:5]}"
    np.testing.assert_allclose(a[~nan_a], e[~nan_e], rtol=rtol, atol=atol, err_msg=str(actual.name))


@pytest.fixture(scope="session")
def bars() -> pd.DataFrame:
    from invstid import generate_ohlcv

    return generate_ohlcv(2_000, seed=11)
