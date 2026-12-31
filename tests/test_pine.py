"""Rolling primitives checked against plain-Python reference calculations."""

from __future__ import annotations

import math
import statistics

import numpy as np
import pandas as pd
import pytest

from invstid._pine import (
    ema_first_value_seed,
    ema_sma_seed,
    floor_max,
    percent_rank,
    rolling_mean,
    rolling_population_std,
    rolling_sum,
    zscore,
)

VALUES = [3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0, 5.0, 3.0, 5.0, 8.0]


def naive_ema(values, length, seed_with_sma):
    alpha = 2.0 / (length + 1.0)
    out, ema, seen = [], None, []
    for v in values:
        if v is None or math.isnan(v):
            out.append(math.nan if ema is None else ema)
            continue
        seen.append(v)
        if ema is None:
            if seed_with_sma:
                if len(seen) < length:
                    out.append(math.nan)
                    continue
                ema = sum(seen[:length]) / length
            else:
                ema = v
        else:
            ema = alpha * v + (1 - alpha) * ema
        out.append(ema)
    return out


def test_ema_first_value_seed_matches_recurrence():
    result = ema_first_value_seed(pd.Series(VALUES), 4)
    np.testing.assert_allclose(result, naive_ema(VALUES, 4, seed_with_sma=False), rtol=0, atol=1e-12)
    assert result.iloc[0] == VALUES[0]


def test_ema_sma_seed_matches_recurrence_and_warm_up():
    result = ema_sma_seed(pd.Series(VALUES), 4)
    assert result.iloc[:3].isna().all()
    assert result.iloc[3] == pytest.approx(sum(VALUES[:4]) / 4)
    np.testing.assert_allclose(result, naive_ema(VALUES, 4, seed_with_sma=True), rtol=0, atol=1e-12)


@pytest.mark.parametrize("func", [ema_first_value_seed, ema_sma_seed])
def test_ema_missing_values_carry_forward(func):
    values = [math.nan, 2.0, 4.0, math.nan, 6.0, 8.0, math.nan]
    result = func(pd.Series(values), 2)
    seed_with_sma = func is ema_sma_seed
    np.testing.assert_allclose(result, naive_ema(values, 2, seed_with_sma), equal_nan=True)
    assert result.iloc[3] == result.iloc[2]


def test_ema_sma_seed_too_short_is_all_nan():
    assert ema_sma_seed(pd.Series([1.0, 2.0]), 3).isna().all()


@pytest.mark.parametrize("func", [ema_first_value_seed, ema_sma_seed, rolling_mean, zscore, percent_rank])
@pytest.mark.parametrize("length", [0, -1, 2.5])
def test_invalid_length_rejected(func, length):
    with pytest.raises(ValueError):
        func(pd.Series(VALUES), length)


def test_rolling_statistics_match_statistics_module():
    s = pd.Series(VALUES)
    for i in range(len(VALUES)):
        window = VALUES[max(0, i - 4) : i + 1]
        if len(window) < 5:
            assert np.isnan(rolling_mean(s, 5).iloc[i])
            continue
        assert rolling_mean(s, 5).iloc[i] == pytest.approx(statistics.fmean(window))
        assert rolling_sum(s, 5).iloc[i] == pytest.approx(sum(window))
        assert rolling_population_std(s, 5).iloc[i] == pytest.approx(statistics.pstdev(window))
        expected_z = (VALUES[i] - statistics.fmean(window)) / statistics.pstdev(window)
        assert zscore(s, 5).iloc[i] == pytest.approx(expected_z)


def test_zscore_is_nan_on_flat_window():
    assert zscore(pd.Series([2.0] * 6), 3).isna().all()


def test_floor_max_keeps_missing():
    result = floor_max(pd.Series([0.5, math.nan, 3.0]), 1.0)
    assert result.iloc[0] == 1.0
    assert np.isnan(result.iloc[1])
    assert result.iloc[2] == 3.0


def test_percent_rank_hand_calculated():
    # Window of 3: [5] -> 100; [5, 1] -> 1 <= {1} of 2 -> 50; [5, 1, 3] -> 3 >= {1, 3} -> 66.7; [1, 3, 2] -> 66.7
    result = percent_rank(pd.Series([5.0, 1.0, 3.0, 2.0, math.nan, 9.0]), 3)
    np.testing.assert_allclose(
        result.to_numpy(), [100.0, 50.0, 200.0 / 3.0, 200.0 / 3.0, math.nan, 100.0], equal_nan=True
    )
