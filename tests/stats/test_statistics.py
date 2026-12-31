"""Independent checks of invstid.stats: hand-worked cases, brute force and properties."""

from __future__ import annotations

import math
import statistics as pystats

import numpy as np
import pandas as pd
import pytest

import invstid
from invstid import stats

# ---------------------------------------------------------------- distribution


@pytest.mark.parametrize("n", [1, 2, 3, 4, 9, 50])
def test_equal_weights_reproduce_numpy_quantiles(n):
    values = np.random.default_rng(n).normal(size=n).round(1)
    for q in np.linspace(0, 1, 21):
        assert math.isclose(stats.weighted_quantile(values, np.ones(n), q), np.quantile(values, q), abs_tol=1e-12)


def test_weighted_quantile_hand_worked():
    # Sorted values 10, 20, 30 with weights 0.5, 0.25, 0.25: C = 0.5, 0.75, 1;
    # positions p_i = (3 C_i - 1) / 2 = 0.25, 0.625, 1.
    v, w = [30, 10, 20], [0.25, 0.5, 0.25]
    assert stats.weighted_quantile(v, w, 0.1) == 10  # below p_0: clamp to the minimum
    assert stats.weighted_quantile(v, w, 0.25) == 10
    assert math.isclose(stats.weighted_quantile(v, w, 0.4375), 15.0)  # halfway between 0.25 and 0.625
    assert math.isclose(stats.weighted_quantile(v, w, 0.8125), 25.0)
    assert stats.weighted_quantile(v, w, 1.0) == 30
    # Unnormalized weights give the same answer.
    assert stats.weighted_quantile(v, [2, 4, 2], 0.4375) == stats.weighted_quantile(v, w, 0.4375)


@pytest.mark.parametrize(
    ("values", "weights", "q"),
    [([], [], 0.5), ([1, 2], [1], 0.5), ([1, 2], [1, 0], 0.5), ([1, np.nan], [1, 1], 0.5), ([1, 2], [1, 1], 1.5)],
)
def test_quantile_validation(values, weights, q):
    with pytest.raises(ValueError):
        stats.weighted_quantile(values, weights, q)


def test_describe_distribution_independent():
    x = np.random.default_rng(3).standard_t(5, size=400)
    d = stats.describe_distribution(x)
    mean, sd = pystats.fmean(x), pystats.stdev(x)
    m3 = sum((v - mean) ** 3 for v in x) / len(x)
    m4 = sum((v - mean) ** 4 for v in x) / len(x)
    assert math.isclose(d["mean"], mean, rel_tol=1e-12)
    assert math.isclose(d["std"], sd, rel_tol=1e-12)
    assert math.isclose(d["skewness"], m3 / sd**3, rel_tol=1e-9)
    assert math.isclose(d["excess_kurtosis"], m4 / sd**4 - 3, rel_tol=1e-9)
    assert d["within_1sd"] == sum(abs(v - mean) <= sd for v in x) / len(x)
    assert d["excess_kurtosis"] > 0  # Student t is heavy-tailed


def test_describe_distribution_degenerate():
    assert stats.describe_distribution([2.0])["std"] is None
    d = stats.describe_distribution([2.0, 2.0, 2.0])
    assert d["std"] == 0.0 and d["skewness"] is None


# ---------------------------------------------------------------- forward outcomes


def test_forward_outcomes_against_loop():
    bars = invstid.generate_ohlcv(300, seed=8)
    out = stats.add_forward_outcomes(bars, [3], threshold=0.001)
    c, h, lo = bars["close"].to_numpy(), bars["high"].to_numpy(), bars["low"].to_numpy()
    for t in range(len(bars)):
        if t + 3 >= len(bars):
            assert pd.isna(out.at[t, "forward_return_3"]) and pd.isna(out.at[t, "forward_label_3"])
            continue
        ret = c[t + 3] / c[t] - 1
        assert out.at[t, "forward_return_3"] == ret
        assert out.at[t, "forward_label_3"] == (1 if ret > 0.001 else -1 if ret < -0.001 else 0)
        assert out.at[t, "forward_mfe_3"] == max(h[t + 1 : t + 4]) / c[t] - 1
        assert out.at[t, "forward_mae_3"] == min(lo[t + 1 : t + 4]) / c[t] - 1


def test_forward_outcomes_do_not_mutate_and_validate():
    bars = invstid.generate_ohlcv(50, seed=1)
    before = bars.copy()
    stats.add_forward_outcomes(bars, (1, 2))
    pd.testing.assert_frame_equal(bars, before)
    for bad in (0, -1, 1.5, True):
        with pytest.raises(ValueError):
            stats.add_forward_outcomes(bars, bad)
    with pytest.raises(ValueError):
        stats.add_forward_outcomes(bars, 2, threshold=-0.1)


# ---------------------------------------------------------------- conditional


def test_conditional_outcomes_against_groupby():
    rng = np.random.default_rng(2)
    cond = pd.Series(rng.normal(size=500), name="z")
    outcome = pd.Series(rng.normal(size=500))
    outcome[::17] = np.nan
    table = stats.conditional_outcomes(cond, outcome, bins=[-np.inf, -1, 0, 1, np.inf])
    frame = pd.DataFrame({"c": cond, "o": outcome}).dropna()
    key = pd.cut(frame["c"], [-np.inf, -1, 0, 1, np.inf], right=False)
    grouped = frame.groupby(key, observed=False)["o"]
    np.testing.assert_allclose(table["mean"], grouped.mean(), rtol=1e-12)
    np.testing.assert_allclose(table["std"], grouped.std(ddof=1), rtol=1e-12)
    assert table["count"].tolist() == grouped.size().tolist()
    assert table.index.name == "z"


def test_conditional_outcomes_left_closed_and_empty_buckets():
    table = stats.conditional_outcomes([0.0, 1.0, 1.0], [1.0, 2.0, 4.0], bins=[0, 1, 2, 3])
    assert table["count"].tolist() == [1, 2, 0]
    assert np.isnan(table["std"].iloc[0]) and table["mean"].iloc[1] == 3.0


def test_threshold_transitions_hand_worked():
    z = [-2.5, -3.0, -2.0, -1.0, 2.5, 2.5, 1.0]
    t = stats.threshold_transitions(z, lower=[-2.0], upper=[2.0])
    lower = t.loc[("lower", -2.0)]
    # Pairs from -2.5, -3.0, -2.0: deeper, revert, revert.
    assert lower["count"] == 3
    assert math.isclose(lower["p_deeper"], 1 / 3) and math.isclose(lower["p_revert"], 2 / 3)
    upper = t.loc[("upper", 2.0)]
    # Pairs from 2.5 -> 2.5 (equal) and 2.5 -> 1.0 (revert).
    assert upper["count"] == 2 and upper["p_equal"] == 0.5 and upper["avg_delta"] == -0.75


def test_excursions_hand_worked():
    z = pd.Series([-2.5, -1.0, -2.0, -2.6, -1.5, 0.0, -2.1, -2.2])
    e = stats.excursions(z, -2.0, "below")
    # The opening value is already beyond the threshold: its start is unobserved.
    assert e[["start", "end", "length"]].values.tolist() == [[2, 3, 2], [6, 7, 2]]
    assert e["min_value"].tolist() == [-2.6, -2.2]
    assert e["open_at_end"].tolist() == [False, True]
    with pytest.raises(ValueError):
        stats.excursions(z, 0, "sideways")


def test_run_hazard_hand_worked():
    h = stats.run_hazard([1, 1, 2, 3, 3, 3])
    assert h["survival"].tolist() == [1.0, 4 / 6, 3 / 6]
    assert h["hazard"].tolist() == [2 / 6, 0.25, 1.0]
    with pytest.raises(ValueError):
        stats.run_hazard([1, 0])


# ---------------------------------------------------------------- effect sizes


def _brute_dominance(a, b):
    gt = sum(x > y for x in a for y in b)
    lt = sum(x < y for x in a for y in b)
    return gt / (len(a) * len(b)), lt / (len(a) * len(b))


def test_cliffs_delta_and_superiority_brute_force():
    rng = np.random.default_rng(9)
    a, b = rng.integers(0, 10, 60).astype(float), rng.integers(0, 12, 45).astype(float)
    gt, lt = _brute_dominance(a, b)
    assert math.isclose(stats.cliffs_delta(a, b), gt - lt, abs_tol=1e-15)
    assert math.isclose(stats.probability_of_superiority(a, b), gt + (1 - gt - lt) / 2, abs_tol=1e-15)
    assert stats.cliffs_delta(a, b) == -stats.cliffs_delta(b, a)


def test_cohens_d_and_hedges_g():
    a, b = [1.0, 2.0, 3.0, 4.0], [0.0, 1.0, 2.0]
    pooled = math.sqrt((3 * pystats.variance(a) + 2 * pystats.variance(b)) / 5)
    d = (pystats.fmean(a) - pystats.fmean(b)) / pooled
    assert math.isclose(stats.cohens_d(a, b), d)
    j = math.gamma(2.5) / (math.sqrt(2.5) * math.gamma(2.0))
    assert math.isclose(stats.hedges_g(a, b), d * j)
    assert abs(j - (1 - 3 / (4 * 5 - 1))) < 0.01  # close to the usual approximation
    # One-sample form against a reference value.
    assert math.isclose(stats.cohens_d(a, reference=1.0), (2.5 - 1.0) / pystats.stdev(a))
    assert math.isnan(stats.cohens_d([1.0, 1.0], [1.0, 1.0]))


# ---------------------------------------------------------------- bootstrap


@pytest.mark.parametrize("method", ["iid", "moving", "circular", "stationary"])
def test_bootstrap_indices_shape_range_and_seed(method):
    a = stats.bootstrap_indices(100, method, 7, seed=4)
    b = stats.bootstrap_indices(100, method, 7, seed=4)
    assert a.shape == (100,) and a.min() >= 0 and a.max() < 100
    np.testing.assert_array_equal(a, b)


def test_moving_blocks_are_contiguous():
    idx = stats.bootstrap_indices(100, "moving", 10, seed=1)
    blocks = idx.reshape(10, 10)
    assert (np.diff(blocks, axis=1) == 1).all()


def test_stationary_mean_block_length():
    idx = stats.bootstrap_indices(200_000, "stationary", 8, seed=2)
    breaks = np.count_nonzero(np.diff(idx) != 1)
    assert 7.5 < len(idx) / (breaks + 1) < 8.5


def test_bootstrap_ci_iid_mean_matches_normal_theory():
    x = np.random.default_rng(11).normal(0.3, 2.0, 400)
    res = stats.bootstrap_ci(x, method="iid", n_resamples=4000, seed=5)
    se = x.std(ddof=1) / math.sqrt(len(x))
    assert res.estimate == x.mean()
    assert abs(res.standard_error - se) / se < 0.08
    assert abs((res.upper - res.lower) - 2 * 1.96 * se) / (2 * 1.96 * se) < 0.1
    assert res.lower < res.estimate < res.upper and res.excludes(0.0)


def test_block_bootstrap_widens_interval_for_dependent_data():
    rng = np.random.default_rng(12)
    e = rng.normal(size=3000)
    x = np.empty_like(e)
    x[0] = e[0]
    for t in range(1, len(e)):
        x[t] = 0.8 * x[t - 1] + e[t]
    iid = stats.bootstrap_ci(x, method="iid", n_resamples=500, seed=1)
    block = stats.bootstrap_ci(x, method="stationary", block_length=50, n_resamples=500, seed=1)
    # The long-run standard error of an AR(1) mean is sqrt((1 + phi) / (1 - phi)) = 3 times the iid one.
    assert block.standard_error > 2.2 * iid.standard_error


def test_bootstrap_difference_and_dataframe_statistic():
    rng = np.random.default_rng(13)
    a, b = rng.normal(1.0, 1, 300), rng.normal(0.0, 1, 200)
    res = stats.bootstrap_difference(a, b, method="iid", n_resamples=1000, seed=3)
    assert res.estimate == a.mean() - b.mean() and res.lower > 0
    frame = pd.DataFrame({"x": a[:200], "y": b})
    corr = stats.bootstrap_ci(frame, lambda f: f["x"].corr(f["y"]), n_resamples=200, seed=1)
    assert corr.lower <= corr.estimate <= corr.upper


def test_block_length_sensitivity_and_validation():
    x = np.random.default_rng(1).normal(size=200)
    table = stats.block_length_sensitivity(x, n_resamples=100, seed=2)
    assert list(table.index) == [1, 6, 12, 24]
    for kwargs in ({"confidence": 1.0}, {"n_resamples": 1}, {"method": "magic"}, {"block_length": 0}):
        with pytest.raises(ValueError):
            stats.bootstrap_ci(x, **kwargs)
    with pytest.raises(ValueError):
        stats.bootstrap_ci([1.0, np.nan])


# ---------------------------------------------------------------- experiment design


def test_holdout_split_with_gap():
    train, test = stats.holdout_split(100, 0.2, gap=5)
    assert train.tolist() == list(range(75)) and test.tolist() == list(range(80, 100))
    with pytest.raises(ValueError):
        stats.holdout_split(10, 0.5, gap=6)


def test_walk_forward_splits_are_chronological_and_disjoint():
    splits = list(stats.walk_forward_splits(120, 4, gap=3))
    assert len(splits) == 4
    for train, test in splits:
        assert train.max() + 3 < test.min()
    tests = np.concatenate([t for _, t in splits])
    assert len(np.unique(tests)) == len(tests) and tests.max() == 119
    rolling = list(stats.walk_forward_splits(120, 4, gap=3, expanding=False, min_train_size=20))
    assert all(len(train) == 20 for train, _ in rolling)


def test_fingerprint_and_experiment_record_round_trip(tmp_path):
    bars = invstid.generate_ohlcv(200, seed=1)
    assert stats.fingerprint(bars) == stats.fingerprint(bars.copy())
    changed = bars.copy()
    changed.loc[5, "close"] += 0.25
    assert stats.fingerprint(changed) != stats.fingerprint(bars)
    record = stats.ExperimentRecord.create("demo", seed=7, parameters={"h": 5}, data={"bars": bars})
    record.add_result("mean", np.float64(0.5))
    path = record.save(tmp_path / "run.json")
    loaded = stats.ExperimentRecord.load(path)
    assert loaded == record
    assert loaded.matches_data("bars", bars) and not loaded.matches_data("bars", changed)
    assert loaded.versions["invstid"] == invstid.__version__
    np.testing.assert_array_equal(loaded.rng().normal(size=3), np.random.default_rng(7).normal(size=3))


# ---------------------------------------------------------------- profiling and plotting


def test_profile_indicator_on_synthetic_data():
    bars = invstid.add_indicators(invstid.generate_ohlcv(3000, seed=6), ["stretch"])
    profile = stats.profile_indicator(
        bars, "stretch_z_adjusted", horizons=(1, 5), bootstrap=True, n_resamples=100, seed=1
    )
    assert set(profile.forward) == {1, 5} and set(profile.intervals) == {1, 5}
    assert profile.forward[5]["count"].sum() == bars["stretch_z_adjusted"].notna().sum() - 5
    assert profile.autocorrelation.loc[1] > 0.5
    assert "Profile of stretch_z_adjusted" in profile.summary()
    with pytest.raises(ValueError):
        stats.profile_indicator(bars, "missing")


def test_stats_figures(tmp_path):
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    from invstid.stats.plotting import plot_bootstrap, plot_conditional_outcomes, plot_distribution

    x = np.random.default_rng(1).normal(size=300)
    table = stats.conditional_outcomes(x, x + 1, bins=[-np.inf, 0, np.inf])
    figs = [
        plot_distribution(x),
        plot_conditional_outcomes(table),
        plot_bootstrap(stats.bootstrap_ci(x, n_resamples=100, seed=1)),
    ]
    for i, fig in enumerate(figs):
        fig.savefig(tmp_path / f"{i}.png")
        assert (tmp_path / f"{i}.png").read_bytes()[:4] == b"\x89PNG"
