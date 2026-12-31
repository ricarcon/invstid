"""SignalStrategy, transaction costs and performance measurement."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

import invstid
from invstid.simulation import (
    CostModel,
    SignalStrategy,
    apply_costs,
    drawdown,
    equity_curve,
    execution_metrics,
    execution_records_to_dataframe,
    optimistic_target_tie_break,
    performance_summary,
    trades_to_dataframe,
)


@pytest.fixture(scope="module")
def market():
    return invstid.generate_ohlcv(3000, seed=5)


def crossing_signal(fast: int = 10, slow: int = 40):
    def signal(bars: pd.DataFrame) -> pd.Series:
        f = bars["close"].ewm(span=fast, adjust=False).mean()
        s = bars["close"].ewm(span=slow, adjust=False).mean()
        return np.sign(f - s).where(bars.index >= slow, 0)

    return signal


def reference_simulation(bars, signal, distance, target_r, hold, minutes, one_at_a_time=True):
    """Independent plain-Python model of the SignalStrategy contract."""
    o, h, low, c = (bars[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close"))
    t = bars["timestamp_utc"]
    step = pd.Timedelta(minutes=minutes)
    sig = np.nan_to_num(np.sign(signal(bars).to_numpy(dtype=float)))
    trades, open_until, previous = [], None, 0.0
    for i, s in enumerate(sig):
        fire = s != 0 and s != previous
        previous = s
        if not fire or i + 1 >= len(bars):
            continue
        detected = t.iloc[i] + step
        if one_at_a_time and open_until is not None and detected < open_until:
            continue
        entry = c[i]
        stop, target = entry - s * distance, entry + s * target_r * distance
        result = None
        for j in range(i + 1, min(i + hold, len(bars) - 1) + 1):
            fav, adv = (h[j], low[j]) if s > 0 else (low[j], h[j])
            if s * (o[j] - stop) <= 0:
                result = ("SL", o[j], j)
            elif s * (o[j] - target) >= 0:
                result = ("TP", o[j], j)
            elif s * (adv - stop) <= 0:
                result = ("SL", stop, j)
            elif s * (fav - target) >= 0:
                result = ("TP", target, j)
            if result:
                break
        if result is None:
            if i + hold >= len(bars):
                continue
            result = ("TIME", c[i + hold], i + hold)
        reason, price, j = result
        exit_time = t.iloc[j] + step
        trades.append((f"x-{i}", reason, price, s * (price - entry) / distance, exit_time))
        open_until = exit_time
    return trades


@pytest.mark.parametrize("one_at_a_time", [True, False])
def test_signal_strategy_matches_independent_model(market, one_at_a_time):
    strategy = SignalStrategy(
        "x", crossing_signal(), stop_distance=15.0, target_r=1.5, hold_bars=20, one_position_at_a_time=one_at_a_time
    )
    result = strategy.run(market)
    prepared = strategy.prepare(market)
    expected = reference_simulation(prepared, crossing_signal(), 15.0, 1.5, 20, 5, one_at_a_time)
    records = execution_records_to_dataframe(result.executions)
    resolved = records[records["resolved"]]
    assert len(resolved) == len(expected) > 20
    for row, (cid, reason, price, r, exit_time) in zip(resolved.itertuples(), expected, strict=True):
        assert row.candidate_id == cid
        assert row.exit_reason == reason
        assert row.exit_price == pytest.approx(price, abs=1e-9)
        assert row.realized_r == pytest.approx(r, abs=1e-9)
        assert row.exit_time == exit_time


def test_holding_period_spanning_a_session_gap_checks_every_held_bar():
    """A signal on the last bar before a gap is managed on the held bars after it (regression)."""
    times = pd.to_datetime(
        ["2024-07-05 20:45", "2024-07-05 20:50", "2024-07-05 20:55", "2024-07-07 22:00", "2024-07-07 22:05",
         "2024-07-07 22:10"],
        utc=True,
    )  # fmt: skip
    bars = pd.DataFrame(
        {
            "timestamp_utc": times,
            "open": [100.0, 100.0, 100.0, 110.0, 111.0, 112.0],
            "high": [100.5, 100.5, 100.5, 111.0, 112.0, 113.0],
            "low": [99.5, 99.5, 99.5, 109.5, 110.5, 111.5],
            "close": [100.0, 100.0, 100.0, 111.0, 112.0, 112.5],
            "volume": [1, 1, 1, 1, 1, 1],
        }
    )
    signal = lambda b: pd.Series([0, 0, 1, 0, 0, 0], index=b.index)  # noqa: E731
    strategy = SignalStrategy("gap", signal, stop_distance=2.0, target_r=1.0, hold_bars=2, bar_minutes=5)
    record = next(r for r in strategy.run(bars).executions if r.filled)
    # The weekend gap opens through the target: an exit at the open of the first bar after the gap,
    # not a time exit two bars later.
    assert (record.exit_reason, record.exit_price) == ("TP", 110.0)
    assert record.exit_time == pd.Timestamp("2024-07-07 22:05", tz="UTC")
    assert record.policy_ids["horizon"] == "HeldBarsHorizon"


def test_future_bars_cannot_change_entries(market):
    strategy = SignalStrategy("x", crossing_signal(), stop_distance=15.0, hold_bars=10)
    base = strategy.run(market)
    first = next(r for r in base.executions if r.filled)
    cut = int(first.candidate_id.split("-")[1])
    altered = market.copy()
    altered.loc[cut + 1 :, ["open", "high", "low", "close"]] *= 1.05
    again = strategy.run(altered)
    first_again = next(r for r in again.executions if r.filled)
    assert first_again.candidate_id == first.candidate_id
    assert first_again.fill_price == first.fill_price
    assert first_again.fill_time == first.fill_time


def test_fill_is_at_signal_close_and_exit_after_fill(market):
    result = SignalStrategy("x", crossing_signal(), stop_distance=10.0, hold_bars=8).run(market)
    bars = invstid.generate_ohlcv(3000, seed=5)
    closes = dict(zip(bars["timestamp_utc"] + pd.Timedelta(minutes=5), bars["close"], strict=True))
    for record in result.executions:
        if record.filled:
            assert record.fill_price == closes[record.fill_time]
            assert record.fill_type == "at_time"
        if record.resolved:
            assert record.exit_time > record.fill_time


def test_conservative_and_optimistic_tie_breaks_bracket_results(market):
    strategy = SignalStrategy(
        "x",
        crossing_signal(3, 8),
        stop_distance=2.0,
        target_r=1.0,
        hold_bars=5,
        execution_policy=invstid.simulation.ExecutionPolicy(),
    )
    low = execution_metrics(strategy.run(market).executions)
    high = execution_metrics(strategy.run(market, tie_break=optimistic_target_tie_break).executions)
    assert low["ambiguous_candidates"] > 0
    assert low["policy_metrics"]["net_r"] <= high["policy_metrics"]["net_r"]


def test_signal_strategy_callable_stop_distance_and_level_signals(market):
    atr = (market["high"] - market["low"]).rolling(14).mean()
    strategy = SignalStrategy(
        "atr",
        lambda bars: crossing_signal()(bars),
        stop_distance=lambda bars: 2 * (bars["high"] - bars["low"]).rolling(14).mean(),
        edge_triggered=False,
    )
    records = execution_records_to_dataframe(strategy.run(market).executions)
    assert (records["status"] == "CONCURRENCY_BLOCKED").sum() > 0
    filled = records[records["filled"]]
    expected_risk = 2 * atr.to_numpy()[filled["metadata"].map(lambda m: m["signal_bar"]).to_numpy()]
    assert np.allclose(filled["initial_risk"], expected_risk)


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"name": ""}, ValueError),
        ({"signal": 3}, TypeError),
        ({"stop_distance": 0}, ValueError),
        ({"stop_distance": float("nan")}, ValueError),
        ({"target_r": -1}, ValueError),
        ({"hold_bars": 0}, ValueError),
        ({"bar_minutes": 1.5}, ValueError),
    ],
)
def test_signal_strategy_validation(kwargs, error):
    params = {"name": "x", "signal": lambda b: b["close"] * 0, "stop_distance": 1.0} | kwargs
    with pytest.raises(error):
        SignalStrategy(**params)


def test_signal_must_align_with_bars(market):
    strategy = SignalStrategy("x", lambda bars: pd.Series([1, -1]), stop_distance=1.0)
    with pytest.raises(ValueError, match="one value per bar"):
        strategy.run(market)


def test_no_signal_produces_no_records(market):
    result = SignalStrategy("x", lambda bars: bars["close"] * 0, stop_distance=1.0).run(market)
    assert result.executions == [] and result.trades == []


# --------------------------------------------------------------------------- costs


def test_cost_model_round_trip():
    model = CostModel(commission_per_side=0.5, slippage_per_side=0.25, slippage_bps=1.0)
    assert model.round_trip_cost(100.0, 110.0) == pytest.approx(1.5 + 1e-4 * 210)
    assert np.allclose(model.round_trip_cost([100, 200], [100, 200]), [1.52, 1.54])


@pytest.mark.parametrize("bad", [-1.0, float("inf"), float("nan"), True, "1"])
def test_cost_model_rejects_invalid_values(bad):
    with pytest.raises((ValueError, TypeError)):
        CostModel(commission_per_side=bad)


def test_apply_costs_to_execution_records(market):
    result = SignalStrategy("x", crossing_signal(), stop_distance=10.0).run(market)
    records = execution_records_to_dataframe(result.executions)
    costed = apply_costs(records, CostModel(slippage_per_side=0.25))
    resolved = costed["resolved"]
    assert np.allclose(costed.loc[resolved, "cost_points"], 0.5)
    assert np.allclose(costed.loc[resolved, "net_points"], costed.loc[resolved, "realized_points"] - 0.5)
    assert np.allclose(costed.loc[resolved, "net_r"], costed.loc[resolved, "net_points"] / 10.0)
    assert costed.loc[~costed["filled"], "cost_points"].isna().all()
    pd.testing.assert_frame_equal(costed[records.columns], records)


def test_apply_costs_to_trades(market):
    result = SignalStrategy("x", crossing_signal(), stop_distance=10.0).run(market)
    trades = trades_to_dataframe(result.trades)
    costed = apply_costs(trades, CostModel(commission_per_side=1.0))
    assert np.allclose(costed["net_pnl"], trades["pnl"] - 2.0)


def test_apply_costs_rejects_unknown_frames():
    with pytest.raises(ValueError):
        apply_costs(pd.DataFrame({"a": [1]}), CostModel())
    with pytest.raises(TypeError):
        apply_costs([1], CostModel())


# --------------------------------------------------------------------- performance


def outcomes(values, start="2024-01-01"):
    times = pd.date_range(start, periods=len(values), freq="h", tz="UTC")
    return pd.DataFrame({"exit_time": times, "realized_r": values})


def test_equity_curve_and_drawdown():
    frame = outcomes([1.0, -1.0, -1.0, 2.0, -0.5])
    curve = equity_curve(frame)
    assert curve.tolist() == [1.0, 0.0, -1.0, 1.0, 0.5]
    assert drawdown(curve).tolist() == [0.0, -1.0, -2.0, 0.0, -0.5]
    assert drawdown(equity_curve(outcomes([-1.0, 0.5]))).tolist() == [-1.0, -0.5]


def test_equity_curve_orders_by_time_and_skips_missing():
    extra = pd.DataFrame(
        {"exit_time": [pd.NaT, pd.Timestamp("2025-01-01", tz="UTC")], "realized_r": [5.0, np.nan]}
    ).astype({"exit_time": "datetime64[ns, UTC]"})
    frame = pd.concat([outcomes([1.0, 2.0, 3.0]).iloc[[2, 0, 1]], extra], ignore_index=True)
    assert equity_curve(frame).tolist() == [1.0, 3.0, 6.0]


def test_performance_summary_values():
    s = performance_summary(outcomes([2.0, -1.0, -1.0, 0.0, 3.0, -1.0]))
    assert s["trades"] == 6
    assert s["total"] == pytest.approx(2.0)
    assert s["win_rate"] == pytest.approx(2 / 5)
    assert s["profit_factor"] == pytest.approx(5 / 3)
    assert s["average_win"] == pytest.approx(2.5)
    assert s["average_loss"] == pytest.approx(-1.0)
    assert s["largest_loss"] == -1.0
    assert s["max_drawdown"] == pytest.approx(-2.0)
    assert s["max_consecutive_losses"] == 2
    x = np.array([2.0, -1.0, -1.0, 0.0, 3.0, -1.0])
    assert s["mean_over_std"] == pytest.approx(x.mean() / x.std(ddof=1))


def test_performance_summary_undefined_values():
    empty = performance_summary(outcomes([]))
    assert empty["trades"] == 0 and empty["mean"] is None and empty["max_drawdown"] is None
    winners = performance_summary(outcomes([1.0, 1.0]))
    assert winners["profit_factor"] is None and winners["mean_over_std"] is None


def test_performance_summary_on_engine_output(market):
    result = SignalStrategy("x", crossing_signal(), stop_distance=10.0).run(market)
    records = execution_records_to_dataframe(result.executions)
    summary = performance_summary(records)
    metrics = execution_metrics(result.executions)
    assert summary["trades"] == metrics["policy_resolved"]
    assert math.isclose(summary["total"], metrics["policy_metrics"]["net_r"], abs_tol=1e-9)


def test_performance_rejects_bad_input():
    with pytest.raises(ValueError):
        equity_curve(pd.DataFrame({"x": [1]}))
    with pytest.raises(TypeError):
        drawdown([1, 2])
