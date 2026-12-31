"""An end-to-end research workflow: data, indicators, statistics, analogues, a rule, simulation.

python examples/13_research_workflow.py [--plot output/workflow.png] [--record output/workflow.json]

One reproducible study that uses INVSTID's modules together, in the order a
careful study would:

1. Generate synthetic bars and fingerprint them in an experiment record.
2. Compute indicators and split the bars chronologically: a training part
   used for every choice, and a held-out part touched once, at the end.
3. Profile an indicator on the training part, with block-bootstrap
   intervals and effect sizes.
4. Ask a k-nearest-neighbour state space whether indicator states carry
   information about forward returns, scored out of sample.
5. Define a deliberately simple illustrative rule, choose its parameters by
   grid search on the training part only, and simulate it with the
   event-driven engine, including costs and ambiguous-bar bounds.
6. Evaluate the chosen rule once on the held-out part and compare it with
   the search's own (optimistic) score.

The data come from a random walk with no predictive structure. Every
"edge" this script finds in training is therefore noise, and the expected,
correct outcome is that nothing survives out of sample. The rule is an
illustration of the workflow, not a trading idea, and no result here says
anything about profitability.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

import invstid
from invstid import stats
from invstid.optimize import grid_search
from invstid.simulation import (
    AmbiguityPolicy,
    CostModel,
    ExecutionPolicy,
    ExitPricePolicy,
    SignalStrategy,
    apply_costs,
    equity_curve,
    execution_metrics,
    execution_records_to_dataframe,
    performance_summary,
)
from invstid.statespace import StateSpaceConfig, evaluate_out_of_sample

SEED = 2027
N_BARS = 24_000
HORIZON = 12
TEST_FRACTION = 0.3
FEATURES = ["stretch_z_adjusted", "eszs_z_adjusted", "vector_velocity_bps"]
SPACE = {"threshold": [1.0, 1.5, 2.0, 2.5], "hold_bars": [12, 24, 48]}
COSTS = CostModel(commission_per_side=0.25, slippage_per_side=0.25)


def fade_stretch(threshold: float):
    """Illustrative rule: fade Stretch when it first moves beyond +/- threshold."""

    def signal(bars: pd.DataFrame) -> pd.Series:
        z = bars["stretch_z_adjusted"]
        return pd.Series(np.where(z > threshold, -1.0, np.where(z < -threshold, 1.0, 0.0)), index=bars.index)

    return signal


def range_stop(bars: pd.DataFrame) -> pd.Series:
    """Stop distance: 1.5 x the mean bar range of the last 14 bars (known at each close)."""
    return 1.5 * (bars["high"] - bars["low"]).rolling(14).mean()


def rule(params: dict) -> SignalStrategy:
    return SignalStrategy(
        "fade_stretch",
        fade_stretch(params["threshold"]),
        stop_distance=range_stop,
        target_r=1.0,
        hold_bars=params["hold_bars"],
    )


def simulate(bars: pd.DataFrame, params: dict) -> pd.DataFrame:
    records = execution_records_to_dataframe(rule(params).run(bars).executions)
    return apply_costs(records, COSTS)


def mean_net_r(bars: pd.DataFrame, params: dict) -> float:
    costed = simulate(bars, params)
    filled = costed["net_r"].dropna()
    return float(filled.mean()) if len(filled) >= 30 else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plot", type=Path, help="write a four-panel summary figure to this path")
    parser.add_argument("--record", type=Path, help="write the experiment record (JSON) to this path")
    args = parser.parse_args()

    # 1. Data, fingerprinted so the study can be reproduced and checked.
    raw = invstid.generate_ohlcv(N_BARS, seed=SEED)
    record = stats.ExperimentRecord.create(
        "research-workflow",
        seed=SEED,
        parameters={"horizon": HORIZON, "test_fraction": TEST_FRACTION, "features": FEATURES, "space": SPACE},
        data={"bars": raw},
    )
    print(f"1. Data: {len(raw):,} synthetic 5-minute bars (seed {SEED}), fingerprint {record.data['bars'][:12]}")

    # 2. Indicators, forward outcomes and one chronological split, with a gap so that
    #    no training bar's forward window reaches into the held-out part.
    bars = invstid.add_indicators(raw, ["stretch", "eszs", "vector"])
    frame = stats.add_forward_outcomes(bars, HORIZON, threshold=0.0005)
    train_idx, test_idx = stats.holdout_split(len(frame), TEST_FRACTION, gap=HORIZON)
    train, test = frame.iloc[train_idx], frame.iloc[test_idx]
    print(f"2. Indicators {', '.join(FEATURES)}; training {len(train):,} bars, held out {len(test):,}\n")

    # 3. Statistical profile of Stretch on the training part.
    column, outcome = "stretch_z_adjusted", f"forward_return_{HORIZON}"
    profile = stats.profile_indicator(
        train, column, horizons=(HORIZON,), bootstrap=True, n_resamples=400, seed=record.rng()
    )
    share = (train[column].abs() >= 2).mean()
    print(f"3. Profile of Stretch (training part): |z| >= 2 on {share:.1%} of bars")
    intervals = profile.intervals[HORIZON]
    print(intervals[["estimate", "lower", "upper", "n_observations"]].to_string(float_format="{:+.5f}".format))
    extreme = train.loc[train[column].abs() >= 2, outcome].dropna().to_numpy()
    rest = train.loc[train[column].abs() < 2, outcome].dropna().to_numpy()
    diff = stats.bootstrap_difference(extreme, rest, method="iid", n_resamples=1000, seed=record.rng())
    print(
        f"   |z| >= 2 vs the rest: mean difference {diff.estimate:+.5f} [{diff.lower:+.5f}, {diff.upper:+.5f}], "
        f"Hedges' g {stats.hedges_g(extreme, rest):+.3f}, Cliff's delta {stats.cliffs_delta(extreme, rest):+.3f}"
    )
    print("   (iid interval for illustration; overlapping forward windows make it too narrow, see example 08)\n")

    # 4. Do indicator states carry information? A KNN state space, scored out of sample.
    _, knn = evaluate_out_of_sample(
        frame,
        FEATURES,
        train_idx,
        test_idx,
        label=f"forward_label_{HORIZON}",
        outcome=outcome,
        config=StateSpaceConfig(k=100),
    )
    print(
        f"4. KNN state space (k = 100): Brier skill {knn['brier_skill']:+.4f}, accuracy {knn['accuracy']:.3f} "
        f"vs base rate {knn['baseline_accuracy']:.3f}, rank correlation {knn['rank_correlation']:+.4f}\n"
    )

    # 5. An illustrative rule, parameters chosen on the training part only.
    #    Training and held-out bars are simulated separately so no trade crosses the split.
    train_bars = bars.iloc[train_idx].reset_index(drop=True)
    test_bars = bars.iloc[test_idx].reset_index(drop=True)
    search = grid_search(lambda p: mean_net_r(train_bars, p), SPACE)
    surface = search.evaluations.pivot(index="threshold", columns="hold_bars", values="score")
    print(f"5. Grid search of the illustrative rule on the training part ({search.n_evaluations} settings)")
    print("   mean net R per trade by threshold (rows) and holding period (columns):")
    print(surface.to_string(float_format="{:+.3f}".format))
    print(f"   chosen {search.best_params}, training mean net R {search.best_score:+.3f}\n")

    # 6. Simulate the chosen rule once on the held-out part.
    held = simulate(test_bars, search.best_params)
    metrics = execution_metrics(rule(search.best_params).run(test_bars).executions)
    bounds = {}
    for side, ambiguity in (("lower", AmbiguityPolicy.FEASIBLE_LOWER), ("upper", AmbiguityPolicy.FEASIBLE_UPPER)):
        policy = ExecutionPolicy.ohlc_evidence(gap_exit_price=ExitPricePolicy.OPEN, ambiguity=ambiguity)
        bounded = replace(rule(search.best_params), execution_policy=policy).run(test_bars)
        bounds[side] = execution_metrics(bounded.executions)["policy_metrics"]["net_r"]
    summary = performance_summary(held, value="net_r")
    net = held["net_r"].dropna().to_numpy()
    ci = stats.bootstrap_ci(net, method="iid", n_resamples=2000, seed=record.rng())
    print("6. Held-out simulation of the chosen setting")
    print(
        f"   {metrics['candidates']} candidates, {metrics['filled']} filled, "
        f"{metrics['ambiguous_candidates']} with an unorderable stop/target bar"
    )
    lo, hi = bounds["lower"], bounds["upper"]
    print(f"   total R before costs, across feasible orderings of those bars: {lo:+.2f} to {hi:+.2f}")
    print(
        f"   mean net R per trade {ci.estimate:+.3f}, 95% interval [{ci.lower:+.3f}, {ci.upper:+.3f}]; "
        f"win rate {summary['win_rate']:.3f}, max drawdown {summary['max_drawdown']:.2f} R"
    )
    print(f"   search's own training score {search.best_score:+.3f} vs held-out estimate {ci.estimate:+.3f}")
    print(
        "\nConclusion: on synthetic random-walk data the indicator profile, the analogues and the rule find"
        "\nno structure that survives out of sample. Costs make the expected result per trade negative."
        "\nThe workflow, not the numbers, is the point of this example."
    )

    record.add_result("knn", {k: knn[k] for k in ("brier_skill", "accuracy", "baseline_accuracy")})
    record.add_result("search", {"best_params": search.best_params, "training_score": search.best_score})
    record.add_result("holdout", ci.as_dict())
    if args.record:
        print(f"\nExperiment record written to {record.save(args.record)}")

    if args.plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from invstid.stats.plotting import plot_conditional_outcomes, plot_distribution

        fig, axes = plt.subplots(2, 2, figsize=(12, 7.5))
        plot_distribution(train[column], ax=axes[0, 0], title="Stretch on the training part")
        plot_conditional_outcomes(
            profile.forward[HORIZON],
            intervals=intervals,
            ylabel=f"mean {HORIZON}-bar forward return",
            title="Forward return by Stretch bucket (95% intervals)",
            ax=axes[0, 1],
        )
        axes[0, 1].ticklabel_format(axis="y", style="sci", scilimits=(-3, 3))
        image = axes[1, 0].imshow(surface.to_numpy(), cmap="RdBu", vmin=-0.3, vmax=0.3, aspect="auto")
        axes[1, 0].set_xticks(range(surface.shape[1]), surface.columns)
        axes[1, 0].set_yticks(range(surface.shape[0]), surface.index)
        axes[1, 0].set_xlabel("holding period (bars)")
        axes[1, 0].set_ylabel("threshold (z)")
        axes[1, 0].set_title("Training search surface: mean net R", loc="left", fontsize=10)
        fig.colorbar(image, ax=axes[1, 0])
        equity_curve(held, "realized_r").plot(ax=axes[1, 1], label="gross R")
        equity_curve(held, "net_r").plot(ax=axes[1, 1], label="net R (after costs)")
        axes[1, 1].axhline(0, color="0.6", lw=0.8)
        axes[1, 1].set_title("Held-out simulation (synthetic; not a performance claim)", loc="left", fontsize=10)
        axes[1, 1].set_ylabel("cumulative R")
        axes[1, 1].legend(frameon=False)
        fig.tight_layout()
        args.plot.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.plot, dpi=120)
        print(f"Figure written to {args.plot}")


if __name__ == "__main__":
    main()
