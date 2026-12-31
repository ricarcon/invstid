"""Historical analogues with a k-nearest-neighbour state space, and an honest evaluation.

python examples/09_state_space_analogues.py [--plot output/analogues.png]

A synthetic case study. Each bar's state is three INVSTID indicators
(Stretch, ESZS, Vector). The state space is fitted on the first 70% of the
bars. The example queries the most recent training state, lists its closest
analogues, and summarizes what followed them. It then estimates every
held-out bar and compares the estimates with the base rates.

On synthetic random-walk data the analogues carry no information about the
future: the expected and correct result is a skill score close to zero.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import invstid
from invstid import stats
from invstid.statespace import StateSpace, StateSpaceConfig, calibration_table, evaluate_out_of_sample

FEATURES = ["stretch_z_adjusted", "eszs_z_adjusted", "vector_velocity_bps"]
HORIZON = 6


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plot", type=Path, help="write a figure of the query and its analogues to this path")
    args = parser.parse_args()

    bars = invstid.add_indicators(invstid.generate_ohlcv(25_000, seed=5), ["stretch", "eszs", "vector"])
    frame = stats.add_forward_outcomes(bars, HORIZON, threshold=0.0005)
    label, outcome = f"forward_label_{HORIZON}", f"forward_return_{HORIZON}"
    train, test = stats.holdout_split(len(frame), 0.3, gap=HORIZON)
    config = StateSpaceConfig(k=100)

    space = StateSpace.fit(
        frame.iloc[train],
        FEATURES,
        label=label,
        outcomes=[outcome, f"forward_mfe_{HORIZON}", f"forward_mae_{HORIZON}"],
        config=config,
    )
    print(space, "\n")

    # Query the last training state. It is part of the space itself, so exclude it and the
    # neighbouring bars whose forward windows overlap its own; otherwise it would find itself
    # at distance zero and take nearly all the inverse-distance weight.
    current = frame.iloc[train[-1]]
    hood = space.query(current[FEATURES], exclude_position=len(train) - 1, exclude_window=HORIZON)
    print("Current state:", ", ".join(f"{f} = {current[f]:+.2f}" for f in FEATURES))
    print("Five closest analogues:")
    cols = ["timestamp_utc", "distance", "weight", *FEATURES, label, outcome]
    print(hood.neighbors[cols].head(5).round({c: 4 for c in cols[1:]}).to_string(index=False), "\n")
    m = hood.metrics
    print(
        f"Neighbourhood of {len(hood)}: P(up) {m['prob_up']:.2f}, P(flat) {m['prob_flat']:.2f}, "
        f"P(down) {m['prob_down']:.2f}; confidence {m['confidence']:.3f}"
    )
    o = hood.outcomes[outcome]
    print(
        f"{HORIZON}-bar return after the analogues: median {o['p50']:+.5f}, "
        f"interquartile [{o['p25']:+.5f}, {o['p75']:+.5f}]\n"
    )

    estimates, metrics = evaluate_out_of_sample(
        frame, FEATURES, train, test, label=label, outcome=outcome, config=config
    )
    print(f"Out-of-sample evaluation on {metrics['scored_rows']:,} held-out bars")
    print(
        f"  Brier score {metrics['brier']:.4f} vs base rates {metrics['brier_baseline']:.4f}"
        f" -> skill {metrics['brier_skill']:+.4f}"
    )
    print(
        f"  accuracy {metrics['accuracy']:.3f} vs always predicting the commonest label "
        f"{metrics['baseline_accuracy']:.3f}"
    )
    print(f"  rank correlation of neighbour mean return with realized return {metrics['rank_correlation']:+.4f}")
    print("  Calibration of P(up):")
    table = calibration_table(estimates["prob_up"], estimates["observed_label"] == 1, bins=[0, 0.25, 0.3, 0.35, 0.4, 1])
    print(table.round(3).to_string())
    print("\nOn data without predictive structure, skill near zero is the correct result.")

    if args.plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        sample = frame.iloc[train].dropna(subset=FEATURES[:2]).sample(4000, random_state=0)
        fig, ax = plt.subplots(figsize=(6.5, 5))
        ax.scatter(sample[FEATURES[0]], sample[FEATURES[1]], s=3, color="#C9CED6", label="training states (sample)")
        nb = hood.neighbors
        ax.scatter(
            nb[FEATURES[0]],
            nb[FEATURES[1]],
            s=6 + 600 * nb["weight"],
            color="#2B77BE",
            alpha=0.8,
            label="analogues (size = weight)",
        )
        ax.scatter([current[FEATURES[0]]], [current[FEATURES[1]]], s=80, marker="*", color="#C0392B", label="query")
        ax.set_xlabel("Stretch (z)")
        ax.set_ylabel("ESZS (z)")
        ax.set_title("Query state and its 100 nearest analogues (3 features; 2 shown)", fontsize=10, loc="left")
        ax.legend(fontsize=8, frameon=False, loc="lower right")
        ax.grid(alpha=0.25, linewidth=0.5)
        fig.tight_layout()
        args.plot.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.plot, dpi=120)
        print(f"Figure written to {args.plot}")


if __name__ == "__main__":
    main()
