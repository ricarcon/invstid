"""Profile an indicator and check whether a pattern survives out of sample.

python examples/07_indicator_profile.py [--plot output/profile.png]

A synthetic case study. It profiles Stretch on generated bars, finds the
bucket whose mean forward return looks most different from zero in the
first 70% of the data, and then checks that bucket on the held-out 30%.
The generator has no predictive structure, so the honest expected result is
that the pattern does not survive, and that is what this example is meant
to show.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import invstid
from invstid import stats

COLUMN = "stretch_z_adjusted"
HORIZON = 12
GAP = HORIZON  # forward windows must not straddle the split


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plot", type=Path, help="write a profile figure to this path")
    parser.add_argument("--record", type=Path, help="write the experiment record (JSON) to this path")
    args = parser.parse_args()

    bars = invstid.add_indicators(invstid.generate_ohlcv(30_000, seed=17), ["stretch"])
    record = stats.ExperimentRecord.create(
        "stretch-profile",
        seed=17,
        parameters={"column": COLUMN, "horizon": HORIZON, "gap": GAP, "test_fraction": 0.3},
        data={"bars": bars[["timestamp_utc", "open", "high", "low", "close", "volume"]]},
    )

    train_idx, test_idx = stats.holdout_split(len(bars), 0.3, gap=GAP)
    train, test = bars.iloc[train_idx], bars.iloc[test_idx]

    profile = stats.profile_indicator(train, COLUMN, horizons=(1, HORIZON), bootstrap=True, seed=record.rng())
    print(profile.summary())

    # Search the training buckets for the most extreme-looking mean (a multiple-comparison trap).
    intervals = profile.intervals[HORIZON]
    t_like = intervals["estimate"] / intervals["standard_error"]
    best = t_like.abs().idxmax()
    pick = intervals.loc[best]
    print(f"\nMost striking training bucket for the {HORIZON}-bar return: {best}")
    print(
        f"  mean {pick['estimate']:+.5f}, 95% block-bootstrap interval "
        f"[{pick['lower']:+.5f}, {pick['upper']:+.5f}], n = {int(pick['n_observations'])}"
    )

    # The same bucket on held-out data.
    held = stats.add_forward_outcomes(test, HORIZON)
    in_bucket = (held[COLUMN] >= best.left) & (held[COLUMN] < best.right)
    sample = held.loc[in_bucket, f"forward_return_{HORIZON}"].dropna().to_numpy()
    check = stats.bootstrap_ci(sample, block_length=max(HORIZON, stats.default_block_length(len(sample))), seed=1)
    print("Held-out check of the same bucket:")
    print(f"  mean {check.estimate:+.5f}, interval [{check.lower:+.5f}, {check.upper:+.5f}], n = {len(sample)}")
    others = held.loc[~in_bucket, f"forward_return_{HORIZON}"].dropna().to_numpy()
    print(f"  Cliff's delta against the other buckets: {stats.cliffs_delta(sample, others):+.3f}")
    verdict = "excludes" if check.excludes(0.0) else "includes"
    print(f"  The held-out interval {verdict} zero. On synthetic data, any training pattern is noise.")

    record.add_result("training_bucket", str(best))
    record.add_result("training_interval", [pick["lower"], pick["upper"]])
    record.add_result("holdout", check.as_dict())
    if args.record:
        print(f"\nExperiment record written to {record.save(args.record)}")

    if args.plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from invstid.stats.plotting import plot_conditional_outcomes, plot_distribution

        fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
        plot_distribution(train[COLUMN], ax=axes[0], title="Stretch: distribution (training data)")
        plot_conditional_outcomes(
            profile.forward[HORIZON],
            intervals=intervals,
            ylabel=f"mean {HORIZON}-bar forward return",
            title="Forward return by Stretch bucket, block-bootstrap 95% intervals",
            ax=axes[1],
        )
        axes[1].ticklabel_format(axis="y", style="sci", scilimits=(-3, 3))
        fig.tight_layout()
        args.plot.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.plot, dpi=120)
        print(f"Figure written to {args.plot}")


if __name__ == "__main__":
    np.seterr(all="raise")
    main()
