"""Case study: profiling an indicator with intervals, effect sizes and the pitfalls that matter.

python examples/case_studies/indicator_profiling.py

The illustrative half of docs/case_studies/indicator_profiling.md. It profiles
the average Stretch of Cumulative Stretch (default configuration) on
synthetic bars, in the order of the original study:

1. Where the indicator sits: bucket shares.
2. How long it stays: bar population versus episode population, episode
   duration versus directional runs.
3. Where it goes next: transitions between buckets.
4. A labelling pitfall: "rising" means opposite things on the two sides of zero.
5. Forward outcomes, with block-bootstrap intervals and effect sizes, for
   movement intensity and for direction.
6. A look-ahead trap: a pattern that exists only after the fact.

The generator has volatility regimes but no directional structure. Every
number below describes this synthetic sample only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import invstid
from invstid import stats

HORIZON = 10
EDGES = [-np.inf, -2, -1, 0, 1, 2, np.inf]
LABELS = ["< -2", "[-2,-1)", "[-1,0)", "[0,+1)", "[+1,+2)", ">= +2"]


def runs(values: pd.Series) -> pd.DataFrame:
    """Consecutive runs of equal values: value, start position, length."""
    v = values.to_numpy()
    starts = np.flatnonzero(np.r_[True, v[1:] != v[:-1]])
    lengths = np.diff(np.r_[starts, len(v)])
    return pd.DataFrame({"value": v[starts], "start": starts, "length": lengths})


def interval(a: np.ndarray, b: np.ndarray, rng) -> stats.BootstrapResult:
    """Difference in means with a moving-block bootstrap (forward windows overlap)."""
    return stats.bootstrap_difference(a, b, method="moving", block_length=4 * HORIZON, n_resamples=500, seed=rng)


def main() -> None:
    rng = np.random.default_rng(2024)
    bars = invstid.add_cumulative_stretch_features(invstid.generate_ohlcv(120_000, seed=29))
    bars = stats.add_forward_outcomes(bars, HORIZON)
    frame = bars.dropna(subset=["average_stretch"]).reset_index(drop=True)
    s = frame["average_stretch"]
    bucket = pd.cut(s, EDGES, labels=False, right=False)
    print(f"{len(frame):,} synthetic 5-minute bars with a defined average Stretch\n")

    print("1. Distribution: share of bars per bucket")
    shares = bucket.value_counts(normalize=True).sort_index()
    print("   " + "  ".join(f"{LABELS[k]} {v:.1%}" for k, v in shares.items()))
    print(f"   beyond +/-2: {(s.abs() >= 2).mean():.1%} of bars (an extreme, but not a rare tail)\n")

    print("2. Persistence: bar population is not episode population")
    episodes = runs(bucket)
    table = episodes.groupby("value")["length"].agg(episodes="size", median_bars="median", mean_bars="mean")
    table["bar_share"] = shares.to_numpy()
    table["episode_share"] = table["episodes"] / table["episodes"].sum()
    table.index = [LABELS[int(k)] for k in table.index]
    print(table.round(3).to_string())
    direction = runs(np.sign(s.diff()).fillna(0))
    print(
        f"   median bucket episode {episodes['length'].median():.0f} bars, median directional run "
        f"{direction['length'].median():.0f} bars: the indicator reverses direction within a bucket\n"
    )

    print("3. Transitions between buckets")
    jumps = np.abs(np.diff(episodes["value"].to_numpy()))
    print(f"   {len(jumps):,} transitions, {(jumps == 1).mean():.2%} to an adjacent bucket\n")

    print("4. Labelling pitfall: how often the indicator is 'rising' in the two extreme buckets")
    change = s.diff()
    for name, mask in (("< -2", s < -2), (">= +2", s >= 2)):
        moving = mask & (change != 0) & change.notna()
        rising = (change[moving] > 0).mean()
        toward = (np.sign(change[moving]) == -np.sign(s[moving])).mean()
        print(f"   {name:>5}: rising on {rising:.1%} of bars, moving toward zero on {toward:.1%}")
    print("   Read raw, the sides seem to behave differently. But rising means toward zero below zero and")
    print("   away from it above; compared as toward/away, the two sides are nearly mirror images.\n")

    print(f"5. Forward outcomes over {HORIZON} bars: extreme (|s| >= 2) versus central (|s| < 1) bars")
    ret = frame[f"forward_return_{HORIZON}"]
    extreme, central = (s.abs() >= 2) & ret.notna(), (s.abs() < 1) & ret.notna()
    for label, outcome in (("|return| (intensity)", ret.abs()), ("return toward zero (direction)", -np.sign(s) * ret)):
        a, b = outcome[extreme].to_numpy(), outcome[central].to_numpy()
        diff = interval(a, b, rng)
        print(
            f"   {label:<31} difference {diff.estimate:+.5f} [{diff.lower:+.5f}, {diff.upper:+.5f}], "
            f"Hedges' g {stats.hedges_g(a, b):+.3f}, Cliff's delta {stats.cliffs_delta(a, b):+.3f}"
        )
    print(f"   n = {extreme.sum():,} extreme and {central.sum():,} central bars")
    print("   Intensity differs clearly; direction does not. With enough bars even g = 0.02 would give an")
    print("   interval that excludes zero, so report the effect size beside the interval.\n")

    print("6. Look-ahead trap: forward return toward zero after an extreme episode's deepest bar")
    side = np.sign(s).where(s.abs() >= 2, 0)
    entry_rows, deepest_rows = [], []
    for run in runs(side).itertuples():
        if run.value == 0 or run.start == 0 or run.start + run.length >= len(frame):
            continue  # not an extreme episode, or not complete within the sample
        rows = np.arange(run.start, run.start + run.length)
        entry_rows.append(rows[0])
        deepest_rows.append(rows[np.argmax(np.abs(s.to_numpy()[rows]))])
    toward = (-np.sign(s) * ret).to_numpy()
    cases = (("entry bar (known in real time)", entry_rows), ("deepest bar (known afterwards)", deepest_rows))
    for label, rows in cases:
        values = toward[rows][~np.isnan(toward[rows])]
        ci = stats.bootstrap_ci(values, method="iid", n_resamples=1000, seed=rng)
        print(f"   {label:<31} mean {ci.estimate:+.5f} [{ci.lower:+.5f}, {ci.upper:+.5f}], n = {len(values):,}")
    print(
        "   The deepest bar is chosen with knowledge of the bars after it, so a move back toward zero"
        "\n   follows by construction. Only quantities known at the bar may be used as real-time conditions."
    )


if __name__ == "__main__":
    main()
