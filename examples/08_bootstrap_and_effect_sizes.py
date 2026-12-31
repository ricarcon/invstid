"""Why dependent data needs a block bootstrap, and how to report effect sizes.

python examples/08_bootstrap_and_effect_sizes.py

A synthetic case study in three parts:

1. An autocorrelated series (an AR(1) process with a known mean of zero):
   the iid bootstrap gives an interval far too narrow, while block bootstraps
   recover the true uncertainty. Repeated over many simulated series, the
   intervals' coverage shows the difference.
2. Block-length sensitivity on one series.
3. Two synthetic samples with a small, known difference in means: a
   statistically clear difference can still be a small effect.
"""

from __future__ import annotations

import numpy as np

from invstid import stats

PHI = 0.7
N = 600


def ar1(rng: np.random.Generator, n: int = N, phi: float = PHI) -> np.ndarray:
    e = rng.normal(size=n)
    x = np.empty(n)
    x[0] = e[0] / np.sqrt(1 - phi**2)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    return x


def main() -> None:
    rng = np.random.default_rng(2027)

    print(f"1. Coverage of nominal 95% intervals for the mean of an AR(1) series (phi = {PHI}, n = {N})")
    trials = 200
    covered = {"iid": 0, "moving": 0, "stationary": 0}
    for _ in range(trials):
        x = ar1(rng)
        for method in covered:
            res = stats.bootstrap_ci(x, method=method, block_length=20, n_resamples=300, seed=rng)
            covered[method] += res.lower <= 0.0 <= res.upper
    for method, hits in covered.items():
        print(f"   {method:<11} {hits / trials:6.1%} of intervals contain the true mean")
    print("   The iid bootstrap ignores autocorrelation and is overconfident. Block bootstraps come much")
    print("   closer to the nominal level but still fall short in short, strongly dependent series.\n")

    print("2. Block-length sensitivity on one series")
    table = stats.block_length_sensitivity(ar1(rng), block_lengths=[1, 5, 10, 20, 40], n_resamples=1000, seed=rng)
    print(table[["estimate", "lower", "upper", "standard_error"]].round(4).to_string(), "\n")

    print("3. Statistical clarity is not the same as a large effect")
    a = rng.normal(0.08, 1.0, 20_000)
    b = rng.normal(0.00, 1.0, 20_000)
    diff = stats.bootstrap_difference(a, b, method="iid", n_resamples=2000, seed=rng)
    print(f"   difference in means {diff.estimate:+.4f}, 95% interval [{diff.lower:+.4f}, {diff.upper:+.4f}]")
    print(f"   Hedges' g {stats.hedges_g(a, b):+.3f}, Cliff's delta {stats.cliffs_delta(a, b):+.3f}")
    print(f"   P(a > b) for a random pair: {stats.probability_of_superiority(a, b):.3f}")
    print("   The interval excludes zero, yet a random draw from A beats one from B barely more than half the time.")


if __name__ == "__main__":
    main()
