# Validation and testing

This page lists what has been verified about the indicators, how, and what
has not been verified.

## 1. Equivalence with the original implementations

The seven indicators were developed in a private research codebase and
extracted for this release. To show that extraction did not change any
calculation:

1. Three synthetic datasets were generated with `invstid.generate_ohlcv`:

   | Dataset | Bars | Purpose |
   | --- | --- | --- |
   | `futures` | 1,600 × 30 min, 35 sessions | CME-style 23-hour sessions; gap normalization active |
   | `equity_rth` | 1,600 × 15 min, 62 sessions | 09:30 sessions (Stretch configured with `US_EQUITY_RTH`) |
   | `edge` | 1,200 × 15 min, 14 sessions | Flat-price stretch (61 bars), zero-range bars, minimum volume |

2. The **original** implementations were run on those inputs (with pandas
   2.3), and their outputs were stored in `tests/fixtures/reference/`.
3. `tests/test_reference_equivalence.py` recomputes every output with the
   released package and compares 43 columns: values, missing-value pattern,
   boolean flags and text labels.

Result: 33 numeric columns agree to within **3.4×10⁻¹⁴** (most bit-for-bit;
the largest differences are in Energy's rolling sums, from floating-point
summation order), and every flag, label and warm-up pattern is identical.
The comparison runs on every supported pandas version in CI.

The datasets and column mapping are described in
[`tests/fixtures/README.md`](../tests/fixtures/README.md).

## 2. Independent calculations

Tests recompute the indicators without the package's helpers, in plain
Python loops with the `statistics` module:

- Stretch: SMA-seeded EMA, $z^{\text{raw}}$, session gaps via `zoneinfo`,
  gap z-scores, decay and the adjusted value.
- ESZS: both EMAs, spread and spread z-score.
- Vector: velocity, acceleration and force z-score.
- Energy: volume normalization, impulse z-score, net energy and Energy z.
- Crowding: signed volume, rolling delta, smoothing, percentile rank and z-score.
- Displacement: window statistics.
- Rolling primitives: both EMA seeding conventions, missing-value handling,
  rolling statistics and a hand-worked percent-rank example.

## 3. Edge cases and properties

Covered by tests: warm-up lengths; missing prices; unsorted and duplicate
timestamps; empty and very short inputs; flat prices (zero variance);
zero-range bars; daylight-saving transitions; session boundaries for both
presets; invalid parameters; non-numeric input; streaming versus batch
identity; that combining indicators in one frame changes no values; that the
input frame is never modified.

Synthetic data: same seed gives identical output; OHLC consistency
(high ≥ open, close ≥ low); tick grid; session hours and weekdays; empty
daily maintenance break; gaps only at session opens.

## 4. Simulation engine

The simulation engine (v0.2) was extracted from the same private research
codebase. Its validation has four parts:

1. **Ported tests.** The original engine's own test suite (140 tests on
   lifecycle states, fills, barriers, expiry, chronology, horizons,
   concurrency and accounting) was moved with the engine. Before the port, it
   was run against both the original engine and the extracted package, with
   identical results.
2. **Reference equivalence.** `tests/simulation/scenarios.py` defines 265
   scenarios on 4,000 synthetic one-minute bars (seed 21): immediate and
   resting fills, every gap policy, barriers and conditions, admission rules,
   pre-entry windows, every horizon, both chronology modes with every
   ambiguity and gap-exit policy, close proof, concurrency and invalidation.
   The original engine produced 19,155 candidate records and the
   corresponding metrics, stored in
   `tests/fixtures/reference/simulation_*.csv.gz`.
   `tests/simulation/test_reference_equivalence.py` reruns every scenario
   with the released package and requires identical records (all fields,
   compared after the same CSV round trip) and metrics. A coverage test
   checks that the scenarios reach every disposition and exit reason.
3. **Independent simulator.** `SignalStrategy`, which is new, is checked
   against a plain-Python bar loop written without the engine, with and
   without the one-position limit. Tests also check fill and exit timing,
   that the two tie-breaks bracket the results, and that changing future
   bars never changes earlier entries.
4. **Costs and performance.** Hand-worked examples, edge cases (no trades, no
   losses, unresolved rows) and the guarantee that gross columns are never
   modified.

**Not established:** the engine has not been compared with any third-party
backtesting platform. The semantics are defined by the
[execution contract](simulation/execution_contract.md), not by agreement with
another tool.

## 5. Statistics

The statistics in v0.3 come from two sources.

**Extracted from the research code.** Quantile conventions (unweighted and
weighted), distribution diagnostics, forward return, label, MFE and MAE,
threshold transitions, excursions, run hazards and per-bucket outcome
summaries. The original functions were run on stored synthetic inputs (5,000
bars with Stretch, ESZS and Energy, a tie-heavy rounded series, runs of
rising and falling closes, and six weighted samples), and their outputs were
saved in `tests/fixtures/reference/stats_*`.
`tests/stats/test_reference_equivalence.py` requires:

- forward outcomes, transitions, excursions and unweighted quantiles to be
  identical;
- weighted quantiles to agree to within 10⁻¹² (the package normalizes
  weights itself, which can change the last bit);
- diagnostics that the original code only printed to agree to the printed
  precision.

One deliberate difference: a bucket with a single observation reports a
missing standard deviation, where the original printed 0.

**New.** Bootstrap, effect sizes, splits, records and the profiler have no
private counterpart. They are checked independently:

- Cliff's delta and the probability of superiority against brute-force pair counts;
- Cohen's d and Hedges' g against the `statistics` module and the gamma-function correction;
- iid bootstrap standard errors and interval widths against normal theory;
- block bootstraps on an AR(1) series against its known long-run variance;
- the stationary bootstrap's mean block length;
- contiguity of moving blocks;
- reproducibility from seeds;
- split boundaries and gaps;
- fingerprint sensitivity and round trips of experiment records.

Example 08 also reports interval coverage over repeated simulations.

## 6. State space

The nearest-neighbour code in v0.4 was extracted from two original
implementations, and each mode is checked against one of them.

**Complete mode: the original state-space classifier.** The original was
run with its scikit-learn search on 4,281 synthetic labelled states for 60
queries. Half of the queries were states from the data itself, which match
themselves at distance zero. Neighbour positions must be identical.
Distances, label probabilities, bias, margin, directional mass,
decisiveness, entropy confidence, the direction rule (with and without a
margin cut-off) and the outcome summaries must agree to within 10⁻¹²
relative.

**Pairwise mode: the original missing-tolerant analogue search.** Inputs:
- 3,000 states with 15% of values missing and a zero-variance feature;
- 40 queries, some with missing features and three with no eligible
  neighbour.

Neighbour positions must be identical. Scales must be equal. Distances,
similarities, exact-match-dominated weights and weighted quartiles must
agree to within 10⁻¹² relative. (The original sums with Python's built-in
`sum`, which is compensated from Python 3.12, so its own results can differ
in the last bit between Python versions.)

**Independent checks:**
- neighbours and weighted summaries against a brute-force computation;
- tie-breaking by position;
- every weighting option;
- entropy confidence against its closed form;
- the direction rule's tie and cut-off cases;
- exclusion windows;
- pairwise eligibility;
- validation errors;
- the scikit-learn backend against the NumPy backend (in a CI job with the
  `ml` extra);
- Brier score, log loss and calibration against hand-worked values;
- an out-of-sample evaluation on synthetic data whose skill must be near zero.

## 7. Examples and packaging

Every script in `examples/` and `scripts/` runs in the test suite from a
temporary directory. CI also builds the wheel, installs it into a clean
virtual environment without the repository on the path, and runs a smoke
test.

## 8. Comparison with TradingView

The indicators were first written in TradingView Pine Script. During
development, the original Python implementations of three indicators were
compared with TradingView's output of the same Pine scripts. The data was
493 bars of 15-minute index-futures data, with default parameters:

| Indicator | Series | Correlation | Mean abs. error | Notes |
| --- | --- | --- | --- | --- |
| Vector | velocity (bps/bar) | 0.9999974 | 0.0013 | 0.9999992 on the 438 bars with identical prices in both feeds |
| Crowding | percentile | 0.99985 | 0.12 | identical on 92% of bars; 0.99992 on bars with identical OHLCV |
| Energy | `energy_z` | 0.99954 | 0.016 | a residual of similar size remains on bars with identical prices; not isolated |

These results come from data that cannot be redistributed, so they cannot
be reproduced from this repository. Use [`compare_to_reference`](parity.md)
to repeat the comparison on your own data.

**Not established:** TradingView agreement for Stretch, Cumulative Stretch
and ESZS has not been formally measured. Displacement has no Pine Script
version; the Python implementation is canonical.

## Running the tests

```bash
pip install -e ".[dev]"
pytest              # everything
pytest -m "not slow"  # skip example and figure runs
```
