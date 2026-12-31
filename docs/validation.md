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
The comparison ran on every supported pandas version in CI up to version
0.4.0; see section 10 for how releases are validated now.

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
- the scikit-learn backend against the NumPy backend (with the `ml`
  extra);
- Brier score, log loss and calibration against hand-worked values;
- an out-of-sample evaluation on synthetic data whose skill must be near zero.

## 7. Version 0.5 additions

Each extracted component was run, in its original form, on synthetic inputs,
and the outputs were stored as fixtures. Recomputed with the package on the
platform that produced the fixtures, every value is **bit-for-bit
identical**. On other platforms, Python versions and NumPy builds,
summation order differs: on the Linux, macOS and Windows CI runners
(Python 3.10–3.13) the largest difference was 6.5×10⁻¹² relative. The tests for ATR, SESO, DailyZ and Session VWAP, the
terrain and heatmap models and the leg predictors therefore compare
floating-point values to a relative tolerance of 10⁻⁹ (absolute 10⁻¹²).
Identifiers, positions, bins, counts and labels, Impulse, the data tooling
and the leg outcome definitions are compared exactly.

**Supplementary indicators.** ATR, SESO, DailyZ and Session VWAP (19
columns, for the CME, New York calendar-day and UTC-day sessions) on the
three indicator datasets of section 1. All identical. Hand-worked cases
cover both ATR smoothing modes, the regression slope, flat windows and
session boundaries.

**Impulse.** Body stress and both thresholds on the three indicator
datasets, with default settings and two shorter lookbacks (the fixtures),
and on two generated 40,000-bar datasets and an unsorted 5,000-bar dataset
with missing prices, with five settings: identical, including buckets and
extreme flags. The streaming class gives the same values as the batch
function. Hand-worked cases cover scoring before updating, separate bucket
and colour histories, bars outside every bucket and the doji option.

**Data.** 20,000 synthetic trades with irregular gaps and about 0.3% bad
prices (missing, NaN, infinite) were turned into 60-, 120- and 300-second
candles by the original candle builder and by `CandleBuilder`: identical
(the 120-second candles are a fixture). 2,850 one-minute bars with 150
removed (so some buckets hold a single bar) were aggregated into two-minute
bars: identical opens, highs, lows, closes, volumes, trade counts and bar
counts. The bar rules accept and reject the same bars as the original
validation on ten constructed cases, and `price_on_grid` agrees on its edge
cases.

**Terrain and heatmap.** A synthetic universe of 13 instruments with
different lengths, a flat stretch (zero-variance windows), missing days and
one series too short for the window. Snapshots at three settings (window and
bins 60/25, 252/40, 20/7): bin edges, densities, peaks, tail masses, current
z-scores, hot and cold lists, concentration, top-k share, entropy and notes
are identical. Aligned time series: identical. Heatmap: 160 node lists (ten
dates × every colour, size and grouping option), including an instrument
without prices and one without a market value, are identical, and so is the
baseline over ten dates.

**Leg prediction.** 2,110 ZigZag legs from 30,000 synthetic bars, with ATR
as the scale; the original methods received them through minimal stand-ins
for their own leg type. The next-leg outcomes of 2,109 leg pairs are
identical. So are the unconditional summary, the bucketed summaries for
every leg (13 buckets, including a missing-value bucket and unseen
buckets), and KNN and inverse-distance KNN predictions for 150 queries with
15% missing features, an exact match and a query with nothing to compare, at
four settings of `k`, minimum overlap and weighting: neighbour positions,
distances, probabilities and quartiles.

The ZigZag detector and the leg features are new. They are tested on
hand-built price paths (pivot confirmation, the same-bar extension rule, the
start-up tie rule) and on properties: alternation, confirmation after the
pivot, pivots at highs and lows, and the reversal amount.

**Construction effects.** Example 10 shows that predicting full reversals
from leg size beats the base rate even on a random walk, because of how
ZigZag legs are built. The [leg documentation](legs/overview.md) explains
this; it is a property of the definitions, not evidence of predictability.

## 8. Examples and packaging

Every script in `examples/`, `examples/case_studies/` and `scripts/` runs in
the test suite from a temporary directory. Release validation also builds the wheel, installs it
into a clean virtual environment without the repository on the path, and
runs a smoke test.

## 9. Comparison with TradingView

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

## 10. Platform coverage

Versions 0.1.0 to 0.4.0 were tested in GitHub Actions on Linux, Windows and
macOS for Python 3.10–3.13, against the minimum supported NumPy and pandas,
and with the optional scikit-learn backend, before each merge.

GitHub Actions has since been disabled for this repository, and validation is
local. **Cross-platform validation of 0.5.0 is incomplete.** Its final
commit was validated on Windows with Python 3.12: current NumPy and pandas,
NumPy 1.26.4 with pandas 2.1.4, and the scikit-learn backend. An
earlier revision ran on the Linux, Windows and macOS runners. There, only the
reference-equivalence tests named in section 7 differed, by at most
6.5×10⁻¹² relative, which led to the tolerance described there. The final
commit has not been run on Linux or macOS, or on Python 3.10, 3.11 or 3.13.

**1.0.0 was validated locally on Windows 11 with Python 3.12.10 only:**

| Configuration | NumPy | pandas | Other | Tests |
| --- | --- | --- | --- | --- |
| Current dependencies, warnings as errors | 2.6.0 | 3.1.2 | matplotlib | full suite, including every example and case-study script |
| Oldest dependencies installable on Python 3.12, warnings as errors | 1.26.4 | 2.1.4 | matplotlib 3.8.4 | suite without the slow example runs |
| Optional scikit-learn backend, warnings as errors | 2.6.0 | 3.1.2 | scikit-learn 1.10.0 | suite without the slow example runs |
| Clean install of the built wheel, `viz` and `ml` extras | current | current | | smoke test outside the repository |

The declared minimums, NumPy 1.24 and pandas 2.0, have no builds for
Python 3.12 and were last tested in CI with version 0.4.0. **Linux, macOS
and Python 3.10, 3.11 and 3.13 were not tested for 1.0.0.** The reference
tests carry the tolerance of section 7 for the platform differences seen
before.

## 11. Version 1.0 additions

**Optimizers.** The original grid, genetic-algorithm and annealing
optimizers were run on two synthetic objectives defined in
`tests/test_optimize.py` (arithmetic only), and their outputs were stored as
fixtures. The package reproduces them: all 108 grid evaluations and the best
point; for the genetic algorithm in four settings (four seeds, three
with an ordering constraint, one stopping early at generation 24), every
evaluation in order, the generation of each, and the per-generation best,
mean and median; for annealing in three settings (60 to 250 iterations),
every move, acceptance and score, and the final state. On the producing
platform the values are identical; the tests use the relative tolerance of
section 7, because random draws pass through platform maths libraries.
Counts, generations and acceptances are compared exactly. The documented
differences from the originals (local random generators with the same
streams, the generalized constraint, `elitism=0`, separate best and final
states) are covered by their own tests; see [parameter search](optimize.md).

**Workflow and case studies.** `examples/13_research_workflow.py` and the
three scripts in `examples/case_studies/` run in the test suite like every
example, and the tests check the results the case studies quote as
methodological checks: an independent recomputation of Impulse body stress
within 10⁻⁹ with identical unscored bars, and exact agreement between
`SignalStrategy` and an independent simulator on identity, fields and
aggregates.

**SignalStrategy across session gaps.** That comparison found a defect,
fixed in 1.0.0: when a holding period spanned a session or weekend gap,
`SignalStrategy` skipped stop and target checks on the bars after the gap.
A regression test builds such a gap explicitly. The engine's reference
equivalence (section 4) is unaffected, because `BarCountHorizon` is
unchanged. See the [simulation case study](case_studies/simulation_validation.md).

**Public API compatibility.** Every public name of 0.5.0 (352 names in 58
modules, the package and each public module's `__all__`) is present in
1.0.0 with the same parameters and defaults. The 0.5.0 test suite, run
unchanged against 1.0.0, passes except for two assertions that list
release contents: the version number and the list of example scripts. See
section 10 for the platforms.

## Running the tests

```bash
pip install -e ".[dev]"
pytest              # everything
pytest -m "not slow"  # skip example and figure runs
```
