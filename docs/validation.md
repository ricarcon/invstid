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

## 4. Examples and packaging

Every script in `examples/` and `scripts/` runs in the test suite from a
temporary directory. CI also builds the wheel, installs it into a clean
virtual environment without the repository on the path, and runs a smoke
test.

## 5. Comparison with TradingView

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
