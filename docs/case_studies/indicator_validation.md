# Case study: indicator validation and platform parity

How INVSTID's indicators were checked: first that each calculation does what
its definition says, then that it agrees with the charting platform the
indicators were first written for. The second step is harder than it looks.
Most disagreement between two platforms comes from their data, not their
formulas, and a careful comparison has to separate the two.

This page has two kinds of content, kept apart:

- **Established findings** were measured during the original research on
  licensed market data that cannot be redistributed. They are reported, not
  reproduced.
- **Illustrative results** are generated here, on synthetic data, by
  [`examples/case_studies/indicator_validation.py`](../../examples/case_studies/indicator_validation.py).
  They show the method and can be rerun by anyone. They are not evidence about
  any market.

## Method

1. **Write the definition down first.** Each indicator page gives its
   formula, warm-up rule and missing-value handling. A test can only check a
   calculation against something written.
2. **Recompute independently.** Write the calculation again from the
   definition, in the plainest code possible (Python loops, the `statistics`
   module, NumPy's percentile), sharing nothing with the package except
   constants. Agreement to floating-point precision shows the package and the
   definition say the same thing.
3. **Check properties.** Signs, bounds, flags that must follow from values,
   streaming versus batch identity, invariance to unrelated columns.
4. **Compare with the other platform on the same bars.** Export the
   platform's values *and its OHLCV*, join on timestamps, and compare the
   prices before the indicators.
5. **Split by data agreement.** Report agreement on all bars and separately on
   bars whose prices agree exactly. A difference that persists on those bars
   points at the implementation, unless the indicator carries earlier bars in
   its state (see the illustrative results below).
6. **Treat the remainder as open.** Name what was not explained.

[`invstid.compare_to_reference`](../parity.md) does the join and reports
correlation, error and tolerance bands for steps 2 and 4.

## Established findings

The original Python implementations were compared with TradingView's output
of the original Pine Script indicators on 493 matched 15-minute bars of
equity-index futures data, with default parameters.

**The data differed before any indicator did.** Highs and lows agreed on
every bar. Opens agreed exactly on 489 bars (99.19%), closes on 442 (89.66%);
98.78% of closes were within one tick (0.25 points). 438 bars agreed on all
four prices.

| Indicator | Series | All 493 bars | 438 identical-price bars |
| --- | --- | --- | --- |
| Vector | velocity | correlation 0.9999974, MAE 0.0013 bps | 0.9999992 |
| Crowding | percentile | 0.99985, MAE 0.12 | 0.99992 (identical OHLCV) |
| Energy | per-bar impulse z | 0.99938, MAE 0.0057 | 0.999997, MAE 0.0016 |
| Energy | `energy_z` | 0.99954, MAE 0.016 | 0.99955, MAE 0.016 |
| Impulse | body stress | 0.99959, MAE 0.62 | 0.99974, MAE 0.57 |
| Impulse | time-of-day bucket | 100% identical | |
| Impulse | extreme-bar flags | 100% identical (3 upside and 1 downside extremes) | |

What was concluded, and what was not:

- Vector, Crowding and Energy's per-bar impulse agree to within the precision
  the data allows: restricting to identical-price bars removes most of the
  difference.
- **Energy z** keeps the same small residual on identical-price bars. Its
  per-bar input agrees almost exactly there, so the residual arises later in
  the calculation. Its source was not isolated.
- **Impulse** time-of-day buckets and extreme-bar flags agree exactly, but
  only four extreme bars occurred, so the flag agreement is weak evidence.
  Its percentile thresholds differ *systematically*: the Python thresholds
  are lower on average by 2.37 points (upside) and 1.57 points (downside),
  also on identical-price bars. This is an open item. It may come from
  history before the first exported bar, since each bucket's threshold
  depends on its last 100 bodies, but that was not established.
- Stretch, Cumulative Stretch, ESZS and the supplementary indicators other
  than Impulse were not compared with TradingView. Displacement has no Pine
  Script version.

These figures are also summarized in [validation](../validation.md#9-comparison-with-tradingview).

## Illustrative results (synthetic, generated here)

**Independent recomputation.** The script rewrites Impulse body stress from
its definition: its own local-time bucket lookup, separate green and red
histories per bucket, scoring before insertion, and NumPy's linear
percentile. On 12,000 synthetic bars it agrees with the package on all 10,200
scored bars to 1.1×10⁻¹³, and both sides leave the same bars unscored.

The first draft of that recomputation did *not* agree: it scored bars as soon
as a bucket had any history, while the definition waits until a bucket holds
a full `lookback` of bodies. 1,782 bars were scored on one side only. This is
what an independent recomputation is for: a disagreement sends you back to
the written definition, and either the code or the reading of it is wrong.

**Vendor sensitivity.** The script then builds a second feed from the same
bars, moving the close of about 10% of bars and the open of about 1% by one
tick, the rates at which the two feeds above disagreed. It computes
indicators on both feeds and compares them, after warm-up:

| Series | Correlation, all bars | Correlation, identical-price bars | Error kept on identical-price bars |
| --- | --- | --- | --- |
| Energy pressure z | 0.99984 | 0.999992 | 39% |
| Impulse body stress | 0.99993 | 0.99997 | 38% |
| Vector velocity | 0.9999996 | 0.9999998 | 66% |
| Energy z | 0.99983 | 0.99984 | 98% |
| Crowding percentile | 0.99895 | 0.99896 | 98% |

The last column is the mean absolute error on identical-price bars as a share
of the error on all bars. Here the implementation is identical on both feeds
by construction, so every difference comes from the data. Yet removing the
bars whose prices differ removes only part of it, and for Energy z and
Crowding almost none. These indicators carry every earlier bar in rolling
sums or EMAs, so one differing close affects the following bars too, whose
prices agree.

The pattern matches the established findings: Energy's per-bar impulse
agreed almost exactly on identical-price bars while Energy z kept its
residual. The synthetic result shows that data differences *can* produce
that pattern without any implementation difference. It does not show that
they did in the original comparison.

## Lessons

- Compare the bars before comparing the indicators, and report how many
  agree exactly.
- An identical-price subset isolates implementation differences only for
  indicators whose value depends on the current bar. For recursive and
  rolling indicators, a cleaner test is to feed both platforms the *same*
  bars, for example by importing the bars into the platform.
- Long warm-ups matter: an export that starts mid-history cannot reproduce
  state built from earlier bars.
- Agreement on flags that are rarely true is weak evidence; count the
  positives.
- Write down what remains unexplained.

```bash
python examples/case_studies/indicator_validation.py
```
