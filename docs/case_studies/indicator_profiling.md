# Case study: statistical profiling of an indicator

How to describe an indicator before asking whether it predicts anything:
where it sits, how long it stays, where it goes next, and only then what
follows it, with intervals and effect sizes for every comparison. The
example indicator is the average Stretch of
[Cumulative Stretch](../indicators/cumulative_stretch.md) (its 10-bar mean
of Stretch, with EMA 50 and a 200-bar z-score window).

This page has two kinds of content, kept apart:

- **Established findings** come from the original study, on licensed
  intraday futures data that cannot be redistributed. Only properties of the
  indicator itself and methodological lessons are reported. Results about
  forward returns are summarized qualitatively, because they are specific to
  that market and sample.
- **Illustrative results** are generated here, on synthetic data, by
  [`examples/case_studies/indicator_profiling.py`](../../examples/case_studies/indicator_profiling.py).
  They show the method and can be rerun by anyone. They are not evidence about
  any market.

## Method

1. **Fix the configuration and check it.** Record every parameter in an
   [experiment record](../statistics/experiment_design.md) before looking at
   results.
2. **Describe the indicator alone.** Distribution and bucket shares;
   persistence; transitions. These need no price data beyond the indicator.
3. **Separate populations.** A bar population (how many bars sit in a
   bucket) is not an episode population (how many separate visits there
   were), and neither is a directional run (how long the indicator keeps
   moving one way).
4. **Label symmetrically.** Compare the two sides of zero as toward and away
   from zero, not as rising and falling.
5. **Only then look forward.** Use [forward outcomes](../statistics/overview.md#forward-outcomes),
   block-bootstrap intervals (forward windows overlap, so bars are not
   independent) and [effect sizes](../statistics/bootstrap_and_effect_sizes.md).
6. **Mark what is observable in real time.** A condition that uses
   information from after the bar, such as an episode's final length or its
   deepest point, describes the past and cannot be acted on.

## Established findings

The original study profiled average Stretch on more than 350,000 intraday
bars (25,726 bucket episodes).

**Configuration.** The first pass of the study used a 20-bar z-score window,
inherited by accident from Stretch's own default instead of the intended
200. It was caught, the window was corrected, and every finding was rebuilt
on the corrected configuration; the superseded results were kept for
provenance only. `CumulativeStretchConfig` now sets the 200-bar window
explicitly for this reason.

**Distribution.** 67.3% of bars lay within ±1, 25.4% between 1 and 2 in
absolute value, and **7.3% beyond ±2**. Beyond ±2 is an extreme, but about
one bar in fourteen, not a rare tail, and it should not be described as a
small-probability threshold. The distribution was heavier-tailed than
normal (excess kurtosis 1.15) and close to symmetric.

**Persistence.** Episodes in the central buckets lasted longest; the
shoulder buckets (1 to 2 in absolute value) were the least persistent, and
the extreme buckets lay in between (median episode length 7 to 10 bars in
every bucket). The central buckets hold a larger share of bars than of
episodes because their episodes are longer, not because they are entered
more often. Directional runs (consecutive rising or falling bars) had a
median of 3 to 4 bars, much shorter than bucket episodes: the indicator
often reverses within a bucket.

**Transitions.** 99.996% of the 25,725 transitions between buckets went to an
adjacent bucket; one jumped two buckets. The extremes were entered and left
only through their neighbouring bucket. Transitions were nearly symmetric
between the two sides of zero.

**The labelling pitfall.** Read with raw rising/falling labels, the two
extremes looked very different: the median "rising" run below −2 was 11 bars
and above +2 was 1 bar. Below zero, rising means moving toward zero; above
zero, it means moving away. Relabelled as toward and away from zero, the two
sides were nearly mirror images. The asymmetry came from the labels.

**Forward outcomes (qualitative).** The indicator's level and, more
strongly, its recent speed of change were associated with the *size* of
subsequent price movement, consistently in every bucket and with moderate
effect sizes. Neither was associated with the *direction* of subsequent
movement to a degree that mattered in practice: some directional
differences were statistically detectable because the sample was very
large, but their effect sizes were negligible. Summary: the indicator
measures **movement intensity, not direction**.

**Real-time versus retrospective.** A reversal pattern appeared after the
*deepest* bar of completed extreme episodes. Which bar is the deepest is
known only after the episode ends, so the study classified it as
retrospective and kept it apart from every real-time finding.

## Illustrative results (synthetic, generated here)

The script profiles average Stretch on 119,743 synthetic 5-minute bars. The
generator has volatility regimes but no directional structure.

| Step | Synthetic result |
| --- | --- |
| Distribution | 65.6% within ±1, 28.2% between 1 and 2, 6.3% beyond ±2 |
| Populations | central buckets: 34.3% and 31.3% of bars, but 30.9% and 30.0% of episodes; shoulders the reverse |
| Persistence | median bucket episode 9 bars, median directional run 4 bars |
| Transitions | 8,991 transitions, all to an adjacent bucket |
| Labelling | rising on 47.8% of bars below −2 and 52.5% above +2; moving toward zero on 47.8% and 47.5% |

The synthetic indicator shares the structural properties of the established
findings. That is expected: they follow from how the indicator is built
(a 10-bar mean of a smoothed z-score moves gradually), not from the market.

**Forward outcomes.** Comparing extreme bars (|s| ≥ 2) with central bars
(|s| < 1) over the next 10 bars, with a moving-block bootstrap:

| Outcome | Difference in means, 95% interval | Hedges' g | Cliff's delta |
| --- | --- | --- | --- |
| absolute return (intensity) | +0.00068 [+0.00053, +0.00085] | +0.32 | +0.16 |
| return toward zero (direction) | +0.00007 [−0.00018, +0.00029] | +0.02 | +0.01 |

On these data the intensity association comes from the volatility regimes:
the indicator is a z-score over 200 bars, so a shift to a more volatile
regime produces both larger readings and larger subsequent moves. There is
no directional effect to find. The direction interval includes zero here,
but an effect of g = 0.02 would exclude zero with enough bars, which is
why the effect size belongs beside every interval.

**The look-ahead trap.** For the 677 completed extreme episodes, the mean
10-bar return toward zero after the episode's *first* bar was +0.00002
[−0.00027, +0.00031]; after its *deepest* bar it was +0.00129 [+0.00100,
+0.00155]. The generator has no reversal structure, so the second number is
produced entirely by choosing the bar with hindsight: the deepest bar is by
definition followed by a move back.

## Lessons

- Check the configuration that produced the numbers, especially defaults
  inherited from another component.
- Report bar shares, episode counts and run lengths separately.
- Compare the two sides of zero as toward and away.
- Report an effect size beside every interval; with large samples,
  "significant" says little.
- Use a block bootstrap when forward windows overlap.
- Keep retrospective conditions out of anything presented as real-time.
- Structural properties of an indicator can be inherited from its
  construction. Check them on synthetic data before attributing them to a
  market.

```bash
python examples/case_studies/indicator_profiling.py
```
