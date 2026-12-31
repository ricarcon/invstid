# Parameter search

`invstid.optimize` searches a parameter space for the values that maximize
an objective you supply. It provides an exhaustive grid, a genetic algorithm
and simulated annealing. Each search records every evaluation, so you can
look at the whole search surface, not only its peak.

```python
from invstid.optimize import grid_search, genetic_search, simulated_annealing


def objective(params: dict) -> float:
    return -((params["window"] - 40) ** 2) - (params["threshold"] - 1.5) ** 2


grid = grid_search(objective, {"window": [20, 40, 60], "threshold": [1.0, 1.5, 2.0]})
grid.best_params, grid.best_score, grid.n_evaluations  # ({'window': 40, 'threshold': 1.5}, 0.0, 9)

ga = genetic_search(objective, {"window": (10, 100), "threshold": (0.5, 3.0)}, seed=1)
sa = simulated_annealing(
    objective,
    {"window": (10, 100, 5), "threshold": (0.5, 3.0, 0.1)},
    start={"window": 20, "threshold": 1.0},
    iterations=200,
    seed=1,
)
ga.history.tail(3)  # per-generation best, mean and median
sa.final_params, sa.best_params
```

The objective receives a `dict` of parameter values and returns a float to
maximize. NaN scores never count as an improvement. To minimize a quantity,
return its negative.

## Searching is not validating

The best of many noisy scores is biased upward: a search that tries 1,000
parameter combinations on one dataset will find one that looks good even if
no combination is better than any other. The search's own best score is
therefore **not** an estimate of how the chosen parameters will perform.

Search on training data only and evaluate the winner on data the search
never saw. With chronological data, use walk-forward splits:

```python
import numpy as np
import invstid
from invstid.optimize import grid_search
from invstid.stats import walk_forward_splits

bars = invstid.generate_ohlcv(6_000, seed=3)
next_return = bars["close"].pct_change().shift(-1)


def score_on(rows, params):
    """A toy objective: mean next-bar return while the close is above its rolling mean."""
    above = bars["close"] > bars["close"].rolling(params["window"]).mean()
    return float(next_return.iloc[rows][above.iloc[rows]].mean())


space = {"window": [10, 20, 40, 80, 160]}
in_sample, out_of_sample = [], []
for train, test in walk_forward_splits(len(bars), n_splits=4, gap=200):
    search = grid_search(lambda p: score_on(train, p), space)
    in_sample.append(search.best_score)
    out_of_sample.append(score_on(test, search.best_params))
np.mean(in_sample), np.mean(out_of_sample)  # the second is the honest estimate
```

[Example 13](../examples/13_research_workflow.py) applies this pattern end to
end on synthetic data. There, the in-sample best is positive and the
out-of-sample result is close to zero, as it must be on data with no
structure. Report the number of candidates searched with any result.

## Grid search

`grid_search(objective, space)` evaluates every combination of the candidate
values in `space` (a mapping from parameter name to a sequence of values).
Combinations are enumerated in the order of `space`, with the last parameter
varying fastest. The best combination is the first one with the highest
score. Values may be of any type, such as strings or booleans.

## Genetic algorithm

`genetic_search(objective, bounds, ...)` evolves a population of real-valued
parameter vectors within `bounds` (name → `(low, high)`):

1. The initial population is drawn uniformly within the bounds; when a
   `constraint` is given, draws are repeated until feasible (at most
   `20 × pop_size` attempts).
2. Each generation keeps the `elitism` best individuals unchanged and fills
   the rest by:
   - **tournament selection**: the best of `tournament_k` individuals drawn
     without replacement;
   - **blend crossover**, with probability `crossover_rate`: per gene,
     $c_1 = w a + (1 - w) b$ and $c_2 = w b + (1 - w) a$ with
     $w \sim U(-0.25, 1.25)$, which allows slight extrapolation beyond the
     parents;
   - **Gaussian mutation**: each gene, with probability `mutation_rate`, adds
     $N(0, \sigma_j)$, where $\sigma_j$ defaults to 10% of the gene's range.

   Values outside the bounds are reflected back inside; children that
   violate the `constraint` are discarded.
3. The search stops after `generations` generations, or earlier after
   `patience` generations without a new best.

Scores are cached on parameters rounded to `round_key` decimals (default 4),
so a repeated candidate is evaluated only once. Random draws come from
`numpy.random.RandomState(seed)`, so a seed always reproduces the same search.

| Parameter | Default |
| --- | --- |
| `pop_size`, `generations` | 40, 60 |
| `tournament_k` | 3 |
| `crossover_rate`, `mutation_rate` | 0.85, 0.25 |
| `mutation_sigma` | 10% of each range |
| `elitism`, `patience` | 2, 15 |
| `seed`, `round_key` | 42, 4 |

## Simulated annealing

`simulated_annealing(objective, space, start, ...)` walks from `start`. At
iteration $i$ of $n$:

$$
T_i = T_{\text{start}} \left(\frac{T_{\text{end}}}{T_{\text{start}}}\right)^{i/n}
$$

One parameter, chosen uniformly, moves one `step` up or down, clamped to its
range. A better candidate is always accepted, and so is one with an equal
score. A worse candidate is accepted with probability
$\exp((s_{\text{new}} - s_{\text{current}}) / (T_i + 10^{-9}))$. Defaults:
$T_{\text{start}} = 1$, $T_{\text{end}} = 0.01$. The temperature is on the
scale of the objective, so rescale the objective (or the temperatures) for
the acceptance rate you want.

The result gives both the best state visited (`best_params`) and the state
the chain ended in (`final_params`). These can differ: late in the run the
chain may have accepted a worse move. Parameters in `start` that are not in
`space` are passed to the objective unchanged.

## Result

Every search returns an `OptimizationResult`:

| Field | Content |
| --- | --- |
| `method` | `"grid"`, `"genetic"` or `"annealing"` |
| `best_params`, `best_score` | The highest-scoring parameters evaluated (the first, on ties); `None` and `-inf` if no score exceeded `-inf` |
| `evaluations` | One row per objective evaluation, in order: parameters, `score`, and `generation` or `iteration` |
| `history` | Per generation (best so far, generation best, mean, median) or per iteration (temperature, move, score, accepted) |
| `final_params`, `final_score` | Annealing only: where the chain ended |
| `n_evaluations` | Number of objective evaluations |

## Provenance and validation

The three algorithms come from the original research system's parameter
optimizers. Those were tied to one strategy configuration and one backtest
runner; here they take any objective. Run on synthetic objectives, the
package reproduces the originals **exactly**:

- the grid search's evaluations and best point;
- the genetic algorithm's evaluations, per-generation statistics and early
  stopping, in four settings with and without a constraint;
- the annealing chain's moves, acceptances and final state, in three
  settings.

The tests compare with stored fixtures; see [validation](validation.md).

Differences from the originals, none of which changes a validated result:

- The random generators are local (`RandomState(seed)` and
  `random.Random(seed)`), not the global ones, so a search does not disturb
  other code's random state. Their streams are the same.
- The genetic algorithm's ordering constraint and four-parameter shape became
  an optional `constraint` and any number of parameters. Its default mutation
  scale became 10% of each range.
- With `elitism=0` the genetic algorithm keeps no elites. The original
  carried the whole population forward in that case.
- The original annealer reported its final state as its best. Here both are
  reported.
- No progress is printed.
