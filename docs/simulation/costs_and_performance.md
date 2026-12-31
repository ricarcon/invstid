# Costs and performance

The engine reports **gross** outcomes: fills and exits at the prices its
fill model and chronology determine, with no fees, slippage or rounding.
Costs and performance summaries are separate, explicit steps so that a
gross result never silently depends on a cost assumption.

## Costs

```python
from invstid.simulation import CostModel, apply_costs, execution_records_to_dataframe

records = execution_records_to_dataframe(result.executions)
costed = apply_costs(records, CostModel(commission_per_side=0.25, slippage_per_side=0.25))
```

A `CostModel` holds round-trip costs in price points:

    cost = 2 × (commission_per_side + slippage_per_side)
           + slippage_bps × 10⁻⁴ × (|entry price| + |exit price|)

`apply_costs` returns a copy with new columns, and never modifies the gross ones:

| Input | Added columns |
| --- | --- |
| Execution records (`realized_points`, `initial_risk`) | `cost_points`, `net_points`, `net_r = net_points / initial_risk` |
| Trade records (`pnl`) | `cost_points`, `net_pnl` |

Rows without a fill or an exit get NaN costs. Costs are in price points per
unit; there is no position sizing, so convert to currency yourself with your
contract multiplier or share count.

A cost of one tick on a ten-tick stop costs 0.1R per trade. Tight stops make
results very sensitive to costs, which is why example 05 prints both.

## Performance

```python
from invstid.simulation import drawdown, equity_curve, performance_summary

curve = equity_curve(costed, value="net_r")  # cumulative outcome by exit time
dd = drawdown(curve)  # distance below the running peak (≤ 0)
summary = performance_summary(costed, value="net_r")
```

The functions take any frame with an outcome column (`value`) and an exit
time column (`time`, default `exit_time`). Rows with a missing outcome, such
as unfilled or unresolved candidates, are left out. Outcomes are sorted by
exit time.

| Statistic | Definition |
| --- | --- |
| `trades` | Number of outcomes |
| `total`, `mean`, `median` | Of the outcomes |
| `std` | Sample standard deviation (ddof = 1) |
| `win_rate` | Positive outcomes ÷ non-zero outcomes |
| `profit_factor` | Sum of wins ÷ magnitude of the sum of losses (`None` without losses) |
| `average_win`, `average_loss`, `largest_win`, `largest_loss` | Of positive and negative outcomes |
| `max_drawdown` | Most negative point of the drawdown, with the peak starting at 0 |
| `max_consecutive_losses` | Longest run of negative outcomes |
| `mean_over_std` | Mean ÷ std per trade; not annualized |

Undefined statistics are `None`.

### Relation to `execution_metrics`

`execution_metrics` reconciles every candidate: it counts dispositions, keeps
unresolved fills visible and offers a conservative −1R sensitivity.
`performance_summary` describes only the path of resolved outcomes. Use both:
a strong summary built on a small fraction of resolved fills is not a strong
result.

### Assumptions

- One position at a time, or independent opportunities whose outcomes are
  simply added. There is no capital, leverage or overlapping-exposure model.
- `mean_over_std` is a per-trade ratio, not a Sharpe ratio; it ignores time
  between trades.
- A single run says nothing about statistical significance. Report the
  standard error (`std / √trades`) at a minimum. Statistical tools for dependent
  data are planned for v0.3 (see the [roadmap](../roadmap.md)).
