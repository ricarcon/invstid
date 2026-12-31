# Parity checks

`invstid.compare_to_reference` measures how closely INVSTID's output agrees
with another implementation: a charting platform's export, another codebase,
or an independent recomputation.

```python
import invstid

bars = ...  # the exact bars the reference was computed on
reference = invstid.load_reference_csv("export.csv", time_column="time")
computed = invstid.add_vector_features(bars)

result = invstid.compare_to_reference(
    computed,
    reference,
    {"vector_velocity_bps": "Signed EMA Velocity"},  # computed column -> reference column
    tolerances=(1e-9, 1e-6, 1e-4, 1e-2),
)
print(result.to_markdown())
result.passed(1e-6)  # True if every column is within 1e-6 on all comparable rows
result.aligned  # the joined rows, with per-column absolute errors
```

`load_reference_csv` accepts Unix seconds, Unix milliseconds or ISO-8601 times.

## Metrics

| Metric | Meaning |
| --- | --- |
| `matched_rows` | Timestamps present in both frames |
| `comparable_rows` | Matched rows where both values are present |
| `computed_missing`, `reference_missing` | Rows where only one side has a value (e.g. different warm-up lengths) |
| `pearson`, `mean_abs_error`, `rmse`, `max_abs_error`, `mean_signed_error` | Agreement on comparable rows |
| `max_error_at` | Timestamp of the largest absolute error |
| `within_<tol>_pct` | Percentage of comparable rows within each tolerance |

## Interpreting results

- **Use identical input bars.** Most real-world disagreement comes from the
  data, not the formula. Feeds differ in session times, roll handling,
  volume and occasional prices. Compare OHLCV first, and look separately at
  the rows where it matches exactly.
- **Allow for warm-up.** Indicators with long windows or recursive EMAs depend
  on history before the first exported bar. Start the comparison after the
  longest window has filled on *both* sides, or pass enough history.
- **Display rounding.** Exports are often rounded (e.g. to 4 decimals). The
  tolerance table shows this directly: 0% within 1e-9 but 100% within 1e-4.

`examples/03_parity_check.py` demonstrates an exact match and a rounded,
truncated export.

## Data licensing

Charting-platform exports and vendor data are normally licensed for personal
use only. Keep them out of version control. This repository contains no
market data.
