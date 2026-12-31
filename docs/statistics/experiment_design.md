# Experiment design and reproducibility

## Chronological splits

Random train/test splits leak information in time series: neighbouring
bars are correlated, and an outcome measured over the next *h* bars overlaps
the bars that follow. Split by time, and leave a gap.

```python
from invstid import stats

train_idx, test_idx = stats.holdout_split(len(bars), test_fraction=0.3, gap=12)
```

The last 30% of rows is the test set. The `gap` rows before it belong to
neither set. Set the gap to at least the longest forward horizon in the
study, so that no training outcome is measured on test bars.

For repeated evaluation, walk forward:

```python
for train_idx, test_idx in stats.walk_forward_splits(len(bars), n_splits=5, gap=12):
    ...
```

The final `n_splits × test_size` rows are cut into consecutive test blocks
(`test_size` defaults to `n // (n_splits + 1)`). Each block is trained on
everything before it (`expanding=True`) or on the most recent
`min_train_size` rows (`expanding=False`), less the gap.

**Discipline.** Choose parameters, thresholds and buckets on training data
only. Look at the test set once. Each extra look turns it into training
data.

## Experiment records

An `ExperimentRecord` captures what is needed to rerun and audit a study:

```python
record = stats.ExperimentRecord.create(
    "stretch-profile",
    seed=17,
    parameters={"horizon": 12, "test_fraction": 0.3},
    data={"bars": bars},  # stored as a SHA-256 fingerprint, not the data itself
)
rng = record.rng()  # a NumPy generator seeded from the record
...
record.add_result("holdout", result.as_dict())
record.save("results/stretch-profile.json")
```

The JSON file holds the name, seed, parameters, data fingerprints, the
Python, NumPy, pandas and INVSTID versions, a UTC creation time, results and
notes. `ExperimentRecord.load(path).matches_data("bars", bars)` confirms that
a rerun uses the same inputs.

`fingerprint(data)` hashes a DataFrame, Series or array through a canonical
CSV rendering (17 significant digits, labels included). The fingerprint
therefore depends on the values, not on memory layout. It can still change
when a library changes how it formats values (for example timestamps), so
compare fingerprints made with the same library versions, which the record
stores.

## Checklist

1. Fix the question, the horizons and the buckets before looking at outcomes.
2. Generate or load data; fingerprint it in an `ExperimentRecord`.
3. Split chronologically with a gap of at least the longest horizon.
4. Explore on training data only; record every variant tried, not just the best.
5. Use block-bootstrap intervals with a block length of at least the horizon.
6. Report effect sizes with intervals, not only whether an interval excludes zero.
7. Check the chosen result once on the held-out data and save the record.
