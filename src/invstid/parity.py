"""Compare indicator output with reference values from another implementation.

Typical use is checking this package against a charting platform's export of
the same indicator on the same bars::

    reference = load_reference_csv("my_export.csv", time_column="time")
    computed = add_vector_features(my_bars)
    result = compare_to_reference(
        computed, reference, {"vector_velocity_bps": "Signed EMA Velocity"}
    )
    print(result.to_markdown())

Rows are matched on timestamp. Only rows where both sides have a value are
compared; the counts of missing values on each side are reported
separately, so warm-up differences are visible rather than hidden.

This module ships no reference data. Exports from commercial platforms and
market-data vendors usually cannot be redistributed, so keep them out of
version control.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from invstid._validation import TIMESTAMP_COLUMN

__all__ = ["DEFAULT_TOLERANCES", "ParityResult", "compare_to_reference", "load_reference_csv"]

DEFAULT_TOLERANCES: tuple[float, ...] = (1e-9, 1e-6, 1e-4, 1e-2)


def _as_float(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.astype(float)
    return pd.to_numeric(series, errors="coerce").astype(float)


def _parse_time(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().all() and len(numeric):
        unit = "ms" if numeric.abs().max() > 10_000_000_000 else "s"
        return pd.to_datetime(numeric, unit=unit, utc=True)
    return pd.to_datetime(series, utc=True)


def load_reference_csv(path: str | Path, time_column: str = "time") -> pd.DataFrame:
    """Read a reference CSV and add a ``timestamp_utc`` column.

    ``time_column`` may hold Unix seconds, Unix milliseconds or ISO-8601
    strings; naive strings are taken to be UTC.
    """
    frame = pd.read_csv(path, low_memory=False)
    if time_column not in frame.columns:
        raise ValueError(f"{path}: missing time column {time_column!r}")
    frame[TIMESTAMP_COLUMN] = _parse_time(frame[time_column])
    if frame[TIMESTAMP_COLUMN].isna().any():
        raise ValueError(f"{path}: unparseable values in {time_column!r}")
    return frame


@dataclass(frozen=True)
class ParityResult:
    """Per-column comparison metrics and the aligned rows they were computed from."""

    metrics: pd.DataFrame
    aligned: pd.DataFrame
    tolerances: tuple[float, ...]

    def within(self, column: str, tolerance: float) -> float:
        """Percentage of comparable rows of ``column`` whose absolute error is <= ``tolerance``."""
        diff = self.aligned[f"{column}__abs_error"].dropna()
        return float("nan") if diff.empty else float((diff <= tolerance).mean() * 100.0)

    def passed(self, tolerance: float, min_comparable: int = 1) -> bool:
        """True if every column has at least ``min_comparable`` comparable rows, all within ``tolerance``."""
        return bool(
            (self.metrics["comparable_rows"] >= min_comparable).all()
            and (self.metrics["max_abs_error"] <= tolerance).all()
        )

    def to_markdown(self, digits: int = 6) -> str:
        """Render the metrics table as GitHub-flavoured Markdown."""
        table = self.metrics.reset_index()
        header = "| " + " | ".join(str(c) for c in table.columns) + " |"
        rule = "| " + " | ".join("---" for _ in table.columns) + " |"
        rows = []
        for record in table.itertuples(index=False):
            cells = []
            for value in record:
                if isinstance(value, float):
                    cells.append("" if np.isnan(value) else f"{value:.{digits}g}")
                else:
                    cells.append(str(value))
            rows.append("| " + " | ".join(cells) + " |")
        return "\n".join([header, rule, *rows])


def compare_to_reference(
    computed: pd.DataFrame,
    reference: pd.DataFrame,
    columns: Mapping[str, str],
    *,
    on: str = TIMESTAMP_COLUMN,
    tolerances: Sequence[float] = DEFAULT_TOLERANCES,
) -> ParityResult:
    """Compare ``computed[c]`` with ``reference[columns[c]]`` on matching ``on`` values.

    ``columns`` maps computed column names to reference column names.
    Booleans are compared as 0/1.
    """
    if not columns:
        raise ValueError("columns must name at least one column pair")
    for frame, names, label in (
        (computed, list(columns), "computed"),
        (reference, list(columns.values()), "reference"),
    ):
        missing = sorted({on, *names} - set(frame.columns))
        if missing:
            raise ValueError(f"{label} frame is missing columns {missing}")
    tolerances = tuple(sorted(float(t) for t in tolerances))

    left = computed[[on, *columns]].copy()
    right = reference[[on, *columns.values()]].copy()
    left[on] = pd.to_datetime(left[on], utc=True)
    right[on] = pd.to_datetime(right[on], utc=True)
    for frame, label in ((left, "computed"), (right, "reference")):
        if frame[on].duplicated().any():
            raise ValueError(f"{label} frame has duplicate {on} values")
    right = right.rename(columns={ref: f"{comp}__reference" for comp, ref in columns.items()})
    aligned = left.merge(right, on=on, how="inner").sort_values(on).reset_index(drop=True)

    records = []
    for comp in columns:
        ours = _as_float(aligned[comp])
        theirs = _as_float(aligned[f"{comp}__reference"])
        diff = ours - theirs
        aligned[f"{comp}__abs_error"] = diff.abs()
        both = ours.notna() & theirs.notna()
        d = diff[both]
        record: dict[str, object] = {
            "column": comp,
            "reference_column": columns[comp],
            "matched_rows": len(aligned),
            "comparable_rows": int(both.sum()),
            "computed_missing": int((ours.isna() & theirs.notna()).sum()),
            "reference_missing": int((theirs.isna() & ours.notna()).sum()),
        }
        if len(d):
            abs_d = d.abs()
            worst = int(abs_d.idxmax())
            varying = len(d) > 1 and ours[both].std() > 0 and theirs[both].std() > 0
            corr = float(np.corrcoef(ours[both], theirs[both])[0, 1]) if varying else float("nan")
            record.update(
                pearson=corr,
                mean_abs_error=float(abs_d.mean()),
                rmse=float(np.sqrt((d**2).mean())),
                max_abs_error=float(abs_d.max()),
                mean_signed_error=float(d.mean()),
                max_error_at=str(aligned.loc[worst, on]),
            )
            for tol in tolerances:
                record[f"within_{tol:g}_pct"] = float((abs_d <= tol).mean() * 100.0)
        else:
            record.update(
                pearson=float("nan"),
                mean_abs_error=float("nan"),
                rmse=float("nan"),
                max_abs_error=float("nan"),
                mean_signed_error=float("nan"),
                max_error_at="",
            )
            for tol in tolerances:
                record[f"within_{tol:g}_pct"] = float("nan")
        records.append(record)

    metrics = pd.DataFrame.from_records(records).set_index("column")
    return ParityResult(metrics=metrics, aligned=aligned, tolerances=tolerances)
