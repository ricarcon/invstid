"""Input preparation shared by the batch indicator functions."""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd

TIMESTAMP_COLUMN = "timestamp_utc"


def prepare_ohlcv(df: pd.DataFrame, required: Iterable[str]) -> pd.DataFrame:
    """Return a validated, chronologically ordered copy of ``df``.

    * ``timestamp_utc`` and every name in ``required`` must be present.
    * Timestamps are parsed as UTC. Naive timestamps are taken to be UTC.
    * Rows are sorted by time, duplicate timestamps keep their first row, and
      the index is reset.
    * Required price and volume columns are converted to floats; values that
      cannot be parsed become NaN.

    The input frame is never modified.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"expected a pandas DataFrame, got {type(df).__name__}")

    columns = [TIMESTAMP_COLUMN, *[c for c in required if c != TIMESTAMP_COLUMN]]
    missing = sorted(set(columns) - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    out = df.copy()
    out[TIMESTAMP_COLUMN] = pd.to_datetime(out[TIMESTAMP_COLUMN], utc=True)
    if out[TIMESTAMP_COLUMN].isna().any():
        raise ValueError(f"{TIMESTAMP_COLUMN} contains missing or unparseable values")

    out = (
        out.sort_values(TIMESTAMP_COLUMN, kind="mergesort")
        .drop_duplicates(subset=[TIMESTAMP_COLUMN], keep="first")
        .reset_index(drop=True)
    )
    for column in columns[1:]:
        out[column] = pd.to_numeric(out[column], errors="coerce").astype(float)
    return out
