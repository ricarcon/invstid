"""Cumulative Stretch: the magnitude and persistence of sustained extension.

Definitions (defaults in brackets)::

    s_t                  = Stretch z_adjusted computed with its own StretchConfig
                           [ema_length 50, window_size 200, gap normalization on]
    cumulative_stretch_t = sum of s over the last N bars        [N = cumulative_window = 10]
    average_stretch_t    = cumulative_stretch_t / N

``average_stretch`` is a fixed rescaling of ``cumulative_stretch``, provided
for readability; the two are one signal, not two.

The underlying Stretch uses a 200-bar z-score window, not Stretch's own
default of 20. Only the base series is returned (as
``cumulative_stretch_base_z``), so this function can be combined with
:func:`~invstid.indicators.stretch.add_stretch_features` on the same frame
without column clashes.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from invstid._validation import TIMESTAMP_COLUMN, prepare_ohlcv
from invstid.indicators.stretch import StretchConfig, add_stretch_features

__all__ = ["CumulativeStretchConfig", "add_cumulative_stretch_features"]


@dataclass(frozen=True)
class CumulativeStretchConfig:
    """Parameters for :func:`add_cumulative_stretch_features`."""

    stretch: StretchConfig = field(default_factory=lambda: StretchConfig(ema_length=50, window_size=200))
    cumulative_window: int = 10

    def __post_init__(self) -> None:
        if self.cumulative_window < 1:
            raise ValueError("cumulative_window must be >= 1")


def rolling_accumulation(base_z: pd.Series, cumulative_window: int) -> pd.DataFrame:
    """Rolling sum and average of ``base_z``; NaN until the window holds ``cumulative_window`` values."""
    if cumulative_window < 1:
        raise ValueError("cumulative_window must be >= 1")
    total = base_z.astype(float).rolling(window=cumulative_window, min_periods=cumulative_window).sum()
    return pd.DataFrame({"cumulative_stretch": total, "average_stretch": total / cumulative_window})


def add_cumulative_stretch_features(df: pd.DataFrame, config: CumulativeStretchConfig | None = None) -> pd.DataFrame:
    """Return a copy of ``df`` with ``cumulative_stretch_base_z``, ``cumulative_stretch`` and ``average_stretch``.

    Required columns: ``timestamp_utc``, ``open``, ``close``.
    """
    config = config or CumulativeStretchConfig()
    out = prepare_ohlcv(df, ["open", "close"])
    # Calculate the base Stretch on the price columns only, so that Stretch
    # columns already present in ``df`` (e.g. with a 20-bar window) are kept.
    base = add_stretch_features(out[[TIMESTAMP_COLUMN, "open", "close"]], config.stretch)
    out["cumulative_stretch_base_z"] = base["stretch_z_adjusted"].to_numpy()
    accumulation = rolling_accumulation(out["cumulative_stretch_base_z"], config.cumulative_window)
    out["cumulative_stretch"] = accumulation["cumulative_stretch"]
    out["average_stretch"] = accumulation["average_stretch"]
    return out
