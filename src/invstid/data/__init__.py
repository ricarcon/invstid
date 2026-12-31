"""Data plumbing: provider interface, candle building, bar validation and aggregation.

>>> import pandas as pd
>>> from invstid.data import SyntheticBarProvider, aggregate_bars, normalize_bars
>>> bars = SyntheticBarProvider(120, seed=3).to_frame()
>>> clean = normalize_bars(bars, bar_seconds=300)
>>> ten_minute = aggregate_bars(clean, 600)
>>> int(ten_minute["bar_count"].max())
2

INVSTID ships no broker or vendor clients and no market data. Implement
:class:`BarProvider` to connect your own source.
"""

from invstid.data.bars import BarValidationError, aggregate_bars, normalize_bars, price_on_grid, validate_bars
from invstid.data.candles import CandleBuilder, build_candles, floor_to_grid
from invstid.data.providers import Bar, BarProvider, CSVBarProvider, FrameBarProvider, SyntheticBarProvider

__all__ = [
    "Bar",
    "BarProvider",
    "BarValidationError",
    "CSVBarProvider",
    "CandleBuilder",
    "FrameBarProvider",
    "SyntheticBarProvider",
    "aggregate_bars",
    "build_candles",
    "floor_to_grid",
    "normalize_bars",
    "price_on_grid",
    "validate_bars",
]
