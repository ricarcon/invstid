"""Abstract data-provider interface and two reference implementations.

A :class:`BarProvider` yields bars one at a time, in chronological order, as
:class:`Bar` records. Research code written against this interface can be fed
from a DataFrame, a CSV file, the synthetic generator or any source you
implement yourself, without changes.

INVSTID does not ship providers for brokers or market-data vendors. To use
one, subclass :class:`BarProvider` and implement :meth:`BarProvider.stream`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from invstid._validation import TIMESTAMP_COLUMN, prepare_ohlcv
from invstid.synthetic import SyntheticMarket, generate_ohlcv

__all__ = ["Bar", "BarProvider", "CSVBarProvider", "FrameBarProvider", "SyntheticBarProvider"]

_PRICE_COLUMNS = ("open", "high", "low", "close", "volume")


@dataclass(frozen=True)
class Bar:
    """One OHLCV bar. ``timestamp_utc`` is the bar's opening time in UTC."""

    timestamp_utc: pd.Timestamp
    open: float
    high: float
    low: float
    close: float
    volume: float

    def as_dict(self) -> dict[str, object]:
        """The bar as a dict with the package's column names."""
        return {
            TIMESTAMP_COLUMN: self.timestamp_utc,
            "open": self.open,
            "high": self.high,
            "low": self.low,
            "close": self.close,
            "volume": self.volume,
        }


class BarProvider(ABC):
    """A source of bars in chronological order."""

    @abstractmethod
    def stream(self) -> Iterator[Bar]:
        """Yield bars oldest first."""

    def to_frame(self) -> pd.DataFrame:
        """Collect the whole stream into a DataFrame with ``timestamp_utc`` and OHLCV columns."""
        rows = [bar.as_dict() for bar in self.stream()]
        frame = pd.DataFrame(rows, columns=[TIMESTAMP_COLUMN, *_PRICE_COLUMNS])
        frame[TIMESTAMP_COLUMN] = pd.to_datetime(frame[TIMESTAMP_COLUMN], utc=True)
        return frame


class FrameBarProvider(BarProvider):
    """Replay the bars of a DataFrame with ``timestamp_utc`` and OHLCV columns.

    The frame is validated and sorted as the indicator functions do; rows
    with a missing price are skipped.
    """

    def __init__(self, frame: pd.DataFrame) -> None:
        self._frame = prepare_ohlcv(frame, _PRICE_COLUMNS)

    def stream(self) -> Iterator[Bar]:
        values = self._frame[list(_PRICE_COLUMNS)].to_numpy(dtype=float)
        for ts, row in zip(self._frame[TIMESTAMP_COLUMN], values, strict=True):
            if np.isnan(row).any():
                continue
            yield Bar(ts, *(float(v) for v in row))


class CSVBarProvider(FrameBarProvider):
    """Replay bars from a CSV file with ``timestamp_utc`` and OHLCV columns."""

    def __init__(self, path: str | Path, **read_csv_kwargs: object) -> None:
        super().__init__(pd.read_csv(path, **read_csv_kwargs))


class SyntheticBarProvider(FrameBarProvider):
    """Stream bars from :func:`invstid.generate_ohlcv` (synthetic, seeded)."""

    def __init__(
        self,
        n_bars: int,
        *,
        market: SyntheticMarket | None = None,
        start: str | pd.Timestamp = "2024-01-07",
        seed: int = 0,
    ) -> None:
        super().__init__(generate_ohlcv(n_bars, market=market, start=start, seed=seed))
