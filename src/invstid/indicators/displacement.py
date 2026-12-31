"""Displacement: the size of the current directional price run, relative to recent runs.

A run is a sequence of closes moving in one direction. It starts at the
close where the direction last changed, so each reading describes the move
under way rather than a fixed look-back window::

    if close_t > close_{t-1}: direction is up;   a down run that breaks starts a new run at close_t
    if close_t < close_{t-1}: direction is down; an up run that breaks starts a new run at close_t
    if close_t == close_{t-1}: direction is flat and a new run starts at close_t

    displacement_t = close_t - run_start                (points, signed by direction)
    z_t            = (|displacement_t| - mean_W) / std_W  [W = window = 200 bars]
    z_signed_t     = +z_t for up runs, -z_t for down runs, 0 when flat

``mean_W`` and ``std_W`` are the mean and population standard deviation of
the absolute displacement over the last ``window`` bars, including the
current one (a zero is recorded on the first bar). The z-score is undefined
until two values exist and is 0 when the window is flat.

On the bar that starts a new run the displacement is zero, so the z-score is
small and carries the new run's sign.

:class:`Displacement` is a streaming implementation; call
:meth:`Displacement.update` once per bar in order. :func:`add_displacement_features`
applies it to a DataFrame.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import sqrt

import numpy as np
import pandas as pd

from invstid._validation import prepare_ohlcv

__all__ = ["Displacement", "DisplacementConfig", "DisplacementValue", "add_displacement_features"]


@dataclass(frozen=True)
class DisplacementConfig:
    """Parameters for :class:`Displacement` and :func:`add_displacement_features`."""

    window: int = 200

    def __post_init__(self) -> None:
        if self.window < 1:
            raise ValueError("window must be >= 1")


@dataclass(frozen=True)
class DisplacementValue:
    """Output of one :meth:`Displacement.update` call."""

    displacement: float
    z_abs: float | None
    z_signed: float | None
    direction: int


class Displacement:
    """Streaming Displacement. One instance per instrument and timeframe."""

    def __init__(self, config: DisplacementConfig | None = None) -> None:
        self.config = config or DisplacementConfig()
        self.reset()

    def reset(self) -> None:
        """Clear all state."""
        self.prev: float | None = None
        self.direction: int = 0
        self.start_price: float | None = None
        self.displacement: float = 0.0
        self._hist_abs: deque[float] = deque(maxlen=self.config.window)
        self._n = 0
        self._sum = 0.0
        self._sumsq = 0.0

    def _push_abs(self, value: float) -> None:
        if len(self._hist_abs) == self._hist_abs.maxlen:
            old = self._hist_abs[0]
            self._n -= 1
            self._sum -= old
            self._sumsq -= old * old
        self._hist_abs.append(value)
        self._n += 1
        self._sum += value
        self._sumsq += value * value

    def update(self, close: float) -> DisplacementValue:
        """Consume one close and return the current displacement and z-scores."""
        c = float(close)
        if np.isnan(c):
            raise ValueError("close must not be NaN")

        if self.prev is None:
            self.prev = c
            self.start_price = c
            self.direction = 0
            self.displacement = 0.0
            self._push_abs(0.0)
            return DisplacementValue(0.0, None, None, 0)

        if c > self.prev:
            if self.direction >= 0:
                self.direction = +1
                if self.start_price is None:
                    self.start_price = c
            else:
                self.direction = +1
                self.start_price = c
        elif c < self.prev:
            if self.direction <= 0:
                self.direction = -1
                if self.start_price is None:
                    self.start_price = c
            else:
                self.direction = -1
                self.start_price = c
        else:
            self.direction = 0
            self.start_price = c

        self.displacement = 0.0 if self.start_price is None else (c - self.start_price)
        if (self.direction < 0 and self.displacement > 0) or (self.direction > 0 and self.displacement < 0):
            self.displacement = 0.0
            self.start_price = c

        self.prev = c
        abs_disp = abs(self.displacement)
        self._push_abs(abs_disp)

        z_abs: float | None = None
        z_signed: float | None = None
        if self._n >= 2:
            mu = self._sum / self._n
            var = max(self._sumsq / self._n - mu * mu, 0.0)
            std = sqrt(var)
            z_abs = (abs_disp - mu) / std if std > 0 else 0.0
            z_signed = z_abs if self.direction > 0 else (-z_abs if self.direction < 0 else 0.0)

        return DisplacementValue(self.displacement, z_abs, z_signed, self.direction)


def add_displacement_features(df: pd.DataFrame, config: DisplacementConfig | None = None) -> pd.DataFrame:
    """Return a copy of ``df`` with the Displacement columns added.

    Columns: ``displacement``, ``displacement_z``, ``displacement_z_signed``, ``displacement_direction``.

    Required columns: ``timestamp_utc``, ``close``. A bar with a missing close
    is skipped (its outputs are NaN) and does not update the indicator state.
    """
    out = prepare_ohlcv(df, ["close"])
    indicator = Displacement(config)
    n = len(out)
    disp = np.full(n, np.nan)
    z_abs = np.full(n, np.nan)
    z_signed = np.full(n, np.nan)
    direction = np.full(n, np.nan)
    for i, close in enumerate(out["close"].to_numpy()):
        if np.isnan(close):
            continue
        value = indicator.update(float(close))
        disp[i] = value.displacement
        direction[i] = value.direction
        if value.z_abs is not None:
            z_abs[i] = value.z_abs
            z_signed[i] = value.z_signed
    out["displacement"] = disp
    out["displacement_z"] = z_abs
    out["displacement_z_signed"] = z_signed
    out["displacement_direction"] = direction
    return out
