"""Price and indicator panels with matplotlib (install the ``viz`` extra).

:func:`plot_indicators` draws price on top and one panel per indicator,
with the indicator's reference levels as dashed lines. Bars are plotted by
position, so overnight and weekend closures do not leave gaps.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from invstid.indicators import INDICATORS, add_indicators

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

__all__ = ["PANELS", "PanelSpec", "plot_indicators"]


@dataclass(frozen=True)
class PanelSpec:
    """What to draw for one indicator."""

    column: str
    label: str
    levels: tuple[float, ...] = ()
    ylim: tuple[float, float] | None = None


PANELS: dict[str, PanelSpec] = {
    "stretch": PanelSpec("stretch_z_adjusted", "Stretch (z)", (-2.0, 2.0)),
    "cumulative_stretch": PanelSpec("cumulative_stretch", "Cumulative Stretch"),
    "eszs": PanelSpec("eszs_z_adjusted", "ESZS (z)", (-2.0, 2.0)),
    "vector": PanelSpec("vector_velocity_bps", "Vector (bps/bar)", (-0.35, 0.35)),
    "energy": PanelSpec("energy_z", "Energy (z)", (-1.75, 1.75)),
    "crowding": PanelSpec("crowding_percentile", "Crowding (percentile)", (5.0, 20.0, 80.0, 95.0), (-3.0, 103.0)),
    "displacement": PanelSpec("displacement_z_signed", "Displacement (z)"),
}

_LINE = "#2B77BE"
_POS = "#1A7F5A"
_NEG = "#C0392B"
_REF = "#8A8F98"


def _require_matplotlib():
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - exercised only without the extra
        raise ImportError("plotting needs matplotlib: pip install 'invstid[viz]'") from exc
    return plt


def _draw_price(ax: Axes, frame: pd.DataFrame, candles: bool) -> None:
    x = np.arange(len(frame))
    if candles:
        up = (frame["close"] >= frame["open"]).to_numpy()
        colors = np.where(up, _POS, _NEG)
        ax.vlines(x, frame["low"], frame["high"], colors=colors, linewidth=0.6)
        bottom = np.minimum(frame["open"], frame["close"]).to_numpy()
        height = np.abs(frame["close"] - frame["open"]).to_numpy()
        ax.bar(x, np.where(height == 0, 1e-12, height), bottom=bottom, width=0.7, color=colors, linewidth=0)
    else:
        ax.plot(x, frame["close"], color=_LINE, linewidth=0.9)
    ax.set_ylabel("Price")


def _draw_panel(ax: Axes, values: pd.Series, spec: PanelSpec) -> None:
    x = np.arange(len(values))
    y = values.to_numpy(dtype=float)
    ax.plot(x, y, color=_LINE, linewidth=0.9)
    for level in spec.levels:
        ax.axhline(level, color=_REF, linewidth=0.7, linestyle="--")
    if spec.ylim is None and not spec.levels:
        ax.axhline(0.0, color=_REF, linewidth=0.6)
    if spec.ylim is not None:
        ax.set_ylim(*spec.ylim)
    ax.text(
        0.006,
        0.94,
        spec.label,
        transform=ax.transAxes,
        va="top",
        fontsize=8,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8, "pad": 1.5},
    )


def plot_indicators(
    df: pd.DataFrame,
    indicators: Sequence[str] | None = None,
    *,
    title: str | None = None,
    timezone: str = "America/New_York",
    candles: bool | None = None,
    figsize: tuple[float, float] | None = None,
) -> Figure:
    """Plot price and the selected indicators; returns the matplotlib Figure.

    ``df`` needs ``timestamp_utc`` and OHLC columns. Indicator columns that
    are missing are calculated with default parameters. ``candles``
    defaults to candlesticks for up to 400 bars and a close line beyond that.
    Time labels are shown in ``timezone``.
    """
    plt = _require_matplotlib()
    names = list(INDICATORS) if indicators is None else list(indicators)
    unknown = sorted(set(names) - set(PANELS))
    if unknown:
        raise ValueError(f"Unknown indicator(s) {unknown}; choose from {list(PANELS)}")

    frame = df
    missing = [n for n in names if PANELS[n].column not in frame.columns]
    if missing:
        frame = add_indicators(frame, missing)
    frame = frame.sort_values("timestamp_utc").reset_index(drop=True)

    candles = len(frame) <= 400 if candles is None else candles
    height_ratios = [2.0, 1.4] if len(names) == 1 else [3.0] + [1.0] * len(names)
    fig, axes = plt.subplots(
        len(names) + 1,
        1,
        sharex=True,
        figsize=figsize or (11.0, 2.2 + 1.35 * len(names)),
        gridspec_kw={"height_ratios": height_ratios, "hspace": 0.08},
    )
    axes = np.atleast_1d(axes)
    _draw_price(axes[0], frame, candles)
    for ax, name in zip(axes[1:], names, strict=True):
        _draw_panel(ax, frame[PANELS[name].column], PANELS[name])

    times = pd.to_datetime(frame["timestamp_utc"], utc=True).dt.tz_convert(timezone)
    ticks = np.linspace(0, len(frame) - 1, num=min(7, len(frame)), dtype=int)
    axes[-1].set_xticks(ticks)
    axes[-1].set_xticklabels([times.iloc[i].strftime("%d %b %H:%M") for i in ticks], fontsize=8)
    axes[-1].set_xlim(-1, len(frame))
    for ax in axes:
        ax.grid(alpha=0.25, linewidth=0.5)
        ax.tick_params(labelsize=8)
    if title:
        axes[0].set_title(title, fontsize=11, loc="left")
    fig.align_ylabels(axes)
    return fig
