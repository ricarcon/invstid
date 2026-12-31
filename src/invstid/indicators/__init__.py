"""The seven INVSTID indicators.

Every indicator has a frozen ``*Config`` dataclass and an
``add_*_features(df, config=None)`` function that returns a copy of ``df``
with the indicator's columns added. All output columns are prefixed with the
indicator name, so several indicators can be added to the same frame.
:func:`add_indicators` applies several at once.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import Any

import pandas as pd

from invstid.indicators.crowding import CrowdingConfig, add_crowding_features
from invstid.indicators.cumulative_stretch import CumulativeStretchConfig, add_cumulative_stretch_features
from invstid.indicators.displacement import (
    Displacement,
    DisplacementConfig,
    DisplacementValue,
    add_displacement_features,
)
from invstid.indicators.energy import EnergyConfig, add_energy_features
from invstid.indicators.eszs import ESZS, ESZSConfig, add_eszs_features
from invstid.indicators.stretch import StretchConfig, add_stretch_features
from invstid.indicators.vector import VectorConfig, add_vector_features

__all__ = [
    "ESZS",
    "INDICATORS",
    "CrowdingConfig",
    "CumulativeStretchConfig",
    "Displacement",
    "DisplacementConfig",
    "DisplacementValue",
    "ESZSConfig",
    "EnergyConfig",
    "StretchConfig",
    "VectorConfig",
    "add_crowding_features",
    "add_cumulative_stretch_features",
    "add_displacement_features",
    "add_energy_features",
    "add_eszs_features",
    "add_indicators",
    "add_stretch_features",
    "add_vector_features",
]

INDICATORS: Mapping[str, Callable[..., pd.DataFrame]] = {
    "stretch": add_stretch_features,
    "cumulative_stretch": add_cumulative_stretch_features,
    "eszs": add_eszs_features,
    "vector": add_vector_features,
    "energy": add_energy_features,
    "crowding": add_crowding_features,
    "displacement": add_displacement_features,
}


def add_indicators(
    df: pd.DataFrame,
    names: Iterable[str] | None = None,
    configs: Mapping[str, Any] | None = None,
) -> pd.DataFrame:
    """Add several indicators to a copy of ``df``.

    ``names`` defaults to all seven, in the order of :data:`INDICATORS`.
    ``configs`` maps an indicator name to its config object.
    """
    selected = list(INDICATORS) if names is None else list(names)
    unknown = sorted(set(selected) - set(INDICATORS))
    if unknown:
        raise ValueError(f"Unknown indicator(s) {unknown}; choose from {list(INDICATORS)}")
    configs = dict(configs or {})
    unknown_configs = sorted(set(configs) - set(selected))
    if unknown_configs:
        raise ValueError(f"Configs given for indicators that were not selected: {unknown_configs}")

    out = df
    for name in selected:
        out = INDICATORS[name](out, configs.get(name))
    return out if out is not df else df.copy()
