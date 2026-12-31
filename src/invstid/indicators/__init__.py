"""The seven INVSTID indicators and five supplementary indicators.

The seven core indicators are listed in :data:`INDICATORS`. ATR, SESO,
DailyZ, Session VWAP and Impulse (:data:`SUPPLEMENTARY_INDICATORS`) were added in
version 0.5; :func:`add_indicators` adds them only when they are named, so its
default output is unchanged.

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

from invstid.indicators.atr import ATR, ATRConfig, add_atr_features
from invstid.indicators.crowding import CrowdingConfig, add_crowding_features
from invstid.indicators.cumulative_stretch import CumulativeStretchConfig, add_cumulative_stretch_features
from invstid.indicators.dailyz import DailyZ, DailyZConfig, add_dailyz_features
from invstid.indicators.displacement import (
    Displacement,
    DisplacementConfig,
    DisplacementValue,
    add_displacement_features,
)
from invstid.indicators.energy import EnergyConfig, add_energy_features
from invstid.indicators.eszs import ESZS, ESZSConfig, add_eszs_features
from invstid.indicators.impulse import Impulse, ImpulseConfig, ImpulseValue, add_impulse_features
from invstid.indicators.seso import SESO, SESOConfig, add_seso_features
from invstid.indicators.stretch import StretchConfig, add_stretch_features
from invstid.indicators.vector import VectorConfig, add_vector_features
from invstid.indicators.vwap import VWAPConfig, add_vwap_features

__all__ = [
    "ATR",
    "ESZS",
    "INDICATORS",
    "SESO",
    "SUPPLEMENTARY_INDICATORS",
    "ATRConfig",
    "CrowdingConfig",
    "CumulativeStretchConfig",
    "DailyZ",
    "DailyZConfig",
    "Displacement",
    "DisplacementConfig",
    "DisplacementValue",
    "ESZSConfig",
    "EnergyConfig",
    "Impulse",
    "ImpulseConfig",
    "ImpulseValue",
    "SESOConfig",
    "StretchConfig",
    "VWAPConfig",
    "VectorConfig",
    "add_atr_features",
    "add_crowding_features",
    "add_cumulative_stretch_features",
    "add_dailyz_features",
    "add_displacement_features",
    "add_energy_features",
    "add_eszs_features",
    "add_impulse_features",
    "add_indicators",
    "add_seso_features",
    "add_stretch_features",
    "add_vector_features",
    "add_vwap_features",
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

SUPPLEMENTARY_INDICATORS: Mapping[str, Callable[..., pd.DataFrame]] = {
    "atr": add_atr_features,
    "seso": add_seso_features,
    "dailyz": add_dailyz_features,
    "vwap": add_vwap_features,
    "impulse": add_impulse_features,
}

_ALL_INDICATORS: Mapping[str, Callable[..., pd.DataFrame]] = {**INDICATORS, **SUPPLEMENTARY_INDICATORS}


def add_indicators(
    df: pd.DataFrame,
    names: Iterable[str] | None = None,
    configs: Mapping[str, Any] | None = None,
) -> pd.DataFrame:
    """Add several indicators to a copy of ``df``.

    ``names`` defaults to the seven core indicators, in the order of
    :data:`INDICATORS`; supplementary indicators are added when named.
    ``configs`` maps an indicator name to its config object.
    """
    selected = list(INDICATORS) if names is None else list(names)
    unknown = sorted(set(selected) - set(_ALL_INDICATORS))
    if unknown:
        raise ValueError(f"Unknown indicator(s) {unknown}; choose from {list(_ALL_INDICATORS)}")
    configs = dict(configs or {})
    unknown_configs = sorted(set(configs) - set(selected))
    if unknown_configs:
        raise ValueError(f"Configs given for indicators that were not selected: {unknown_configs}")

    out = df
    for name in selected:
        out = _ALL_INDICATORS[name](out, configs.get(name))
    return out if out is not df else df.copy()
