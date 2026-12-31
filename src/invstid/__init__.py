"""INVSTID: an open-source toolkit for quantitative market research.

It provides seven market-state indicators and five supplementary ones, a
seeded synthetic OHLCV generator, a reference-data parity comparator,
plotting helpers, an event-driven simulation engine
(:mod:`invstid.simulation`), statistics for dependent, time-ordered data
(:mod:`invstid.stats`), k-nearest-neighbour state-space analysis
(:mod:`invstid.statespace`), leg-sequence analysis (:mod:`invstid.legs`),
cross-sectional terrain and heatmap models (:mod:`invstid.terrain`), data
tooling (:mod:`invstid.data`) and parameter search (:mod:`invstid.optimize`).

>>> import invstid
>>> bars = invstid.generate_ohlcv(1_000, seed=7)
>>> frame = invstid.add_indicators(bars)
>>> "stretch_z_adjusted" in frame.columns
True
"""

from invstid.indicators import (
    ATR,
    ESZS,
    INDICATORS,
    SESO,
    SUPPLEMENTARY_INDICATORS,
    ATRConfig,
    CrowdingConfig,
    CumulativeStretchConfig,
    DailyZ,
    DailyZConfig,
    Displacement,
    DisplacementConfig,
    DisplacementValue,
    EnergyConfig,
    ESZSConfig,
    Impulse,
    ImpulseConfig,
    SESOConfig,
    StretchConfig,
    VectorConfig,
    VWAPConfig,
    add_atr_features,
    add_crowding_features,
    add_cumulative_stretch_features,
    add_dailyz_features,
    add_displacement_features,
    add_energy_features,
    add_eszs_features,
    add_impulse_features,
    add_indicators,
    add_seso_features,
    add_stretch_features,
    add_vector_features,
    add_vwap_features,
)
from invstid.parity import ParityResult, compare_to_reference, load_reference_csv
from invstid.sessions import CME_EQUITY_FUTURES, US_EQUITY_RTH, Session
from invstid.synthetic import SyntheticMarket, generate_ohlcv

__version__ = "1.0.0"

__all__ = [
    "ATR",
    "CME_EQUITY_FUTURES",
    "ESZS",
    "INDICATORS",
    "SESO",
    "SUPPLEMENTARY_INDICATORS",
    "US_EQUITY_RTH",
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
    "ParityResult",
    "SESOConfig",
    "Session",
    "StretchConfig",
    "SyntheticMarket",
    "VWAPConfig",
    "VectorConfig",
    "__version__",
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
    "compare_to_reference",
    "generate_ohlcv",
    "load_reference_csv",
]
