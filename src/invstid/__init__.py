"""INVSTID: an open-source toolkit for quantitative market research.

It provides seven market-state indicators, a seeded synthetic OHLCV
generator, a reference-data parity comparator, plotting helpers, an
event-driven simulation engine (:mod:`invstid.simulation`), statistics for
dependent, time-ordered data (:mod:`invstid.stats`) and k-nearest-neighbour
state-space analysis (:mod:`invstid.statespace`).

>>> import invstid
>>> bars = invstid.generate_ohlcv(1_000, seed=7)
>>> frame = invstid.add_indicators(bars)
>>> "stretch_z_adjusted" in frame.columns
True
"""

from invstid.indicators import (
    ESZS,
    INDICATORS,
    CrowdingConfig,
    CumulativeStretchConfig,
    Displacement,
    DisplacementConfig,
    DisplacementValue,
    EnergyConfig,
    ESZSConfig,
    StretchConfig,
    VectorConfig,
    add_crowding_features,
    add_cumulative_stretch_features,
    add_displacement_features,
    add_energy_features,
    add_eszs_features,
    add_indicators,
    add_stretch_features,
    add_vector_features,
)
from invstid.parity import ParityResult, compare_to_reference, load_reference_csv
from invstid.sessions import CME_EQUITY_FUTURES, US_EQUITY_RTH, Session
from invstid.synthetic import SyntheticMarket, generate_ohlcv

__version__ = "0.4.0"

__all__ = [
    "CME_EQUITY_FUTURES",
    "ESZS",
    "INDICATORS",
    "US_EQUITY_RTH",
    "CrowdingConfig",
    "CumulativeStretchConfig",
    "Displacement",
    "DisplacementConfig",
    "DisplacementValue",
    "ESZSConfig",
    "EnergyConfig",
    "ParityResult",
    "Session",
    "StretchConfig",
    "SyntheticMarket",
    "VectorConfig",
    "__version__",
    "add_crowding_features",
    "add_cumulative_stretch_features",
    "add_displacement_features",
    "add_energy_features",
    "add_eszs_features",
    "add_indicators",
    "add_stretch_features",
    "add_vector_features",
    "compare_to_reference",
    "generate_ohlcv",
    "load_reference_csv",
]
