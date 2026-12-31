"""Statistics for market research on dependent, time-ordered data.

- :mod:`~invstid.stats.distribution`: quantiles (including weighted) and shape diagnostics.
- :mod:`~invstid.stats.forward`: forward returns, labels and excursions after each bar.
- :mod:`~invstid.stats.conditional`: outcomes by bucket, threshold transitions,
  excursions and episode hazards.
- :mod:`~invstid.stats.bootstrap`: iid, moving-block, circular and stationary
  bootstrap confidence intervals.
- :mod:`~invstid.stats.effect_size`: Cohen's d, Hedges' g, Cliff's delta.
- :mod:`~invstid.stats.experiment`: chronological splits and reproducibility records.
- :mod:`~invstid.stats.profiling`: a descriptive profile of one indicator.
- :mod:`~invstid.stats.plotting`: figures (needs the ``viz`` extra; import it explicitly).
"""

from invstid.stats.bootstrap import (
    BootstrapResult,
    block_length_sensitivity,
    bootstrap_ci,
    bootstrap_difference,
    bootstrap_indices,
    default_block_length,
)
from invstid.stats.conditional import conditional_outcomes, excursions, run_hazard, threshold_transitions
from invstid.stats.distribution import describe_distribution, quantiles, weighted_quantile, weighted_quantiles
from invstid.stats.effect_size import cliffs_delta, cohens_d, hedges_g, probability_of_superiority
from invstid.stats.experiment import ExperimentRecord, fingerprint, holdout_split, walk_forward_splits
from invstid.stats.forward import add_forward_outcomes, forward_columns
from invstid.stats.profiling import IndicatorProfile, profile_indicator

__all__ = [
    "BootstrapResult",
    "ExperimentRecord",
    "IndicatorProfile",
    "add_forward_outcomes",
    "block_length_sensitivity",
    "bootstrap_ci",
    "bootstrap_difference",
    "bootstrap_indices",
    "cliffs_delta",
    "cohens_d",
    "conditional_outcomes",
    "default_block_length",
    "describe_distribution",
    "excursions",
    "fingerprint",
    "forward_columns",
    "hedges_g",
    "holdout_split",
    "probability_of_superiority",
    "profile_indicator",
    "quantiles",
    "run_hazard",
    "threshold_transitions",
    "walk_forward_splits",
    "weighted_quantile",
    "weighted_quantiles",
]
