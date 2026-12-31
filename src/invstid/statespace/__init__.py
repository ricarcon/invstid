"""K-nearest-neighbour state-space analysis.

Find the historical market states most similar to a given one and summarize
what followed them.

>>> import invstid
>>> from invstid import stats
>>> from invstid.statespace import StateSpace, StateSpaceConfig
>>> bars = invstid.add_indicators(invstid.generate_ohlcv(3_000, seed=1), ["stretch", "eszs"])
>>> bars = stats.add_forward_outcomes(bars, 5)
>>> space = StateSpace.fit(
...     bars, ["stretch_z_adjusted", "eszs_z_adjusted"], label="forward_label_5",
...     outcomes=["forward_return_5"], config=StateSpaceConfig(k=50))
>>> hood = space.query({"stretch_z_adjusted": 1.5, "eszs_z_adjusted": 0.8})
>>> len(hood)
50

The package has no dependency beyond NumPy and pandas. The optional
``sklearn`` backend (``pip install 'invstid[ml]'``) speeds up large spaces.
"""

from invstid.statespace.evaluation import calibration_table, evaluate_out_of_sample, probability_scores
from invstid.statespace.space import FeatureScale, NoEligibleNeighborsError, StateSpace, StateSpaceConfig
from invstid.statespace.summary import LABELS, Neighborhood, entropy_confidence, predicted_label

__all__ = [
    "LABELS",
    "FeatureScale",
    "Neighborhood",
    "NoEligibleNeighborsError",
    "StateSpace",
    "StateSpaceConfig",
    "calibration_table",
    "entropy_confidence",
    "evaluate_out_of_sample",
    "predicted_label",
    "probability_scores",
]
