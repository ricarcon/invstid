"""K-nearest-neighbour search over a standardized state space.

A *state* is a vector of feature values for one bar (for example a set of
INVSTID indicators). A :class:`StateSpace` stores the historical states
together with what happened after them (labels and outcome columns, such as
those from :func:`invstid.stats.add_forward_outcomes`). A query finds the
``k`` most similar historical states and returns them as a
:class:`~invstid.statespace.summary.Neighborhood`.

Two missing-value modes
-----------------------
``missing="complete"`` (default)
    Only historical rows with every feature present are stored, and the
    query must be complete. Features are standardized with the reference
    mean and population standard deviation (ddof = 0); a feature with zero
    variance is centred but not scaled. Distance is Euclidean in the
    standardized space.
``missing="pairwise"``
    Rows may have missing features. Each pair (query, reference) is compared
    on the features present in both; a reference is eligible only if at
    least ``ceil(min_overlap_fraction * n_features)`` (and at least one) of
    them overlap. Scales are fitted on each feature's finite values; a
    zero-variance feature standardizes to 0. Distance is the root mean
    square of the standardized differences over the overlapping features,
    so distances based on different numbers of features stay comparable.

Infinite values are rejected in both modes.

Neighbour order is ascending distance, with ties broken by the reference's
position in the fitted frame, so results never depend on hash or sort
instability.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from invstid.statespace.summary import LABELS, Neighborhood, summarize

__all__ = ["FeatureScale", "NoEligibleNeighborsError", "StateSpace", "StateSpaceConfig"]


class NoEligibleNeighborsError(LookupError):
    """No reference state shares enough features with the query (pairwise mode)."""


@dataclass(frozen=True)
class FeatureScale:
    """Standardization parameters of one feature: mean and population std (ddof = 0)."""

    mean: float
    std: float


@dataclass(frozen=True)
class StateSpaceConfig:
    """How a :class:`StateSpace` searches and weights neighbours.

    Parameters
    ----------
    k:
        Number of neighbours (fewer if fewer references are eligible).
    missing:
        ``"complete"`` or ``"pairwise"`` (see the module documentation).
    min_overlap_fraction:
        Pairwise mode: share of features that must be present on both sides.
    weighting:
        ``"inverse_distance"``: ``w_i ∝ 1 / (d_i + epsilon)``, normalized to
        sum to one, so closer states count more. ``"uniform"``: equal weights.
    epsilon:
        Stabilizer for inverse-distance weights.
    exact_matches:
        ``"include"``: zero-distance neighbours are weighted like any other
        (``1 / epsilon``). ``"dominate"``: if any neighbour is at distance
        zero, only those neighbours count, with equal weights, so the
        arbitrary size of ``epsilon`` cannot decide how much an exact match
        outweighs a near one.
    backend:
        ``"numpy"`` (exact brute force, no extra dependency) or ``"sklearn"``
        (tree search from scikit-learn, for large complete-mode spaces; install
        the ``ml`` extra). Both return the same neighbours apart from ties at
        the ``k``-th distance.
    """

    k: int = 100
    missing: str = "complete"
    min_overlap_fraction: float = 0.5
    weighting: str = "inverse_distance"
    epsilon: float = 1e-12
    exact_matches: str = "include"
    backend: str = "numpy"

    def __post_init__(self) -> None:
        if isinstance(self.k, bool) or not isinstance(self.k, (int, np.integer)) or self.k < 1:
            raise ValueError("k must be a positive integer")
        if self.missing not in ("complete", "pairwise"):
            raise ValueError("missing must be 'complete' or 'pairwise'")
        if not 0.0 < self.min_overlap_fraction <= 1.0:
            raise ValueError("min_overlap_fraction must be in (0, 1]")
        if self.weighting not in ("inverse_distance", "uniform"):
            raise ValueError("weighting must be 'inverse_distance' or 'uniform'")
        if not math.isfinite(self.epsilon) or self.epsilon <= 0:
            raise ValueError("epsilon must be finite and positive")
        if self.exact_matches not in ("include", "dominate"):
            raise ValueError("exact_matches must be 'include' or 'dominate'")
        if self.backend not in ("numpy", "sklearn"):
            raise ValueError("backend must be 'numpy' or 'sklearn'")
        if self.backend == "sklearn" and self.missing != "complete":
            raise ValueError("the sklearn backend supports missing='complete' only")


def _numeric(frame: pd.DataFrame, columns: Sequence[str]) -> np.ndarray:
    values = frame.loc[:, list(columns)].apply(pd.to_numeric, errors="coerce")
    return values.astype("float64").to_numpy(dtype=float, na_value=np.nan)


class StateSpace:
    """A fitted reference set of historical states and their outcomes.

    Create one with :meth:`fit`. A fitted space is read-only.
    """

    def __init__(self) -> None:  # use StateSpace.fit
        self.features: tuple[str, ...] = ()
        self.config = StateSpaceConfig()
        self.label: str | None = None
        self.outcomes: tuple[str, ...] = ()
        self.scales: tuple[FeatureScale, ...] = ()
        self.min_overlap_count = 0
        self._z = np.empty((0, 0))
        self._raw = np.empty((0, 0))
        self._positions = np.empty(0, dtype=np.int64)
        self._index = pd.Index([])
        self._fit_index = pd.Index([])
        self._labels: np.ndarray | None = None
        self._outcomes = np.empty((0, 0))
        self._times: pd.Series | None = None
        self._tree = None

    # ------------------------------------------------------------------ fitting
    @classmethod
    def fit(
        cls,
        frame: pd.DataFrame,
        features: Sequence[str],
        *,
        label: str | None = None,
        outcomes: Sequence[str] = (),
        config: StateSpaceConfig | None = None,
    ) -> StateSpace:
        """Fit a state space on the rows of ``frame``.

        Parameters
        ----------
        frame:
            Historical rows in time order: the features, and optionally a
            label column (values -1, 0, 1) and outcome columns. A
            ``timestamp_utc`` column, if present, is carried into neighbour
            tables.
        features:
            Feature columns forming the state vector.
        label:
            Optional three-way outcome label (-1 down, 0 flat, +1 up), such as
            ``forward_label_h``. Enables probability estimates.
        outcomes:
            Optional numeric outcome columns to summarize over neighbours,
            such as ``forward_return_h``, ``forward_mfe_h``, ``forward_mae_h``.

        Rows whose label or outcomes are missing are not stored (they have
        no outcome to contribute). In complete mode rows with any missing
        feature are also dropped.
        """
        cfg = config or StateSpaceConfig()
        if not isinstance(frame, pd.DataFrame):
            raise TypeError("frame must be a pandas DataFrame")
        feats = tuple(features)
        if not feats:
            raise ValueError("at least one feature is required")
        if len(set(feats)) != len(feats):
            raise ValueError("features must not contain duplicates")
        outs = tuple(outcomes)
        if len({*feats, *outs, *([label] if label else [])}) != len(feats) + len(outs) + (1 if label else 0):
            raise ValueError("features, label and outcomes must be distinct columns")
        missing_cols = [c for c in (*feats, *outs, *([label] if label else [])) if c not in frame.columns]
        if missing_cols:
            raise ValueError(f"Missing columns: {missing_cols}")

        raw = _numeric(frame, feats)
        if np.isinf(raw).any():
            raise ValueError("features contain infinite values")
        keep = np.ones(len(frame), dtype=bool)
        if label:
            lab = pd.to_numeric(frame[label], errors="coerce").astype("float64").to_numpy(dtype=float, na_value=np.nan)
            keep &= ~np.isnan(lab)
            bad = set(np.unique(lab[keep])) - set(LABELS)
            if bad:
                raise ValueError(f"label values must be -1, 0 or 1; found {sorted(bad)}")
        out_values = _numeric(frame, outs) if outs else np.empty((len(frame), 0))
        if outs:
            keep &= np.isfinite(out_values).all(axis=1)
        if cfg.missing == "complete":
            keep &= np.isfinite(raw).all(axis=1)
        else:
            keep &= np.isfinite(raw).any(axis=1)
        if not keep.any():
            raise ValueError("no usable reference rows")

        self = cls()
        self.features, self.config, self.label, self.outcomes = feats, cfg, label, outs
        self._fit_index = frame.index
        self._positions = np.flatnonzero(keep)
        self._index = frame.index[keep]
        self._raw = raw[keep]
        self._outcomes = out_values[keep]
        if label:
            self._labels = lab[keep].astype(np.int8)
        if "timestamp_utc" in frame.columns:
            self._times = frame["timestamp_utc"].iloc[self._positions].reset_index(drop=True)

        scales = []
        for j, name in enumerate(feats):
            col = self._raw[:, j]
            finite = col[np.isfinite(col)]
            if finite.size == 0:
                raise ValueError(f"feature {name!r} has no finite reference values")
            scales.append(FeatureScale(mean=float(np.mean(finite)), std=float(np.std(finite, ddof=0))))
        self.scales = tuple(scales)
        self.min_overlap_count = max(1, math.ceil(cfg.min_overlap_fraction * len(feats)))
        self._z = self._standardize(self._raw)
        if cfg.backend == "sklearn":
            try:
                from sklearn.neighbors import NearestNeighbors
            except ImportError as exc:  # pragma: no cover - depends on the environment
                raise ImportError("backend='sklearn' needs scikit-learn: pip install 'invstid[ml]'") from exc
            self._tree = NearestNeighbors(metric="euclidean").fit(self._z)
        return self

    def _standardize(self, raw: np.ndarray) -> np.ndarray:
        means = np.array([s.mean for s in self.scales])
        stds = np.array([s.std for s in self.scales])
        if self.config.missing == "complete":
            return (raw - means) / np.where(stds == 0, 1.0, stds)
        z = (raw - means) / np.where(stds == 0, 1.0, stds)
        return np.where((stds == 0) & np.isfinite(raw), 0.0, z)

    # ------------------------------------------------------------------ properties
    def __len__(self) -> int:
        return len(self._positions)

    def __repr__(self) -> str:
        return (
            f"StateSpace({len(self):,} states, features={list(self.features)}, label={self.label!r}, "
            f"outcomes={list(self.outcomes)}, k={self.config.k}, missing={self.config.missing!r})"
        )

    @property
    def reference_index(self) -> pd.Index:
        """Index labels (in the fitted frame) of the stored reference states."""
        return self._index

    # ------------------------------------------------------------------ searching
    def _query_vector(self, state) -> np.ndarray:
        if isinstance(state, (Mapping, pd.Series)):
            missing = [f for f in self.features if f not in state]
            if missing:
                raise ValueError(f"query is missing features {missing}")
            vec = np.array([state[f] for f in self.features], dtype=float)
        else:
            vec = np.asarray(state, dtype=float).ravel()
            if vec.size != len(self.features):
                raise ValueError(f"query must have {len(self.features)} values")
        if np.isinf(vec).any():
            raise ValueError("query contains infinite values")
        if self.config.missing == "complete" and np.isnan(vec).any():
            raise ValueError("query has missing features; use missing='pairwise' to allow them")
        return vec

    def distances(self, state) -> np.ndarray:
        """Distance from ``state`` to every reference state (NaN = ineligible)."""
        q = self._standardize(self._query_vector(state)[None, :])[0]
        return self._distances_z(q)

    def _distances_z(self, q: np.ndarray) -> np.ndarray:
        if self.config.missing == "complete":
            acc = np.zeros(len(self._z))
            for j in range(len(self.features)):
                acc += (self._z[:, j] - q[j]) ** 2
            return np.sqrt(acc)
        diff2 = (self._z - q[None, :]) ** 2
        present = np.isfinite(diff2)
        count = present.sum(axis=1)
        total = np.zeros(len(self._z))
        for j in range(len(self.features)):
            total += np.where(present[:, j], diff2[:, j], 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            d = np.sqrt(total / count)
        d[count < self.min_overlap_count] = np.nan
        return d

    def _select(self, d: np.ndarray, k: int, excluded: np.ndarray | None) -> np.ndarray:
        eligible = np.isfinite(d)
        if excluded is not None:
            eligible &= ~excluded
        cand = np.flatnonzero(eligible)
        if cand.size == 0:
            raise NoEligibleNeighborsError("no reference state is eligible for this query")
        if cand.size > k:
            kth = np.partition(d[cand], k - 1)[k - 1]
            cand = cand[d[cand] <= kth]
        order = np.lexsort((self._positions[cand], d[cand]))
        return cand[order][:k]

    def _excluded(self, position: int | None, window: int | None) -> np.ndarray | None:
        if position is None or window is None:
            return None
        return np.abs(self._positions - position) <= window

    def query(self, state, *, k: int | None = None, exclude_position: int | None = None, exclude_window: int = 0):
        """The ``k`` nearest reference states to ``state``, summarized.

        ``state`` is a mapping or Series with the feature names, or a sequence
        of values in feature order. To query a state from the fitted frame
        itself without matching it to itself or to its overlapping
        neighbours, pass its position as ``exclude_position`` and the number
        of bars to exclude on either side as ``exclude_window`` (at least
        the outcome horizon).
        """
        k = self.config.k if k is None else k
        q = self._standardize(self._query_vector(state)[None, :])[0]
        excluded = self._excluded(exclude_position, exclude_window)
        if self._tree is not None:
            extra = 0 if excluded is None else int(excluded.sum())
            n = min(len(self), k + extra)
            dist, idx = self._tree.kneighbors(q[None, :], n_neighbors=n)
            d = np.full(len(self), np.nan)  # states the tree did not return are not candidates
            d[idx[0]] = dist[0]
        else:
            d = self._distances_z(q)
        chosen = self._select(d, k, excluded)
        return self._neighborhood(chosen, d[chosen])

    def _neighborhood(self, chosen: np.ndarray, dist: np.ndarray) -> Neighborhood:
        table = pd.DataFrame(
            {
                "rank": np.arange(len(chosen)),
                "position": self._positions[chosen],
                "index": self._index[chosen],
                "distance": dist,
            }
        )
        if self._times is not None:
            table["timestamp_utc"] = self._times.iloc[chosen].to_numpy()
        if self._labels is not None:
            table[self.label] = self._labels[chosen]
        for j, name in enumerate(self.outcomes):
            table[name] = self._outcomes[chosen, j]
        for j, name in enumerate(self.features):
            table[name] = self._raw[chosen, j]
        return summarize(table, self.config, label=self.label, outcomes=self.outcomes)

    def query_frame(
        self,
        frame: pd.DataFrame,
        *,
        k: int | None = None,
        exclude_window: int | None = None,
        margin_cutoff: float = 0.0,
    ) -> pd.DataFrame:
        """Query every row of ``frame``; one row of summary statistics per query.

        With ``exclude_window`` set, rows of ``frame`` that are also in the
        fitted frame (matched by index label) do not see reference states
        within that many positions of themselves, which prevents in-sample
        self-matches and overlapping-outcome leakage. Rows whose query is
        incomplete (complete mode) or has no eligible neighbour get missing
        values.
        """
        from invstid.statespace.summary import summary_row

        raw = _numeric(frame, self.features)
        positions = self._fit_index.get_indexer(frame.index) if exclude_window is not None else None
        rows = []
        for i in range(len(frame)):
            vec = raw[i]
            usable = np.isfinite(vec).all() if self.config.missing == "complete" else np.isfinite(vec).any()
            if not usable or np.isinf(vec).any():
                rows.append({})
                continue
            pos = None if positions is None or positions[i] < 0 else int(positions[i])
            try:
                hood = self.query(vec, k=k, exclude_position=pos, exclude_window=exclude_window or 0)
            except NoEligibleNeighborsError:
                rows.append({})
                continue
            rows.append(summary_row(hood, margin_cutoff=margin_cutoff))
        return pd.DataFrame(rows, index=frame.index)
