"""Out-of-sample evaluation of state-space estimates.

A nearest-neighbour summary is only useful if it does better than knowing
nothing about the current state. :func:`evaluate_out_of_sample` fits a
:class:`~invstid.statespace.StateSpace` on training rows, queries every test
row, and compares the estimates with what happened and with an
**unconditional baseline**: the training label frequencies and mean
outcome, applied to every test row.

Metrics
-------
For labels (with ``p`` the estimated probabilities and ``o`` the one-hot
observed label):

- ``brier``: mean of ``sum_j (p_j - o_j)^2``; lower is better.
- ``brier_skill``: ``1 - brier / brier_baseline``; positive means better
  than the baseline.
- ``log_loss``: mean of ``-ln p_observed`` (probabilities clipped at 1e-12).
- ``accuracy``: share of rows whose ``predicted_label`` matches; compare
  with ``baseline_accuracy`` (always predicting the most frequent training label).

For an outcome column:

- ``rank_correlation``: Spearman correlation between the neighbour mean
  outcome and the realized outcome.
- ``mean_outcome_by_predicted_label``: realized mean outcome grouped by
  predicted label.

On synthetic random-walk data every skill metric should be close to zero.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from invstid.statespace.space import StateSpace, StateSpaceConfig
from invstid.statespace.summary import LABELS

__all__ = ["calibration_table", "evaluate_out_of_sample", "probability_scores"]


def probability_scores(probs: pd.DataFrame, observed) -> dict[str, float]:
    """Brier score and log loss of three-way probabilities.

    ``probs`` has columns ``prob_down``, ``prob_flat``, ``prob_up``;
    ``observed`` holds labels -1, 0, 1. Rows with any missing value are skipped.
    """
    p = probs[["prob_down", "prob_flat", "prob_up"]].to_numpy(dtype=float)
    y = pd.to_numeric(pd.Series(observed), errors="coerce").astype("float64").to_numpy(dtype=float, na_value=np.nan)
    ok = np.isfinite(p).all(axis=1) & np.isfinite(y)
    p, y = p[ok], y[ok].astype(int)
    if len(y) == 0:
        return {"n": 0, "brier": np.nan, "log_loss": np.nan}
    onehot = np.stack([(y == lab).astype(float) for lab in LABELS], axis=1)
    brier = float(np.mean(np.sum((p - onehot) ** 2, axis=1)))
    p_obs = np.clip(np.sum(p * onehot, axis=1), 1e-12, 1.0)
    return {"n": len(y), "brier": brier, "log_loss": float(np.mean(-np.log(p_obs)))}


def calibration_table(probability, occurred, bins: int | Sequence[float] = 10) -> pd.DataFrame:
    """Mean predicted probability versus observed frequency, by probability bin.

    ``probability`` is the estimated probability of an event (for example
    ``prob_up``) and ``occurred`` whether it happened (boolean or 0/1). A
    calibrated estimate has ``observed`` close to ``predicted`` in every bin.
    """
    p = pd.to_numeric(pd.Series(probability), errors="coerce").reset_index(drop=True)
    o = pd.Series(occurred).astype(float).reset_index(drop=True)
    ok = p.notna() & o.notna()
    edges = np.linspace(0, 1, bins + 1) if isinstance(bins, int) else np.asarray(bins, dtype=float)
    key = pd.cut(p[ok], edges, include_lowest=True)
    grouped = pd.DataFrame({"p": p[ok], "o": o[ok], "bin": key}).groupby("bin", observed=False)
    return pd.DataFrame(
        {"count": grouped.size(), "predicted": grouped["p"].mean(), "observed": grouped["o"].mean()}
    ).rename_axis("bin")


def evaluate_out_of_sample(
    frame: pd.DataFrame,
    features: Sequence[str],
    train_index,
    test_index,
    *,
    label: str | None = None,
    outcome: str | None = None,
    config: StateSpaceConfig | None = None,
    margin_cutoff: float = 0.0,
) -> tuple[pd.DataFrame, dict]:
    """Fit on ``train_index`` rows, estimate every ``test_index`` row, and score.

    ``train_index`` and ``test_index`` are positions in ``frame`` (for
    example from :func:`invstid.stats.holdout_split` or
    :func:`invstid.stats.walk_forward_splits`, which leave a gap between
    them). Returns the per-row estimates joined with the realized label and
    outcome, and a dictionary of metrics.
    """
    if label is None and outcome is None:
        raise ValueError("give a label, an outcome, or both")
    train = frame.iloc[np.asarray(train_index)]
    test = frame.iloc[np.asarray(test_index)]
    outcomes = (outcome,) if outcome else ()
    space = StateSpace.fit(train, features, label=label, outcomes=outcomes, config=config)
    estimates = space.query_frame(test, margin_cutoff=margin_cutoff)
    if label:
        estimates["observed_label"] = pd.to_numeric(test[label], errors="coerce")
    if outcome:
        estimates["observed_outcome"] = pd.to_numeric(test[outcome], errors="coerce")

    metrics: dict = {"train_states": len(space), "test_rows": len(test)}
    if label:
        scored = estimates.dropna(subset=["prob_up", "observed_label"])
        train_labels = pd.to_numeric(train[label], errors="coerce").dropna().astype(int)
        base = {lab: float((train_labels == lab).mean()) for lab in LABELS}
        baseline = pd.DataFrame({"prob_down": base[-1], "prob_flat": base[0], "prob_up": base[1]}, index=scored.index)
        model = probability_scores(scored, scored["observed_label"])
        reference = probability_scores(baseline, scored["observed_label"])
        majority = max(base, key=base.get)
        metrics.update(
            scored_rows=model["n"],
            brier=model["brier"],
            brier_baseline=reference["brier"],
            brier_skill=1.0 - model["brier"] / reference["brier"] if reference["brier"] else np.nan,
            log_loss=model["log_loss"],
            log_loss_baseline=reference["log_loss"],
            accuracy=float((scored["predicted_label"] == scored["observed_label"]).mean()),
            baseline_accuracy=float((scored["observed_label"] == majority).mean()),
            baseline_probabilities=base,
        )
    if outcome:
        col = f"{outcome}_mean"
        scored = estimates.dropna(subset=[col, "observed_outcome"])
        metrics["rank_correlation"] = (
            float(scored[col].rank().corr(scored["observed_outcome"].rank())) if len(scored) > 2 else np.nan
        )
        metrics["baseline_mean_outcome"] = float(pd.to_numeric(train[outcome], errors="coerce").mean())
        if label:
            metrics["mean_outcome_by_predicted_label"] = (
                scored.groupby("predicted_label")["observed_outcome"].mean().to_dict()
            )
    return estimates, metrics
