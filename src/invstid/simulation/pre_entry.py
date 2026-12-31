"""Generic pre-entry validation-window walker.

The engine has no built-in notion of what a window inspects or at what
resolution -- that is entirely supplied by each PreEntryWindow via its
`bars_fn`/`condition` callables. A strategy with an empty `pre_entry_windows`
list passes through immediately, unconditionally, with
activation_time equal to detection time.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from invstid.simulation.spec import (
    CandidateEvent,
    ExecutionSpec,
    PreEntryOutcome,
    ReferenceFrame,
)


def evaluate_pre_entry(
    candidate: CandidateEvent,
    reference_frame: ReferenceFrame,
    spec: ExecutionSpec,
    management_data: pd.DataFrame,
    management_ts_values: np.ndarray,
) -> tuple[str, pd.Timestamp]:
    """Returns (outcome, activation_time). outcome is
    PreEntryOutcome.PASS or .INVALIDATE. activation_time is the point at
    which a resting order may go live -- detection time if there were no
    windows, else the end of the last window's observation period."""
    activation_time = candidate.detected_at
    evidence_mode = spec.execution_policy.chronology == "ohlc_evidence"
    for window in spec.pre_entry_windows:
        bars = window.bars_fn(candidate, reference_frame, management_data, management_ts_values)
        passed_at = None
        for _, bar in bars.iterrows():
            if window.condition(bar, reference_frame):
                if evidence_mode and window.outcome_on_condition == PreEntryOutcome.PASS:
                    passed_at = bar["timestamp_utc"] + pd.Timedelta(minutes=window.bar_minutes)
                    break
                return window.outcome_on_condition, activation_time
        if passed_at is not None:
            activation_time = max(activation_time, passed_at)
            continue
        if len(bars):
            end = bars.iloc[-1]["timestamp_utc"] + pd.Timedelta(minutes=window.bar_minutes)
            activation_time = max(activation_time, end) if evidence_mode else end
    return PreEntryOutcome.PASS, activation_time
