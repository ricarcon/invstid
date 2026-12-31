"""Build the frozen ReferenceFrame for a candidate at DETECTED."""

from __future__ import annotations

import pandas as pd

from invstid.simulation.spec import CandidateEvent, ExecutionSpec, ReferenceFrame


def build_reference_frame(candidate: CandidateEvent, spec: ExecutionSpec, signal_data: pd.DataFrame) -> ReferenceFrame:
    values = spec.reference_values(candidate, signal_data)
    return ReferenceFrame(t0_time=candidate.detected_at, values=values)
