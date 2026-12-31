"""PENDING-order expiration policies.

Distinct from horizon.py (see that module's docstring). `NeverExpires`
(the default for a fill model that never rests) lives in spec.py
alongside the ExpirationPolicy protocol it trivially satisfies.
`DurationExpiration` is a fixed wall-clock duration anchored to the
detection time (t0); the clock does not restart after pre-entry
validation windows. `ReferenceExpiration` reads an explicit timestamp
from the reference frame.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from invstid.simulation.spec import ReferenceFrame


@dataclass(frozen=True)
class DurationExpiration:
    """deadline = reference_frame.t0_time + `hours` hours.

    Anchored to t0 unconditionally.
    """

    hours: float

    def deadline(self, reference_frame: ReferenceFrame) -> pd.Timestamp | None:
        return reference_frame.t0_time + pd.Timedelta(hours=self.hours)


@dataclass(frozen=True)
class ReferenceExpiration:
    """Pending boundary from frozen references; fill model selects inclusion."""

    reference_key: str

    def deadline(self, reference_frame: ReferenceFrame) -> pd.Timestamp:
        value = pd.Timestamp(reference_frame.values[self.reference_key])
        if pd.isna(value):
            raise ValueError("Expiration boundary must be a valid timestamp")
        return value
