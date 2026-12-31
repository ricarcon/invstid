"""In-trade (post-fill) invalidation.

Modeled as a precomputed ScheduledInvalidation rather than a per-bar
predicate: at fill time a strategy can already know (from closed
signal-timeframe data) whether an invalidation condition holds, and if so
exactly which management-timeframe bar boundary triggers the exit. The
engine only checks "does the current bar's time match the precomputed
trigger"; it has no built-in knowledge of what made that trigger fire.
"""

from __future__ import annotations

from invstid.simulation.spec import NO_INVALIDATION, ScheduledInvalidation

__all__ = ["NO_INVALIDATION", "ScheduledInvalidation"]
