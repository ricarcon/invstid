"""Behavioral contract 6: a fill and a resolved trade are materially
different states. Protects the Phase 2 discovery that "fills" and
"resolved trades" are different populations (an order can fill and never
produce a TradeRecord).
"""

from __future__ import annotations

from invstid.simulation.runner import run
from tests.simulation.helpers import (
    EMPTY_SIGNAL_DATA,
    bars,
    candidate,
    eligibility_of,
    minimal_spec,
    unresolved_tie_break,
)


def test_same_bar_collision_with_unresolved_tie_break_fills_but_does_not_resolve():
    c = candidate(detected_at="2026-01-05 10:00:00", metadata={"entry_price": 100.0})
    # stop = 110 (100 + 10), target = 95 (100 - 5): this single bar's
    # high >= 110 AND low <= 95 -- a same-bar collision
    management = bars(
        [{"timestamp_utc": "2026-01-05 10:01:00", "open": 100.0, "high": 111.0, "low": 94.0, "close": 100.0}]
    )
    spec = minimal_spec(eligibility=eligibility_of(c))

    result = run(EMPTY_SIGNAL_DATA, management, spec, unresolved_tie_break)

    assert c.event_id in result.filled_event_ids  # the order DID fill
    assert result.skipped.get(c.event_id) == "INTRABAR_UNRESOLVED"
    assert result.trades == []  # but no TradeRecord was ever emitted
