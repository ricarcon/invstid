"""Behavioral contract 7: a classification/strength label is carried
through the lifecycle without ever producing a second trade for the same
candidate. Protects the generic mechanism the S1/S2 subset-label
invariant is built on -- "S2" itself is not referenced anywhere here.
"""

from __future__ import annotations

from invstid.simulation.accounting import trades_to_dataframe
from invstid.simulation.runner import run
from tests.simulation.helpers import (
    EMPTY_SIGNAL_DATA,
    bars,
    candidate,
    eligibility_of,
    favor_stop_tie_break,
    minimal_spec,
)


def test_classification_label_carried_through_exactly_one_trade():
    c = candidate(detected_at="2026-01-05 10:00:00", classification="STRONG_SUBSET", metadata={"entry_price": 100.0})
    # hits target (95) only -- clean single-bar resolution
    management = bars(
        [{"timestamp_utc": "2026-01-05 10:01:00", "open": 100.0, "high": 101.0, "low": 94.0, "close": 96.0}]
    )
    spec = minimal_spec(eligibility=eligibility_of(c))

    result = run(EMPTY_SIGNAL_DATA, management, spec, favor_stop_tie_break)

    assert len(result.trades) == 1
    trade = result.trades[0]
    assert trade.classification == "STRONG_SUBSET"
    assert trade.candidate_id == c.event_id

    df = trades_to_dataframe(result.trades)
    assert len(df) == 1  # one CandidateEvent -> at most one trade row, never two
    filtered = df[df["classification"] == "STRONG_SUBSET"]
    assert len(filtered) == 1  # downstream filtering by label works
    assert (df["candidate_id"] == c.event_id).sum() == 1  # no duplication for this candidate
