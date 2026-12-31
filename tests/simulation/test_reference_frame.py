"""Behavioral contract 3: reference-frame values are frozen at DETECTED.

Protects frozen reference values (for example an ATR captured at t0)
generically.
"""

from __future__ import annotations

from invstid.simulation.reference import build_reference_frame
from invstid.simulation.stops_targets import atr_multiple_above, atr_multiple_below
from tests.simulation.helpers import candidate, minimal_spec


def test_reference_value_frozen_survives_later_mutation_of_its_source():
    mutable_source = {"atr": 10.0}

    def reference_values(cand, signal_data):
        # reads the *current* value of a mutable external quantity --
        # simulates an indicator whose underlying series keeps evolving
        # after t0
        return {"atr": mutable_source["atr"]}

    spec = minimal_spec(reference_values=reference_values)
    c = candidate()

    reference_frame = build_reference_frame(c, spec, signal_data=None)
    assert reference_frame.values["atr"] == 10.0

    stop_rule = atr_multiple_above(1.0, atr_key="atr")
    target_rule = atr_multiple_below(0.5, atr_key="atr")

    stop_before = stop_rule(100.0, reference_frame)
    target_before = target_rule(100.0, reference_frame)

    mutable_source["atr"] = 999.0  # the underlying quantity changes after detection

    stop_after = stop_rule(100.0, reference_frame)
    target_after = target_rule(100.0, reference_frame)

    assert stop_before == stop_after == 110.0
    assert target_before == target_after == 95.0
