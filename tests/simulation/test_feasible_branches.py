"""Feasible outcomes preserve entry-before-stop and uncertain target timing."""

import pandas as pd
import pytest

from invstid.simulation.chronology import resolve_bar_exit
from invstid.simulation.spec import AmbiguityPolicy, Direction, ExecutionPolicy, ExitPricePolicy, FillResult, FillType


@pytest.mark.parametrize("sign", [1, -1])
def test_entry_target_only_lower_continues_upper_exits(sign):
    time = pd.Timestamp("2024-01-01T00:00Z")
    bar = dict(timestamp_utc=time, open=108.0, high=116.0, low=105.0, close=106.0)
    if sign < 0:
        bar.update(open=210 - bar["open"], high=210 - bar["low"], low=210 - bar["high"], close=210 - bar["close"])
    direction = Direction.LONG if sign > 0 else Direction.SHORT
    entry = 105.0
    stop = 100.0 if sign > 0 else 110.0
    target = 115.0 if sign > 0 else 95.0
    fill = FillResult(True, time, entry, FillType.INTRABAR_LIMIT)
    for branch in (AmbiguityPolicy.FEASIBLE_LOWER, AmbiguityPolicy.FEASIBLE_UPPER):
        policy = ExecutionPolicy.ohlc_evidence(
            gap_exit_price=ExitPricePolicy.THRESHOLD, ambiguity=branch, allow_close_proof=True
        )
        decision = resolve_bar_exit(bar, fill, stop, target, direction, policy, lambda s, t: None)
        if branch == AmbiguityPolicy.FEASIBLE_LOWER:
            assert decision is None
        else:
            assert decision.reason == "TP" and decision.ambiguous and decision.assumed
