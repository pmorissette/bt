import pandas as pd
import pytest

import bt
from bt import algos


@pytest.mark.parametrize("target", [-0.1, {"c1": 0.1, "c2": -0.1}])
def test_TargetVol_rejects_negative_applicable_target_without_mutating_weights(target):
    dates = pd.date_range("2025-01-01", periods=5)
    data = pd.DataFrame(
        {"c1": [100.0, 102.0, 99.0, 103.0, 100.0],
         "c2": [100.0, 101.0, 98.0, 104.0, 102.0]}, index=dates
    )
    strategy = bt.Strategy("s")
    strategy.setup(data)
    strategy.update(dates[-1])
    weights = {"c1": 0.5, "c2": 0.5}
    strategy.temp["weights"] = weights.copy()

    with pytest.raises(ValueError, match="negative target volatility"):
        algos.TargetVol(target)(strategy)
    assert strategy.temp["weights"] == weights
