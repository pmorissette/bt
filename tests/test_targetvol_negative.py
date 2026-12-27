import pandas as pd
import pytest

import bt
from bt import algos


@pytest.mark.parametrize("target", [-0.1, {"c1": 0.1, "c2": -0.1}])
@pytest.mark.parametrize("covar_method", ["standard", "ledoit-wolf"])
def test_TargetVol_rejects_negative_targets_before_estimating_covariance(target, covar_method):
    date = pd.Timestamp("2025-01-01")
    strategy = bt.Strategy("s")
    # A single bar cannot support covariance estimation.
    strategy.setup(pd.DataFrame({"c1": [100.0], "c2": [100.0]}, index=[date]))
    strategy.update(date)
    weights = {"c1": 0.5, "c2": 0.5}
    strategy.temp["weights"] = weights.copy()

    with pytest.raises(ValueError, match="negative target volatility"):
        algos.TargetVol(target, covar_method=covar_method)(strategy)
    assert strategy.temp["weights"] == weights
