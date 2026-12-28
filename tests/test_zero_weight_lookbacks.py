import numpy as np
import pandas as pd
import pytest

import bt


def test_zero_weight_lookback_does_not_propagate_missing_return():
    dates = pd.date_range("2025-01-06", periods=3)
    prices = pd.DataFrame({"asset": [100.0, np.nan, 110.0]}, index=dates)
    strategy = bt.Strategy("example")
    strategy.setup(prices)
    strategy.update(dates[-1])
    strategy.temp["selected"] = ["asset"]
    lookbacks = [pd.DateOffset(days=1), pd.DateOffset(days=2)]

    weighted = bt.algos.StatMultiPeriodReturn(lookbacks, weights=[0, 1])
    assert weighted(strategy)
    assert strategy.temp["stat"]["asset"] == pytest.approx(0.10)

    both = bt.algos.StatMultiPeriodReturn(lookbacks, weights=[1, 1])
    assert both(strategy)
    assert pd.isna(strategy.temp["stat"]["asset"])
