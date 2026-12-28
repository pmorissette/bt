import pickle

import numpy as np
import pandas as pd
import pytest

import bt


@pytest.mark.parametrize("legacy", [False, True])
def test_zero_weight_lookback_does_not_propagate_missing_return(legacy):
    dates = pd.date_range("2025-01-06", periods=3)
    prices = pd.DataFrame({"asset": [100.0, np.nan, 110.0]}, index=dates)
    strategy = bt.Strategy("example")
    strategy.setup(prices)
    strategy.update(dates[-1])
    strategy.temp["selected"] = ["asset"]
    lookbacks = [pd.DateOffset(days=1), pd.DateOffset(days=2)]

    weighted = bt.algos.StatMultiPeriodReturn(lookbacks, weights=[0, 1])
    if legacy:
        del weighted._underflowed_lookbacks
        weighted = pickle.loads(pickle.dumps(weighted))
    assert weighted(strategy)
    assert strategy.temp["stat"]["asset"] == pytest.approx(0.10)

    both = bt.algos.StatMultiPeriodReturn(lookbacks, weights=[1, 1])
    assert both(strategy)
    assert pd.isna(strategy.temp["stat"]["asset"])


@pytest.mark.parametrize("weight, expected", [(0.0, True), (1e-300, False)])
def test_empty_lookback_is_skipped_only_when_input_weight_is_zero(weight, expected):
    dates = pd.to_datetime(["2025-01-03", "2025-01-06"])
    strategy = bt.Strategy("example")
    strategy.setup(pd.DataFrame({"asset": [100.0, 110.0]}, index=dates))
    strategy.update(dates[-1])
    strategy.temp["selected"] = ["asset"]

    lookbacks = [pd.DateOffset(days=1), pd.DateOffset(days=3)]
    algo = bt.algos.StatMultiPeriodReturn(lookbacks, weights=[weight, 1e300], lag=pd.DateOffset(days=1))

    assert algo(strategy) is expected
    assert ("stat" in strategy.temp) is expected


def test_multi_period_return_preserves_matrix_weight_output():
    dates = pd.date_range("2025-01-06", periods=3)
    strategy = bt.Strategy("example")
    strategy.setup(pd.DataFrame({"asset": [100.0, 110.0, 121.0]}, index=dates))
    strategy.update(dates[-1])
    strategy.temp["selected"] = ["asset"]

    lookbacks = [pd.DateOffset(days=1), pd.DateOffset(days=2)]
    algo = bt.algos.StatMultiPeriodReturn(lookbacks, weights=[[1, 0], [0, 1]])

    assert algo(strategy)
    expected = pd.DataFrame([[0.05, 0.105]], index=["asset"])
    pd.testing.assert_frame_equal(strategy.temp["stat"], expected)


def test_multi_period_return_uses_updated_weights():
    dates = pd.date_range("2025-01-06", periods=3)
    strategy = bt.Strategy("example")
    strategy.setup(pd.DataFrame({"asset": [100.0, 110.0, 121.0]}, index=dates))
    strategy.update(dates[-1])
    strategy.temp["selected"] = ["asset"]

    lookbacks = [pd.DateOffset(days=1), pd.DateOffset(days=2)]
    algo = bt.algos.StatMultiPeriodReturn(lookbacks, weights=[0, 1])
    algo.weights[:] = [1, 0]

    assert algo(strategy)
    assert strategy.temp["stat"]["asset"] == pytest.approx(0.10)
