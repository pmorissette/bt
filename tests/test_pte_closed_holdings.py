import numpy as np
import pandas as pd
import pytest

import bt


@pytest.mark.parametrize("covar_method", ["standard", "ledoit-wolf"])
@pytest.mark.parametrize("closed", [False, True], ids=["unheld", "closed"])
@pytest.mark.parametrize("explicit_zero", [False, True], ids=["omitted", "zero-target"])
@pytest.mark.parametrize("target_weight", [0.7, 1.0])
def test_pte_ignores_inactive_missing_prices(covar_method, closed, explicit_zero, target_weight):
    dates = pd.date_range("2020-01-01", periods=8)
    quotes = np.array([100, 105, 95, 110, 90, 115, 105, 120], dtype=float)
    prices = pd.DataFrame({"live": quotes, "old": [100, 101] + [np.nan] * 6}, index=dates)
    strategy = bt.Strategy("s", children=[bt.Security("live"), bt.Security("old")])
    strategy.use_integer_positions(False)
    strategy.setup(prices)
    strategy.update(dates[0])
    strategy.adjust(1000)
    strategy.update(dates[0])
    if closed:
        strategy.rebalance(0.2, "old")
        strategy.update(dates[1])
        strategy.close("old")
    strategy.update(dates[-1])
    strategy.rebalance(1.0, "live")
    strategy.update(dates[-1])
    targets = pd.DataFrame({"live": target_weight}, index=dates)
    if explicit_zero:
        targets["old"] = 0.0
    original_targets = targets.copy(deep=True)
    original_prices = strategy.universe.copy(deep=True)
    original_positions = strategy.positions.copy(deep=True)
    algo = bt.algos.PTE_Rebalance(0.05, targets, lookback=pd.DateOffset(days=7), covar_method=covar_method)

    returns = quotes[1:] / quotes[:-1] - 1
    variance = returns.var(ddof=1 if covar_method == "standard" else 0)
    expected_pte = abs(1.0 - target_weight) * np.sqrt(252 * variance)

    assert strategy["old"].position == 0
    assert bool(algo(strategy)) == bool(expected_pte > 0.05)
    pd.testing.assert_frame_equal(strategy.positions, original_positions)
    pd.testing.assert_frame_equal(strategy.universe, original_prices)
    pd.testing.assert_frame_equal(targets, original_targets)


@pytest.mark.parametrize("covar_method", ["standard", "ledoit-wolf"])
def test_pte_all_cash_with_zero_targets(covar_method):
    dates = pd.date_range("2020-01-01", periods=3)
    prices = pd.DataFrame({"old": [100, np.nan, np.nan]}, index=dates)
    strategy = bt.Strategy("s", children=[bt.Security("old")])
    strategy.setup(prices)
    strategy.update(dates[0])
    strategy.adjust(1000)
    strategy.update(dates[0])
    strategy.update(dates[-1])
    targets = pd.DataFrame({"old": 0.0}, index=dates)
    algo = bt.algos.PTE_Rebalance(0.05, targets, covar_method=covar_method)

    assert not algo(strategy)
    assert strategy.capital == 1000


@pytest.mark.parametrize("covar_method", ["standard", "ledoit-wolf"])
def test_pte_retains_unheld_nonzero_targets(covar_method):
    dates = pd.date_range("2020-01-01", periods=8)
    quotes = np.array([100, 105, 95, 110, 90, 115, 105, 120], dtype=float)
    prices = pd.DataFrame({"live": 100.0, "new": quotes}, index=dates)
    strategy = bt.Strategy("s", children=[bt.Security("live"), bt.Security("new")])
    strategy.use_integer_positions(False)
    strategy.setup(prices)
    strategy.update(dates[-1])
    strategy.adjust(1000)
    strategy.rebalance(1.0, "live")
    strategy.update(dates[-1])
    targets = pd.DataFrame({"live": 0.5, "new": 0.5}, index=dates)
    algo = bt.algos.PTE_Rebalance(0.05, targets, lookback=pd.DateOffset(days=7), covar_method=covar_method)

    assert strategy["new"].position == 0
    assert algo(strategy)


@pytest.mark.parametrize(
    "has_history, target_weight, cap, sells",
    [
        (False, 0.5, 0.05, True),
        (True, 0.5, 0.05, True),
        (False, 0.49, 0.05, False),
        (False, 0.5, 1.30, False),
    ],
)
def test_pte_ignores_missing_history_for_exactly_matched_holding(has_history, target_weight, cap, sells):
    dates = pd.date_range("2020-01-01", periods=9)
    prices = pd.DataFrame(
        {"a": [100, 105, 95, 110, 90, 115, 105, 100, 80], "b": 100.0},
        index=dates,
    )
    if not has_history:
        prices.loc[dates[:7], "b"] = np.nan
    targets = pd.DataFrame({"a": 0.0, "b": target_weight}, index=dates)
    gate = bt.algos.PTE_Rebalance(cap, targets, lookback=pd.DateOffset(days=7))
    rebalance = bt.AlgoStack(gate, bt.algos.WeighTarget(targets), bt.algos.Rebalance())

    def fund_and_check(strategy):
        if strategy.now == dates[-2]:
            strategy.transact(5, "a")
            strategy.transact(5, "b")
            strategy.update(strategy.now)
            rebalance(strategy)
        return True

    strategy = bt.Strategy("s", [fund_and_check], children=[bt.Security("a"), bt.Security("b")])
    backtest = bt.Backtest(strategy, prices, initial_capital=1_000, integer_positions=False)
    backtest.run()

    # A's sample tracking error annualizes to about 128% when B is exactly matched.
    # Selling A releases 500 in cash and avoids the next day's total loss of 100.
    assert backtest.strategy["a"].position == (0 if sells else 5)
    assert backtest.strategy["b"].position == 5
    assert backtest.strategy.capital == (500 if sells else 0)
    assert backtest.strategy.value == (1_000 if sells else 900)
