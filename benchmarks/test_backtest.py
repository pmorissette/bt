import numpy as np
import pandas as pd
import pytest

import bt


@pytest.fixture(
    scope="module",
    params=[(252, 10), (1000, 50)],
    ids=["1y-10-assets", "4y-50-assets"],
)
def prices(request):
    periods, assets = request.param
    rng = np.random.default_rng(42)
    returns = rng.normal(0.0002, 0.01, size=(periods, assets))
    return pd.DataFrame(
        100.0 * np.exp(returns.cumsum(axis=0)),
        index=pd.date_range("2010-01-01", periods=periods, freq="B"),
        columns=[f"asset_{index}" for index in range(assets)],
    )


@pytest.fixture(scope="module")
def fixed_income_data(prices):
    return {
        "bidoffer": prices * 0.001,
        "coupons": prices * 0.0001,
    }


def make_strategy(name):
    return bt.Strategy(
        name,
        [
            bt.algos.RunMonthly(),
            bt.algos.SelectAll(),
            bt.algos.WeighEqually(),
            bt.algos.Rebalance(),
        ],
    )


def run_equity_backtest(prices):
    backtest = bt.Backtest(make_strategy("equity"), prices)
    return bt.run(backtest, progress_bar=False)


def run_close_dead_backtest(prices):
    strategy = bt.Strategy(
        "close-dead",
        [bt.algos.SelectAll(include_no_data=True), bt.algos.WeighEqually(), bt.algos.CloseDead(), bt.algos.Rebalance()],
        children=list(prices.columns),
    )
    backtest = bt.Backtest(strategy, prices, integer_positions=False)
    return bt.run(backtest, progress_bar=False)


def run_select_types_backtest(prices, child_count):
    strategy = bt.Strategy(
        "select-types",
        [bt.algos.SelectAll(), bt.algos.SelectTypes(), bt.algos.RunMonthly(), bt.algos.WeighEqually(), bt.algos.Rebalance()],
        children=[bt.Security(name) for name in prices.columns[:child_count]],
    )
    backtest = bt.Backtest(strategy, prices, integer_positions=False, progress_bar=False)
    backtest.run()
    return backtest


def run_fixed_income_backtest(prices, additional_data, funded=False):
    strategy = bt.FixedIncomeStrategy(
        "fixed-income",
        [
            bt.algos.RunMonthly(),
            bt.algos.SelectAll(),
            bt.algos.WeighEqually(),
            *([bt.algos.SetNotional("notional")] if funded else []),
            bt.algos.Rebalance(),
        ],
        children=[bt.CouponPayingSecurity(column) for column in prices.columns],
    )
    backtest = bt.Backtest(strategy, prices, additional_data=additional_data)
    return bt.run(backtest, progress_bar=False)


class ExistingLifecycleRegistries(bt.Algo):
    def __call__(self, target):
        # Model a seasoned universe with overlapping rolled/matured instruments.
        if "closed" not in target.perm:
            labels = list(target.universe.columns)
            target.perm["closed"] = set(labels[:len(labels) // 2])
            target.perm["rolled"] = set(labels[len(labels) // 4:3 * len(labels) // 4])
        return True


def run_select_active_backtest(data, ranks, selected_count=None):
    first_active = 3 * len(data.columns) // 4
    selector = bt.algos.SelectAll() if selected_count is None else bt.algos.SelectThese(list(data.columns[first_active:first_active + selected_count]))
    strategy = bt.Strategy("active", [
        ExistingLifecycleRegistries(), selector, bt.algos.SelectActive(),
        bt.algos.SetStat("ranks"), bt.algos.SelectN(10, sort_descending=False, filter_selected=True),
        bt.algos.WeighEqually(), bt.algos.Rebalance(),
    ])
    backtest = bt.Backtest(strategy, data, additional_data={"ranks": ranks}, integer_positions=False, progress_bar=False)
    backtest.run()
    return backtest


@pytest.fixture(scope="module")
def completed_strategy(prices):
    backtest = bt.Backtest(make_strategy("history"), prices)
    backtest.run()
    return backtest.strategy


@pytest.mark.benchmark(group="preprocessing")
@pytest.mark.parametrize("columns,fragmented", [(1, False), (2000, False), (50, True)], ids=["narrow", "wide", "fragmented"])
def test_float_auxiliary_preprocessing(benchmark, columns, fragmented):
    dates = pd.bdate_range("2020-01-01", periods=252)
    prices = pd.DataFrame(100.0, index=dates, columns=["asset"])
    if fragmented:
        signals = pd.DataFrame(index=dates)
        for i in range(columns):
            signals[f"signal_{i}"] = 0.25
    else:
        signals = pd.DataFrame(0.25, index=dates, columns=[f"signal_{i}" for i in range(columns)])
    original = signals.copy(deep=True)

    backtest = benchmark(bt.Backtest, bt.Strategy("signals"), prices, additional_data={"signals": signals})

    processed = backtest.additional_data["signals"]
    assert processed.iloc[0].isna().all()
    pd.testing.assert_frame_equal(processed.iloc[1:], original, check_freq=False)
    pd.testing.assert_frame_equal(signals, original)


@pytest.mark.benchmark(group="backtest")
def test_equity_backtest(benchmark, prices):
    result = benchmark(run_equity_backtest, prices)

    assert result.prices.shape[0] == prices.shape[0] + 1


@pytest.mark.benchmark(group="backtest")
def test_daily_tax_liabilities_backtest(benchmark):
    dates = pd.bdate_range("2020-01-02", periods=252)
    prices = pd.DataFrame(100.0, index=dates, columns=[f"asset_{i}" for i in range(10)])

    def run():
        tax = bt.algos.run_always(bt.algos.TaxLiabilities(0.4, 0.2))
        stack = [bt.algos.RunMonthly(), bt.algos.SelectAll(), bt.algos.WeighEqually(), bt.algos.Rebalance(), tax]
        strategy = bt.Strategy("daily-tax", stack)
        backtest = bt.Backtest(strategy, prices, integer_positions=False, progress_bar=False)
        return bt.run(backtest)

    strategy = benchmark(run).backtests["daily-tax"].strategy
    ledger = strategy.perm["tax_liabilities"]
    pd.testing.assert_index_equal(ledger.index, dates.rename("Date"))
    np.testing.assert_allclose(strategy.values.loc[dates], 1_000_000.0)
    assert (ledger["tax"] == 0.0).all()


@pytest.mark.benchmark(group="backtest")
def test_close_dead_backtest(benchmark):
    # A wide, constant-price universe exercises lookups with an independent holdings oracle.
    data = pd.DataFrame(100.0, index=pd.bdate_range("2010-01-01", periods=252), columns=[f"asset_{i}" for i in range(500)])
    result = benchmark(run_close_dead_backtest, data)
    strategy = result.backtests["close-dead"].strategy

    assert strategy.values.iloc[1:].eq(1_000_000.0).all()
    assert all(child.position == 20.0 for child in strategy.children.values())


@pytest.mark.benchmark(group="backtest")
@pytest.mark.parametrize("child_count", [1, 10, 32, 1000])
def test_select_types_backtest(benchmark, child_count):
    # Daily type filtering followed by monthly allocation exercises a wide typed universe.
    data = pd.DataFrame(100.0, index=pd.bdate_range("2010-01-01", periods=252), columns=[f"asset_{i}" for i in range(1000)])
    strategy = benchmark(run_select_types_backtest, data, child_count).strategy

    assert strategy.values.iloc[1:].eq(1_000_000.0).all()
    assert len(strategy.children) == child_count
    assert all(np.isclose(child.position, 10000.0 / child_count) for child in strategy.children.values())
    assert strategy.temp["selected"] == list(data.columns[:child_count])


@pytest.mark.benchmark(group="backtest")
@pytest.mark.parametrize("selected_count", [1, 10, 31, 32, None], ids=["one", "ten", "below-cutoff", "at-cutoff", "whole-universe"])
def test_select_active_backtest(benchmark, selected_count):
    # Rank daily within the eligible universe, then fund its ten lowest-ranked assets.
    labels = [f"asset_{i}" for i in range(2000)]
    data = pd.DataFrame(100.0, index=pd.bdate_range("2010-01-01", periods=252), columns=labels)
    ranks = pd.DataFrame(np.broadcast_to(np.arange(len(labels)), data.shape), index=data.index, columns=labels)
    # Keep registry preparation fixed while varying the number of membership checks.
    backtest = benchmark(run_select_active_backtest, data, ranks, selected_count)
    strategy = backtest.strategy

    # Constant prices and equal weights reconstruct holdings independently of selection.
    held_count = min(10, selected_count) if selected_count is not None else 10
    assert strategy.temp["selected"] == labels[1500:1500 + held_count]
    assert set(strategy.children) == set(labels[1500:1500 + held_count])
    assert all(np.isclose(child.position, 10000.0 / held_count) for child in strategy.children.values())
    assert strategy.values.iloc[1:].eq(1_000_000.0).all()
    assert strategy.perm == {"closed": set(labels[:1000]), "rolled": set(labels[500:1500])}


@pytest.mark.benchmark(group="backtest")
def test_fixed_income_backtest(benchmark, prices, fixed_income_data):
    result = benchmark(run_fixed_income_backtest, prices, fixed_income_data)

    assert result.prices.shape[0] == prices.shape[0] + 1


@pytest.mark.benchmark(group="backtest")
def test_funded_fixed_income_backtest(benchmark, prices, fixed_income_data):
    additional_data = {**fixed_income_data, "notional": pd.Series(10000.0, index=prices.index)}
    result = benchmark(run_fixed_income_backtest, prices, additional_data, funded=True)

    strategy = result.backtests["fixed-income"].strategy
    assert strategy.notional_value > 0
    assert sum(security.coupons.sum() for security in strategy.securities) > 0


@pytest.mark.benchmark(group="history")
def test_strategy_prices(benchmark, prices, completed_strategy):
    result = benchmark(getattr, completed_strategy, "prices")

    assert result.index[-1] == prices.index[-1]


@pytest.mark.benchmark(group="backtest")
@pytest.mark.parametrize(
    "assets,selected_count,lookback_count,trade",
    [
        (10, 10, 1, True),
        (10, 10, 2, True),
        (500, 1, 8, True),
        (500, 500, 8, False),
        (100, 100, 8, True),
    ],
    ids=["single", "small", "sparse", "wide-signal", "trading"],
)
def test_multi_period_return_backtest(benchmark, assets, selected_count, lookback_count, trade):
    # Vary selection size separately from reductions, including small and sparse neighbors.
    data = pd.DataFrame(100.0, index=pd.bdate_range("2020-01-01", periods=252), columns=[f"asset_{i}" for i in range(assets)])
    selected = list(data.columns[:selected_count])
    lookbacks = [pd.DateOffset(days=days) for days in [5, 10, 21, 42, 63, 84, 126, 252][:lookback_count]]

    def run():
        stack = [bt.algos.SelectThese(selected), bt.algos.StatMultiPeriodReturn(lookbacks)]
        if trade:
            stack += [bt.algos.WeighEqually(), bt.algos.Rebalance()]
        backtest = bt.Backtest(bt.Strategy("multi-period", stack), data, integer_positions=False, progress_bar=False)
        backtest.run()
        return backtest

    strategy = benchmark(run).strategy
    # Constant prices independently fix signals, value, and equal-weight holdings.
    assert strategy.temp["stat"].eq(0.0).all()
    assert list(strategy.temp["stat"].index) == selected
    assert np.allclose(strategy.values.iloc[1:], 1_000_000.0)
    if trade:
        assert len(strategy.children) == selected_count
        assert all(np.isclose(child.position, 10000.0 / selected_count) for child in strategy.children.values())
    else:
        assert not strategy.children


@pytest.mark.benchmark(group="history")
def test_strategy_data(benchmark, prices, completed_strategy):
    result = benchmark(getattr, completed_strategy, "data")

    assert result.index[-1] == prices.index[-1]


@pytest.mark.benchmark(group="inverse-volatility")
@pytest.mark.parametrize("periods", [252, 20_000])
def test_weigh_inv_vol_bar_lookback(benchmark, periods):
    rng = np.random.default_rng(42)
    returns = rng.normal(0.0, 0.01, size=(periods, 200))
    prices = pd.DataFrame(
        100.0 * np.cumprod(1.0 + returns, axis=0),
        index=pd.bdate_range("1940-01-01", periods=periods),
        columns=[f"asset_{i}" for i in range(200)],
    )
    # Irregular column selection exposes copies made before limiting the rows.
    selected = np.sort(rng.choice(200, 20, replace=False))
    strategy = bt.Strategy("inverse-volatility")
    strategy.setup(prices)
    strategy.update(prices.index[-1])
    strategy.temp["selected"] = list(prices.columns[selected])
    algo = bt.algos.WeighInvVol(lookback=21)

    assert benchmark(algo, strategy)

    # Twenty-one prices contain the final twenty independently generated returns.
    expected = 1.0 / returns[-20:, selected].std(axis=0, ddof=1)
    expected /= expected.sum()
    np.testing.assert_allclose(strategy.temp["weights"].to_numpy(), expected)


@pytest.mark.benchmark(group="backtest")
@pytest.mark.parametrize("periods, assets", [(21, 4), (756, 100)])
@pytest.mark.parametrize("history", [0, 2])
def test_update_risk_backtest(benchmark, periods, assets, history):
    dates = pd.bdate_range("2021-01-04", periods=periods)
    data = pd.DataFrame(100.0, index=dates, columns=[f"asset_{i}" for i in range(assets)])
    unit_risk = pd.DataFrame(1.0, index=dates, columns=data.columns)

    def run():
        # Allocate once, but record risk daily even after RunOnce stops trading.
        risk = bt.algos.run_always(bt.algos.UpdateRisk("delta", history=history))
        strategy = bt.Strategy("risk-history", [bt.algos.RunOnce(), bt.algos.SelectAll(), bt.algos.WeighEqually(), bt.algos.Rebalance(), risk])
        backtest = bt.Backtest(strategy, data, additional_data={"unit_risk": {"delta": unit_risk}}, integer_positions=False, progress_bar=False)
        return bt.run(backtest, progress_bar=False)

    strategy = benchmark(run).backtests["risk-history"].strategy
    # Constant prices and unit risk independently fix values, holdings and exposure.
    np.testing.assert_allclose(strategy.values.loc[dates], 1_000_000.0)
    for node in [strategy, *strategy.children.values()]:
        expected = 10_000.0 if node is strategy else 10_000.0 / assets
        assert np.isclose(node.risk["delta"], expected)
        if history:
            np.testing.assert_allclose(node.risks.loc[dates, "delta"], expected)
        else:
            assert not hasattr(node, "risks")


@pytest.mark.benchmark(group="backtest")
def test_scalar_carry_observation_backtest(benchmark):
    # One funded bond portfolio exercises daily carry, including validation rereads.
    dates = pd.bdate_range("2021-01-04", periods=756)
    rng = np.random.default_rng(20261013)
    data = pd.DataFrame(100.0 * np.exp(rng.normal(0.0001, 0.007, (756, 50)).cumsum(axis=0)), index=dates, columns=[f"bond_{i}" for i in range(50)])
    additional = {"coupons": data * 0.0 + 0.01, "cost_long": data * 0.0 + 0.002, "notional": pd.Series(1_000_000.0, index=dates)}
    result = benchmark(run_fixed_income_backtest, data, additional, True)
    strategy = result.backtests["fixed-income"].strategy
    for security in strategy.securities:
        positions = security.positions
        np.testing.assert_allclose(security.coupons, positions * 0.01)
        np.testing.assert_allclose(security.holding_costs, positions.abs() * 0.002)


@pytest.mark.benchmark(group="backtest")
def test_nested_strategy_price_publication_backtest(benchmark):
    dates = pd.bdate_range("2015-01-02", periods=1260)
    data = pd.DataFrame(100.0, index=dates, columns=[f"asset_{i}" for i in range(100)])
    original = data.copy()

    def run():
        sleeves = [
            bt.Strategy(
                f"sleeve_{i}",
                [bt.algos.RunMonthly(), bt.algos.SelectAll(), bt.algos.WeighEqually(), bt.algos.Rebalance()],
                children=list(data.columns[i * 20 : (i + 1) * 20]),
            )
            for i in range(5)
        ]
        strategy = bt.Strategy("nested", [bt.algos.RunMonthly(), bt.algos.SelectAll(), bt.algos.WeighEqually(), bt.algos.Rebalance()], children=sleeves)
        backtest = bt.Backtest(strategy, data, integer_positions=False, progress_bar=False)
        result = bt.run(backtest, progress_bar=False)
        return result, backtest.strategy.positions

    result, positions = benchmark(run)
    # Constant prices fix the funded tree's NAV and each asset's 1% allocation.
    np.testing.assert_allclose(result.backtests["nested"].strategy.values.loc[dates], 1_000_000.0)
    np.testing.assert_allclose(positions.loc[dates], 100.0)
    pd.testing.assert_frame_equal(data, original)
