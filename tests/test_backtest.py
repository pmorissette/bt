from __future__ import division

import numpy as np
import pandas as pd
import pytest
import random

from unittest import mock

import bt


def test_backtest_copies_strategy():
    s = mock.MagicMock()
    data = pd.DataFrame(
        index=pd.date_range("2010-01-01", periods=5), columns=["a", "b"], data=100
    )

    actual = bt.Backtest(s, data, progress_bar=False)

    assert id(s) != id(actual.strategy)


@pytest.mark.parametrize("dtype", ["float64", "Float32", "Float64", "Int64", "UInt64"])
@pytest.mark.parametrize("explicit", [False, True], ids=["lazy", "explicit"])
def test_backtest_nullable_numeric_prices(dtype, explicit):
    dates = pd.date_range("2024-01-02", periods=4)
    data = pd.DataFrame({"A": [100, 110, 115, 120], "B": [None, 100, 100, 100]}, index=dates, dtype=dtype)
    original = data.copy(deep=True)
    strategy = bt.Strategy(
        "buy_and_hold",
        [bt.algos.RunOnce(), bt.algos.SelectThese(["A"]), bt.algos.WeighEqually(), bt.algos.Rebalance()],
        children=[bt.Security("A"), bt.Security("B")] if explicit else [],
    )
    backtest = bt.Backtest(strategy, data, initial_capital=1000, progress_bar=False)
    backtest.run()

    # Ten shares bought at 100 account for every subsequent portfolio value.
    np.testing.assert_allclose(backtest.strategy.values, [1000, 1000, 1100, 1150, 1200])
    assert backtest.strategy["A"].position == 10
    assert backtest.strategy.capital == 0
    if explicit:
        assert backtest.strategy["B"].position == 0
    pd.testing.assert_frame_equal(data, original)


def test_backtest_dates_set():
    s = mock.MagicMock()
    data = pd.DataFrame(
        index=pd.date_range("2010-01-01", periods=5), columns=["a", "b"], data=100
    )

    actual = bt.Backtest(s, data, progress_bar=False)

    # must account for 't0' addition
    assert len(actual.dates) == len(data.index) + 1
    assert actual.dates[1] == data.index[0]
    assert actual.dates[-1] == data.index[-1]


def test_backtest_rejects_unsorted_dates():
    s = mock.MagicMock()
    data = pd.DataFrame(
        index=pd.to_datetime(["2010-01-03", "2010-01-01", "2010-01-04"]),
        columns=["a", "b"],
        data=100,
    )

    with pytest.raises(ValueError, match="monotonic increasing"):
        bt.Backtest(s, data, progress_bar=False)


def test_backtest_accepts_monotonic_duplicate_dates():
    s = mock.MagicMock()
    data = pd.DataFrame(
        index=pd.to_datetime(["2010-01-01", "2010-01-01", "2010-01-02"]),
        columns=["a", "b"],
        data=100,
    )

    actual = bt.Backtest(s, data, progress_bar=False)

    assert actual.dates[1:].equals(data.index)


@pytest.mark.parametrize("trade, expected_return", [(False, 0.0), (True, 0.1)], ids=["cash-only", "buy-after-duplicates"])
def test_backtest_holds_cash_on_duplicate_dates(trade, expected_return):
    dates = pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-02", "2024-01-03", "2024-01-04"])
    prices = pd.DataFrame({"a": [100.0, 100.0, 100.0, 100.0, 110.0]}, index=dates)
    algos = [bt.algos.RunOnDate(dates[3]), bt.algos.WeighSpecified(a=1.0), bt.algos.Rebalance()] if trade else []
    backtest = bt.Backtest(bt.Strategy("portfolio", algos), prices, initial_capital=1000.0)
    backtest.run()

    np.testing.assert_allclose(backtest.strategy.prices, [100.0] * 5 + [110.0 if trade else 100.0])
    assert backtest.stats.total_return == pytest.approx(expected_return)


def test_backtest_auto_name():
    s = mock.MagicMock()
    s.name = "s"
    data = pd.DataFrame(
        index=pd.date_range("2010-01-01", periods=5), columns=["a", "b"], data=100
    )

    actual = bt.Backtest(s, data, progress_bar=False)

    assert actual.name == "s"


@pytest.mark.parametrize(
    "report",
    [
        pytest.param(lambda b: b.run(), id="rerun"),
        pytest.param(bt.run, id="run"),
        pytest.param(bt.backtest.Result, id="result"),
        pytest.param(bt.backtest.RandomBenchmarkResult, id="random-result"),
        pytest.param(
            lambda b: bt.backtest.benchmark_random(b, bt.Strategy("random"), nsim=1),
            id="benchmark",
        ),
    ],
)
def test_incomplete_backtest_cannot_be_reused_or_reported(report):
    dates = pd.date_range("2024-01-02", periods=3)

    def fail_on_second_bar(target):
        if target.now == dates[1]:
            raise ValueError("strategy interrupted")
        return True

    strategy = bt.Strategy(
        "interrupted",
        [fail_on_second_bar, bt.algos.RunOnce(), bt.algos.WeighSpecified(a=1.0), bt.algos.Rebalance()],
    )
    data = pd.DataFrame({"a": [100.0, 110.0, 120.0]}, index=dates)
    backtest = bt.Backtest(strategy, data, initial_capital=1000.0)
    with pytest.raises(ValueError, match="strategy interrupted"):
        bt.run(backtest)

    with pytest.raises(RuntimeError, match="Backtest 'interrupted' is incomplete"):
        report(backtest)
    assert backtest.strategy.now == dates[1]


def test_incomplete_fixed_income_backtest_cannot_be_renormalized():
    dates = pd.date_range("2024-01-02", periods=3)

    def fail_on_second_bar(target):
        if target.now == dates[1]:
            raise ValueError("strategy interrupted")
        return True

    backtest = bt.Backtest(
        bt.FixedIncomeStrategy("interrupted", [fail_on_second_bar]),
        pd.DataFrame({"bond": [100.0, 110.0, 120.0]}, index=dates),
    )
    with pytest.raises(ValueError, match="strategy interrupted"):
        bt.run(backtest)

    with pytest.raises(RuntimeError, match="Backtest 'interrupted' is incomplete"):
        bt.backtest.RenormalizedFixedIncomeResult(1000.0, backtest)


def test_completed_backtest_can_reuse_results_without_rerunning():
    dates = pd.date_range("2024-01-02", periods=3)
    calls = []

    def record_call(target):
        calls.append(target.now)
        return True

    backtest = bt.Backtest(
        bt.Strategy("completed", [record_call]),
        pd.DataFrame({"a": [100.0, 110.0, 120.0]}, index=dates),
    )
    first = bt.run(backtest)
    second = bt.run(backtest)

    assert calls == list(dates)
    pd.testing.assert_frame_equal(first.prices, second.prices)


def test_initial_capital_set():
    s = mock.MagicMock()
    data = pd.DataFrame(
        index=pd.date_range("2010-01-01", periods=5), columns=["a", "b"], data=100
    )

    actual = bt.Backtest(s, data, initial_capital=302, progress_bar=False)
    actual.run()

    s = actual.strategy

    s.adjust.assert_called_with(302)


def test_run_loop():
    s = mock.MagicMock()
    # run loop checks on this
    s.bankrupt = False
    data = pd.DataFrame(
        index=pd.date_range("2010-01-01", periods=5), columns=["a", "b"], data=100
    )

    actual = bt.Backtest(s, data, initial_capital=302, progress_bar=False)
    actual.run()

    s = actual.strategy

    # account for first update call to 'setup' initial state
    assert s.update.call_count == 10 + 1
    assert s.run.call_count == 5


@pytest.mark.parametrize("depth", [1, 2])
def test_bootstrap_preserves_child_momentum(depth):
    dates = pd.date_range("2024-01-01", periods=5)
    prices = pd.DataFrame({"x": [100.0, 110.0, 120.0, 130.0, 140.0], "y": 100.0}, index=dates)

    def child(name, ticker):
        result = bt.Strategy(
            name,
            [bt.algos.RunOnce(), bt.algos.SelectThese([ticker]), bt.algos.WeighEqually(), bt.algos.Rebalance()],
            children=[ticker],
        )
        if depth == 2:
            result = bt.Strategy(
                name,
                [bt.algos.RunOnce(), bt.algos.SelectAll(), bt.algos.WeighEqually(), bt.algos.Rebalance()],
                children=[result],
            )
        return result

    class ParentWeights(bt.Algo):
        def __call__(self, target):
            if target.now == dates[0]:
                target.temp["weights"] = {"slow": 0.5, "fast": 0.5}
            else:
                target.temp["selected"] = ["slow", "fast"]
                bt.algos.SelectMomentum(1, lookback=pd.DateOffset(days=2))(target)
                bt.algos.WeighEqually()(target)
                target.perm["momentum_selection"] = list(target.temp["selected"])
            return True

    strategy = bt.Strategy(
        "parent",
        [bt.algos.RunOnDate(dates[0], dates[2]), ParentWeights(), bt.algos.Rebalance()],
        children=[child("slow", "y"), child("fast", "x")],
    )
    backtest = bt.Backtest(strategy, prices, initial_capital=1000, integer_positions=False, progress_bar=False)
    backtest.run()
    parent = backtest.strategy
    # Child prices must inform selection; a correct real NAV alone can hide a
    # paper RunOnce consumed before the first available market price.
    np.testing.assert_allclose(parent["fast"].prices.loc[dates], [100, 110, 120, 130, 140])
    np.testing.assert_allclose(parent.universe.loc[dates, "fast"], [100, 110, 120, 130, 140])
    assert parent.perm["momentum_selection"] == ["fast"]
    # Five shares of each cost 1000. On Jan 3 the 1100 NAV buys 1100/120 x;
    # the following day's independent cash + quantity * price is 1191 2/3.
    assert parent.values.loc[dates[2]] == pytest.approx(5 * 120 + 5 * 100)
    assert parent.positions.loc[dates[3], "x"] == pytest.approx(1100 / 120)
    assert parent.positions.loc[dates[3], "y"] == pytest.approx(0)
    assert parent.values.loc[dates[3]] == pytest.approx(1100 * 130 / 120)


@pytest.mark.parametrize("missing_first_price", [False, True])
def test_paper_algos_run_on_every_real_date(missing_first_price):
    dates = pd.date_range("2024-01-01", periods=3)
    prices = pd.DataFrame({"x": [100.0, 110.0, 120.0]}, index=dates)
    if missing_first_price:
        prices.iloc[0] = np.nan

    class RecordDate(bt.Algo):
        def __call__(self, target):
            target.perm.setdefault("dates", []).append(target.now)
            return True

    child = bt.Strategy("child", [RecordDate()])
    backtest = bt.Backtest(bt.Strategy("parent", children=[child]), prices, progress_bar=False)
    backtest.run()
    # An all-missing real bar is still a trading date, unlike the added row.
    assert backtest.strategy["child"]._paper.perm["dates"] == list(dates)
    assert backtest.strategy["child"].perm["dates"] == list(dates)


def test_bootstrap_marker_clears_after_update_failure():
    dates = pd.date_range("2024-01-01", periods=2)
    backtest = bt.Backtest(bt.Strategy("parent"), pd.DataFrame({"x": 100.0}, index=dates), progress_bar=False)
    with (
        mock.patch.object(backtest.strategy, "update", side_effect=ValueError("update failed")),
        pytest.raises(ValueError, match="update failed"),
    ):
        backtest.run()
    assert backtest.strategy._in_bootstrap is False


def _corporate_actions_backtest(prices, weights, splits=None, run_algo=bt.algos.RunOnce, integer_positions=False):
    stack = []
    if splits is not None:
        dividends = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
        stack.append(bt.algos.CorporateActions(dividends, splits.reindex(columns=prices.columns).fillna(1.0)))
    stack += [run_algo(), bt.algos.SelectAll(), bt.algos.WeighSpecified(**weights), bt.algos.Rebalance()]
    backtest = bt.Backtest(bt.Strategy("s", stack), prices, initial_capital=1_000_000, integer_positions=integer_positions, progress_bar=False)
    backtest.run()
    return backtest.strategy


# Unadjusted prices with a split on the third date, and the same prices back-adjusted.
SPLIT_CASES = {
    # 15% short through a 1-for-10 reverse split
    "short_reverse_split": ({"a": [2.0, 2.0, 20.0, 20.0, 19.8, 20.2]}, {"a": [20.0, 20.0, 20.0, 20.0, 19.8, 20.2]}, {"a": 0.1}, {"a": -0.15}),
    # 1.25x long through a 10-for-1 split
    "levered_long_split": ({"a": [100.0, 102.0, 10.3, 10.4, 10.5, 10.6]}, {"a": [10.0, 10.2, 10.3, 10.4, 10.5, 10.6]}, {"a": 10.0}, {"a": 1.25}),
    # 100% long b with a 3% short in a, which does a 1-for-50 reverse split
    "long_short_reverse_split": (
        {"a": [1.0, 1.0, 50.0, 50.5, 49.0, 50.0], "b": [100.0, 101.0, 102.0, 101.0, 103.0, 104.0]},
        {"a": [50.0, 50.0, 50.0, 50.5, 49.0, 50.0], "b": [100.0, 101.0, 102.0, 101.0, 103.0, 104.0]},
        {"a": 0.02},
        {"a": -0.03, "b": 1.0},
    ),
}


def _split_frames(case):
    raw, adjusted, ratios, weights = SPLIT_CASES[case]
    dates = pd.date_range("2024-06-03", periods=6)
    splits = pd.DataFrame(1.0, index=dates, columns=list(ratios))
    for name, ratio in ratios.items():
        splits.loc[dates[2], name] = ratio
    return pd.DataFrame(raw, index=dates), pd.DataFrame(adjusted, index=dates), splits, weights


@pytest.mark.parametrize("run_algo", [bt.algos.RunOnce, bt.algos.RunDaily])
@pytest.mark.parametrize("case", list(SPLIT_CASES))
def test_split_does_not_trigger_false_bankruptcy(case, run_algo):
    raw, adjusted, splits, weights = _split_frames(case)

    unadjusted = _corporate_actions_backtest(raw, weights, splits, run_algo)
    expected = _corporate_actions_backtest(adjusted, weights, run_algo=run_algo)

    # Valuing the pre-split position at the post-split price would make each book look insolvent.
    assert not expected.bankrupt
    assert not unadjusted.bankrupt
    pd.testing.assert_series_equal(unadjusted.values, expected.values)
    for name in weights:
        assert unadjusted[name].position == pytest.approx(expected[name].position)


@pytest.mark.parametrize("parent_run_algo", [bt.algos.RunOnce, bt.algos.RunDaily])
@pytest.mark.parametrize("case", list(SPLIT_CASES))
def test_split_does_not_bankrupt_child_strategy_paper(case, parent_run_algo):
    raw, adjusted, splits, weights = _split_frames(case)

    def run(prices, corporate_actions):
        stack = [bt.algos.CorporateActions(pd.DataFrame(0.0, index=prices.index, columns=prices.columns), splits)] if corporate_actions else []
        stack += [bt.algos.RunOnce(), bt.algos.SelectAll(), bt.algos.WeighSpecified(**weights), bt.algos.Rebalance()]
        child = bt.Strategy("child", stack)
        parent = bt.Strategy("parent", [parent_run_algo(), bt.algos.SelectAll(), bt.algos.WeighSpecified(child=1.0), bt.algos.Rebalance()], [child])
        backtest = bt.Backtest(parent, prices, initial_capital=1_000_000, integer_positions=False, progress_bar=False)
        backtest.run()
        return backtest.strategy

    unadjusted = run(raw, corporate_actions=True)
    expected = run(adjusted, corporate_actions=False)

    # The child's price comes from its paper portfolio, and a parent that rebalances daily
    # values the child before the child's Algos run.
    assert not unadjusted["child"]._paper.bankrupt
    assert not unadjusted.bankrupt
    pd.testing.assert_series_equal(unadjusted["child"].prices, expected["child"].prices)
    pd.testing.assert_series_equal(unadjusted.values, expected.values)
    for name in weights:
        assert unadjusted["child"][name].position == pytest.approx(expected["child"][name].position)


@pytest.mark.parametrize("run_algo", [bt.algos.RunOnce, bt.algos.RunDaily])
@pytest.mark.parametrize("case", list(SPLIT_CASES))
def test_split_is_not_reported_as_a_transaction(case, run_algo):
    raw, adjusted, splits, weights = _split_frames(case)

    actual = _corporate_actions_backtest(raw, weights, splits, run_algo).get_transactions()
    expected = _corporate_actions_backtest(adjusted, weights, run_algo=run_algo).get_transactions()

    # Restate the back-adjusted fills in the shares and prices traded before each later split.
    later_splits = splits.reindex(columns=raw.columns).fillna(1.0).iloc[::-1].cumprod().iloc[::-1].shift(-1, fill_value=1.0)
    factor = later_splits.stack().reindex(expected.index)
    expected["quantity"] /= factor
    expected["price"] *= factor

    pd.testing.assert_frame_equal(actual, expected)


@pytest.mark.parametrize("bidoffer", [False, True])
def test_split_date_transaction_reports_only_the_fill(bidoffer):
    dates = pd.date_range("2024-06-03", periods=4)
    prices = pd.DataFrame({"a": [100.0, 100.0, 50.0, 50.0]}, index=dates)
    splits = pd.DataFrame({"a": [1.0, 1.0, 2.0, 1.0]}, index=dates)
    additional_data = {"bidoffer": pd.DataFrame({"a": 1.0}, index=dates)} if bidoffer else {}
    strategy = bt.Strategy(
        "s",
        [
            bt.algos.CorporateActions(pd.DataFrame(), splits),
            bt.algos.RunOnDate(dates[0], dates[2]),
            bt.algos.WeighSpecified(a=1.0),
            bt.algos.Rebalance(),
        ],
    )
    backtest = bt.Backtest(strategy, prices, initial_capital=10_000, additional_data=additional_data, progress_bar=False)
    backtest.run()

    if bidoffer:
        # 99 shares at the 100.5 ask leave 50.5 in cash, which buys one more share at the post-split 50.5 ask.
        traded, quantities, fill_prices, position = [dates[0], dates[2]], [99.0, 1.0], [100.5, 50.5], 199.0
    else:
        # 100 shares use all the cash, so nothing trades on the split date.
        traded, quantities, fill_prices, position = [dates[0]], [100.0], [100.0], 200.0
    index = pd.MultiIndex.from_arrays([traded, ["a"] * len(traded)], names=["Date", "Security"])
    expected = pd.DataFrame({"price": fill_prices, "quantity": quantities}, index=index)
    pd.testing.assert_frame_equal(backtest.strategy.get_transactions(), expected)
    assert backtest.strategy["a"].position == position


@pytest.mark.parametrize("ratios", [(2.0, 3.0), (2.0, 0.5)])
@pytest.mark.parametrize("quantity", [0.0, 5.0])
def test_transaction_report_accumulates_same_date_splits(ratios, quantity):
    dates = pd.date_range("2024-01-01", periods=2)
    factor = ratios[0] * ratios[1]
    actions = [bt.algos.CorporateActions(pd.DataFrame(), pd.DataFrame({"a": [1.0, ratio]}, index=dates)) for ratio in ratios]
    strategy = bt.Strategy("s", actions, children=[bt.Security("a")])
    strategy.setup(pd.DataFrame({"a": [60.0, 60.0 / factor]}, index=dates), bidoffer={})
    strategy.adjust(1000.0)
    strategy.update(dates[0])
    strategy.transact(10.0, "a")
    strategy.update(dates[0])

    # Both actions change the position before the same bar's real fill.
    strategy.update(dates[1])
    strategy["a"].transact(quantity, price=60.0 / factor + 0.5)
    transactions = strategy.get_transactions()

    assert transactions.loc[(dates[0], "a"), "quantity"] == 10.0
    assert strategy["a"].position == 10.0 * factor + quantity
    if quantity:
        assert transactions.loc[(dates[1], "a"), "quantity"] == quantity
        assert transactions.loc[(dates[1], "a"), "price"] == 60.0 / factor + 0.5
    else:
        assert transactions.index.tolist() == [(dates[0], "a")]


def test_split_is_not_reported_for_sleeves_sharing_a_security():
    dates = pd.date_range("2024-06-03", periods=4)
    # A 3-for-1 split on the third date.
    prices = pd.DataFrame({"a": [101.37, 99.91, 98.23 / 3, 97.0 / 3]}, index=dates)
    splits = pd.DataFrame({"a": [1.0, 1.0, 3.0, 1.0]}, index=dates)

    def sleeve(name, weight):
        algos = [bt.algos.CorporateActions(pd.DataFrame(), splits), bt.algos.RunOnce(), bt.algos.WeighSpecified(a=weight), bt.algos.Rebalance()]
        return bt.Strategy(name, algos)

    parent = bt.Strategy("parent", [bt.algos.RunOnce(), bt.algos.WeighSpecified(long=0.6, short=0.4), bt.algos.Rebalance()], [sleeve("long", 1.0), sleeve("short", -0.5)])
    backtest = bt.Backtest(parent, prices, integer_positions=False, progress_bar=False)
    backtest.run()

    # The sleeves trade only on the first date: 600,000 long and 200,000 short at 101.37.
    transactions = backtest.strategy.get_transactions()
    assert transactions.index.tolist() == [(dates[0], "a")]
    assert transactions.loc[(dates[0], "a"), "quantity"] == pytest.approx(400_000 / 101.37)


@pytest.mark.parametrize("run_algo", [bt.algos.RunOnce, bt.algos.RunDaily])
@pytest.mark.parametrize("ratio", [0.1, 2.0])
def test_bankruptcy_on_split_date_leaves_strategy_flat(ratio, run_algo):
    # 3x long; the adjusted price falls 60% on the split date, so the book really is insolvent.
    dates = pd.date_range("2024-06-03", periods=6)
    adjusted = pd.DataFrame({"a": [100.0, 100.0, 40.0, 42.0, 44.0, 46.0]}, index=dates)
    raw = adjusted.copy()
    raw.iloc[2:] /= ratio
    splits = pd.DataFrame(1.0, index=dates, columns=["a"])
    splits.loc[dates[2], "a"] = ratio

    unadjusted = _corporate_actions_backtest(raw, {"a": 3.0}, splits, run_algo)
    expected = _corporate_actions_backtest(adjusted, {"a": 3.0}, run_algo=run_algo)

    # The bankruptcy is declared when the date is marked, before Rebalance can trade.
    assert expected.bankrupt
    assert unadjusted.bankrupt
    assert unadjusted["a"].position == 0
    assert unadjusted.values.iloc[-1] == pytest.approx(-800_000.0)
    pd.testing.assert_series_equal(unadjusted.values, expected.values)


@pytest.mark.parametrize(("dtype", "position", "factor"), [("float16", 40_000.0, 2.0), ("float32", 2.0**80, 2.0**60)])
@pytest.mark.parametrize("action", ["split", "dividend"])
def test_corporate_action_preserves_finite_products(dtype, position, factor, action):
    dates = pd.to_datetime(["2024-01-02", "2025-01-02"])
    initial_capital = 2.0 * position
    prices = pd.DataFrame({"a": [1.0, 1.0 / factor if action == "split" else 1.0]}, index=dates)
    fills = pd.DataFrame(
        {"quantity": [position], "price": [None]},
        index=pd.MultiIndex.from_tuples([(dates[0], "a")], names=["Date", "Security"]),
    )
    actions = pd.DataFrame({"a": [factor]}, index=dates[1:], dtype=dtype)
    empty = pd.DataFrame()
    corporate_actions = bt.algos.CorporateActions(
        dividends=actions if action == "dividend" else empty,
        splits=actions if action == "split" else empty,
    )
    strategy = bt.Strategy("s", [bt.algos.ReplayTransactions("fills"), corporate_actions])
    backtest = bt.Backtest(strategy, prices, initial_capital=initial_capital, integer_positions=False, additional_data={"fills": fills})
    with np.errstate(over="raise", invalid="raise"):
        backtest.run()

    # The ratio and position are exactly representable; the product needs a wider range.
    expected_product = position * factor
    result = backtest.strategy
    assert result["a"].position == (expected_product if action == "split" else position)
    assert result.cash.loc[dates[-1]] == (position if action == "split" else position + expected_product)
    assert result.values.loc[dates[-1]] == (initial_capital if action == "split" else initial_capital + expected_product)
    assert result.get_transactions()["quantity"].to_list() == [position]


@pytest.mark.parametrize("action", ["split", "dividend"])
def test_corporate_action_preserves_integer_product_after_narrow_split(action):
    dates = pd.to_datetime(["2024-01-02", "2025-01-02", "2026-01-02"])
    prices = pd.DataFrame({"a": [1.0, 0.5, 0.25 if action == "split" else 0.5]}, index=dates)
    fills = pd.DataFrame(
        {"quantity": [20_000.0], "price": [None]},
        index=pd.MultiIndex.from_tuples([(dates[0], "a")], names=["Date", "Security"]),
    )
    initial_split = pd.DataFrame({"a": [2.0]}, index=dates[1:2], dtype="float16")
    follow_up_dates = dates[2:] if action == "split" else dates[1:2]
    follow_up = pd.DataFrame({"a": [2]}, index=follow_up_dates, dtype="int8")
    empty = pd.DataFrame()
    strategy = bt.Strategy(
        "s",
        [
            bt.algos.ReplayTransactions("fills"),
            bt.algos.CorporateActions(empty, initial_split),
            bt.algos.CorporateActions(follow_up if action == "dividend" else empty, follow_up if action == "split" else empty),
        ],
    )
    backtest = bt.Backtest(strategy, prices, initial_capital=40_000.0, additional_data={"fills": fills})
    with np.errstate(over="raise", invalid="raise"):
        backtest.run()

    # The first split leaves 40,000 shares. The integer action either doubles them or pays 80,000.
    result = backtest.strategy
    assert result.positions.loc[dates[1], "a"] == 40_000.0
    assert result.positions.loc[dates[-1], "a"] == (80_000.0 if action == "split" else 40_000.0)
    assert result.cash.loc[dates[-1]] == (20_000.0 if action == "split" else 100_000.0)
    assert result.values.loc[dates[-1]] == (40_000.0 if action == "split" else 120_000.0)
    assert result.get_transactions()["quantity"].to_list() == [20_000.0]


@pytest.mark.parametrize("integer_positions", [False, True])
@pytest.mark.parametrize("run_algo", [bt.algos.RunOnce, bt.algos.RunDaily])
def test_insolvent_strategy_still_goes_bankrupt(run_algo, integer_positions):
    dates = pd.date_range("2024-06-03", periods=6)
    prices = pd.DataFrame({"a": [100.0, 100.0, 50.0, 55.0, 60.0, 65.0]}, index=dates)

    s = _corporate_actions_backtest(prices, {"a": 3.0}, run_algo=run_algo, integer_positions=integer_positions)

    assert s.bankrupt
    assert s["a"].position == 0
    assert (s.values.iloc[3:] == -500_000.0).all()


@pytest.mark.parametrize("integer_positions", [False, True])
@pytest.mark.parametrize("debit_kind", ["withdrawal", "dividend"])
def test_rebalance_keeps_positions_closed_after_intrabar_bankruptcy(integer_positions, debit_kind):
    dates = pd.date_range("2024-06-03", periods=3)
    prices = pd.DataFrame({"a": [100.0, 100.0, 110.0]}, index=dates)
    if debit_kind == "withdrawal":
        debit = bt.algos.CapitalFlow(-1250.0)
    else:
        dividends = pd.DataFrame({"a": [125.0]}, index=dates[1:2])
        debit = bt.algos.CorporateActions(dividends, pd.DataFrame())

    def apply_debit(target):
        if target.now == dates[1]:
            debit(target)
            if debit_kind == "dividend":
                # Exercise an already-liquidated account as well as a stale one.
                assert target.value == pytest.approx(-250.0)
        return True

    strategy = bt.Strategy("short", [apply_debit, bt.algos.WeighSpecified(a=-1.0), bt.algos.Rebalance()])
    backtest = bt.Backtest(strategy, prices, initial_capital=1000.0, integer_positions=integer_positions)
    backtest.run()

    # The short sale raises 1,000. The debit costs 1,250 and covering costs 1,000.
    result = backtest.strategy
    assert result.bankrupt
    np.testing.assert_allclose(result.positions.loc[dates, "a"], [-10.0, 0.0, 0.0])
    np.testing.assert_allclose(result.cash.loc[dates], [2000.0, -250.0, -250.0])
    np.testing.assert_allclose(result.values.loc[dates], [1000.0, -250.0, -250.0])


@pytest.mark.parametrize(("last_prices", "child_price"), [([50.0, 55.0, 60.0], -50.0), ([0.0, 5.0, 10.0], -200.0)])
def test_bankrupt_child_paper_portfolio_stays_flat(last_prices, child_price):
    dates = pd.date_range("2024-06-03", periods=5)
    prices = pd.DataFrame({"a": [100.0, 100.0, *last_prices]}, index=dates)
    child = bt.Strategy("child", [bt.algos.RunDaily(), bt.algos.SelectAll(), bt.algos.WeighSpecified(a=3.0), bt.algos.Rebalance()])
    backtest = bt.Backtest(bt.Strategy("parent", children=[child]), prices, integer_positions=False, progress_bar=False)

    backtest.run()

    # The parent holds cash. Its child's paper portfolio has 30,000 shares and owes 2,000,000 before liquidation.
    sleeve = backtest.strategy["child"]
    assert (backtest.strategy.values == 1_000_000).all()
    assert (sleeve.prices.loc[dates[2:]] == child_price).all()
    assert sleeve._paper["a"].position == 0


@pytest.mark.parametrize("integer_positions", [False, True])
def test_bankruptcy_at_zero_price_flattens_before_the_algos_run(integer_positions):
    # Rebalance cannot allocate at a price of 0, so the bankruptcy must stop the Algos.
    dates = pd.date_range("2024-06-03", periods=6)
    prices = pd.DataFrame({"a": [100.0, 100.0, 0.0, 0.0, 0.0, 0.0]}, index=dates)

    s = _corporate_actions_backtest(prices, {"a": 3.0}, run_algo=bt.algos.RunDaily, integer_positions=integer_positions)

    assert s.bankrupt
    assert s["a"].position == 0
    assert (s.values.iloc[3:] == -2_000_000.0).all()


@pytest.mark.parametrize("nested_stack", [False, True])
@pytest.mark.parametrize("nested_strategy", [False, True])
@pytest.mark.parametrize("run_algo", [bt.algos.RunOnce, bt.algos.RunWeekly])
def test_split_is_applied_on_dates_the_stack_skips(nested_stack, nested_strategy, run_algo):
    raw, adjusted, splits, weights = _split_frames("levered_long_split")

    def run(prices, corporate_actions):
        algos = [bt.algos.WeighSpecified(**weights), bt.algos.Rebalance()]
        if corporate_actions:
            algos.insert(0, bt.algos.CorporateActions(pd.DataFrame(), splits))
        if nested_stack:
            algos = [bt.AlgoStack(*algos)]
        strategy = bt.Strategy("child", [run_algo(), *algos], children=list(weights))
        if nested_strategy:
            strategy = bt.Strategy("parent", [bt.algos.WeighSpecified(child=1.0), bt.algos.Rebalance()], [strategy])
        backtest = bt.Backtest(strategy, prices, integer_positions=False, progress_bar=False)
        backtest.run()
        return backtest.strategy

    actual = run(raw, corporate_actions=True)
    expected = run(adjusted, corporate_actions=False)

    assert not actual.bankrupt
    pd.testing.assert_series_equal(actual.values, expected.values)
    if nested_strategy:
        actual, expected = actual["child"], expected["child"]
        pd.testing.assert_series_equal(actual.prices, expected.prices)
    assert actual["a"].position == pytest.approx(expected["a"].position)


@pytest.mark.parametrize("ratio", [np.inf, 2.0])
def test_corporate_actions_validates_a_purchase_after_the_date_hook(ratio):
    dates = pd.date_range("2024-06-03", periods=2)
    prices = pd.DataFrame({"a": 10.0}, index=dates)
    dividends = pd.DataFrame({"a": [0.5]}, index=dates[:1])
    splits = pd.DataFrame({"a": [ratio]}, index=dates[:1])
    actions = bt.algos.CorporateActions(dividends, splits)
    strategy = bt.Strategy("s", [bt.algos.RunOnce(), bt.algos.WeighSpecified(a=1.0), bt.algos.Rebalance(), actions])
    backtest = bt.Backtest(strategy, prices, initial_capital=1000, progress_bar=False)
    if np.isinf(ratio):
        with pytest.raises(ValueError, match="split ratio must be finite"):
            backtest.run()
        assert backtest.strategy.capital == 0
    else:
        backtest.run()
        # The shares were bought on the ex date, so they do not receive its dividend.
        assert backtest.strategy.capital == 0
        assert backtest.strategy.value == 1000
    # The purchase was executed at the post-split price before the action ran.
    assert backtest.strategy["a"].position == 100


def test_corporate_actions_applies_each_split_once():
    dates = pd.date_range("2024-06-03", periods=4)
    prices = pd.DataFrame({"a": [10.0, 10.0, 5.0, 5.0]}, index=dates)
    splits = pd.DataFrame({"a": [1.0, 1.0, 2.0, 1.0]}, index=dates)
    dividends = pd.DataFrame({"a": [0.0, 0.0, 0.1, 0.0]}, index=dates)
    # A child built with parent= shares the parent's instance; the child's paper portfolio has a copy.
    corporate_actions = bt.algos.CorporateActions(dividends, splits)
    parent = bt.Strategy("parent", [corporate_actions, bt.algos.RunOnce(), bt.algos.WeighSpecified(a=0.5, child=0.5), bt.algos.Rebalance()], ["a"])
    bt.Strategy("child", [corporate_actions, bt.algos.RunOnce(), bt.algos.WeighSpecified(a=1.0), bt.algos.Rebalance()], parent=parent)
    backtest = bt.Backtest(parent, prices, initial_capital=1_000_000, integer_positions=False, progress_bar=False)
    backtest.run()
    s = backtest.strategy

    # Each split is applied when the strategy moves to the date and not again when the Algos run.
    assert s["a"].position == 100_000
    assert s["child"]["a"].position == 100_000
    assert s["child"]._paper["a"].position == 200_000
    # The dividend is paid once, on the post-split positions.
    assert s.values.iloc[-1] == pytest.approx(1_020_000.0)
    assert s["child"].prices.iloc[-1] == pytest.approx(102.0)


@pytest.mark.parametrize("weights", [(0.1, 0.9), (0.9, 0.1), (0.5, 0.0), (0.0, 0.5), (-0.1, -0.5)])
@pytest.mark.parametrize("structure", ["nested", "actions_first", "actions_last"])
def test_dividend_is_paid_on_shares_held_before_the_ex_date(structure, weights):
    # The price falls by the dividend on the ex date. That leaves the value of the portfolio
    # unchanged, however many shares it buys or sells that day.
    dates = pd.date_range("2024-06-03", periods=3)
    prices = pd.DataFrame({"a": [100.0, 100.0, 99.0]}, index=dates)
    targets = pd.DataFrame({"a": weights}, index=dates[[0, 2]])
    actions = bt.algos.CorporateActions(pd.DataFrame({"a": [1.0]}, index=dates[2:]), pd.DataFrame())
    trades = [bt.algos.WeighTarget(targets), bt.algos.Rebalance()]
    if structure == "nested":
        # The parent trades the shares of its child before the child's Algos run.
        child = bt.Strategy("a", [actions, bt.algos.RunOnce(), bt.algos.WeighSpecified(b=1.0), bt.algos.Rebalance()], ["b"])
        actions.dividends.columns = prices.columns = ["b"]
        strategy = bt.Strategy("parent", trades, [child])
    else:
        # Or keeps the stack running on the date without targets.
        trade = bt.algos.Or([bt.AlgoStack(*trades), bt.algos.RunAfterDate("2000-01-01")])
        strategy = bt.Strategy("flat", [actions, trade] if structure == "actions_first" else [trade, actions])
    backtest = bt.Backtest(strategy, prices, initial_capital=100_000, integer_positions=False, progress_bar=False)
    backtest.run()

    assert backtest.strategy.values.iloc[-1] == pytest.approx(100_000.0)


@pytest.mark.parametrize("separate_split", [False, True])
def test_dividend_uses_shares_after_same_date_split(separate_split):
    dates = pd.date_range("2024-06-03", periods=3)
    prices = pd.DataFrame({"a": [100.0, 49.0, 49.0]}, index=dates)
    dividends = pd.DataFrame({"a": [1.0]}, index=dates[1:2])
    splits = pd.DataFrame({"a": [2.0]}, index=dates[1:2])
    if separate_split:
        actions = [bt.algos.CorporateActions(dividends, pd.DataFrame()), bt.AlgoStack(bt.algos.CorporateActions(pd.DataFrame(), splits))]
    else:
        actions = [bt.algos.CorporateActions(dividends, splits)]
    weights = pd.DataFrame({"a": [1.0, 0.0]}, index=dates[:2])
    trade = bt.AlgoStack(bt.algos.WeighTarget(weights), bt.algos.Rebalance())
    strategy = bt.Strategy("s", [bt.algos.Or([trade, bt.algos.RunAfterDate("2000-01-01")]), *actions])
    backtest = bt.Backtest(strategy, prices, initial_capital=1000, progress_bar=False)
    backtest.run()

    # The first day's ten shares split into twenty and earn $1 each, even
    # though the strategy has sold them by the time the dividend is credited.
    assert backtest.positions.loc[dates, "a"].tolist() == [10, 0, 0]
    assert backtest.strategy.value == pytest.approx(1000)


def test_dividend_uses_overnight_shares_after_call_time_split():
    dates = pd.date_range("2024-06-03", periods=3)
    prices = pd.DataFrame({"a": [100.0, 49.0, 49.0]}, index=dates)
    dividends = pd.DataFrame({"a": [1.0]}, index=dates[1:2])
    splits = pd.DataFrame({"a": [2.0]}, index=dates[1:2])
    split = bt.algos.CorporateActions(pd.DataFrame(), splits)
    dividend = bt.algos.CorporateActions(dividends, pd.DataFrame())
    strategy = bt.Strategy("s", [bt.algos.Or([split]), dividend, bt.algos.RunOnce(), bt.algos.WeighSpecified(a=1.0), bt.algos.Rebalance()])
    backtest = bt.Backtest(strategy, prices, initial_capital=1000, progress_bar=False)
    backtest.run()

    assert backtest.positions.loc[dates, "a"].tolist() == [10, 20, 20]
    assert backtest.strategy.value == pytest.approx(1000)


class _StackWithoutInit(bt.AlgoStack):
    def __init__(self, *algos):
        self.algos = algos

    def __call__(self, target):
        return all(algo(target) for algo in self.algos)


class _SlottedStack(_StackWithoutInit):
    __slots__ = ("algos",)


class _ScheduledHookStack(bt.AlgoStack):
    def __init__(self):
        super().__init__()
        self.pending_hooks = []

    @property
    def _on_new_date(self):
        return self.pending_hooks.pop(0) if self.pending_hooks else self.hold

    def hold(self, target):
        pass

    def __call__(self, target):
        # After the opening trade, hold on day two and mark the split on day three.
        self.pending_hooks = [self.hold, super()._on_new_date]
        return super().__call__(target)


class _StackSkippingFirst(bt.AlgoStack):
    def __getattribute__(self, name):
        value = super().__getattribute__(name)
        return value[1:] if name == "algos" else value


@pytest.mark.parametrize("hidden", [False, True], ids=["removed", "custom-lookup"])
def test_inactive_split_action_does_not_change_holdings(hidden):
    dates = pd.bdate_range("2024-06-03", periods=4)
    prices = pd.DataFrame({"a": 10.0}, index=dates)
    splits = pd.DataFrame({"a": [2.0]}, index=dates[2:3])
    trades = (bt.algos.RunOnce(), bt.algos.WeighSpecified(a=1), bt.algos.Rebalance())
    action = bt.algos.CorporateActions(pd.DataFrame(), splits)
    strategy = bt.Strategy("s", [action, *trades])
    if hidden:
        strategy.stack = _StackSkippingFirst(action, *trades)
    else:
        strategy.stack.algos = trades
    backtest = bt.Backtest(strategy, prices, initial_capital=1_000, progress_bar=False)
    backtest.run()

    assert (backtest.strategy.values == 1_000).all()
    assert backtest.strategy["a"].position == 100


@pytest.mark.parametrize("membership", ["inserted", "subclass", "list", "array", "scheduled"])
def test_nested_split_action_precedes_valuation(membership):
    dates = pd.bdate_range("2024-06-03", periods=4)
    prices = pd.DataFrame({"a": [2.0, 2.0, 20.0, 20.0]}, index=dates)
    splits = pd.DataFrame({"a": [0.1]}, index=dates[2:3])
    action = bt.algos.CorporateActions(pd.DataFrame(), splits)
    stack_type = {"subclass": _SlottedStack, "scheduled": _ScheduledHookStack}.get(membership, bt.AlgoStack)
    actions = stack_type()
    strategy = bt.Strategy("s", [bt.algos.RunOnce(), bt.algos.WeighSpecified(a=-0.15), bt.algos.Rebalance(), actions])
    # RunOnce skips the nested stack on the split date, but the carried short must already be adjusted.
    actions.algos = {"list": [action], "array": np.array([action], dtype=object)}.get(membership, (action,))
    backtest = bt.Backtest(strategy, prices, initial_capital=1_000, integer_positions=False, progress_bar=False)
    backtest.run()

    assert not backtest.strategy.bankrupt
    assert (backtest.strategy.values == 1_000).all()
    assert backtest.strategy.capital == pytest.approx(1_150)
    assert backtest.strategy["a"].position == pytest.approx(-7.5)


class _TupleLikeType(type):
    # Equal types can have different iteration semantics.
    def __eq__(cls, other):
        return cls is other or other is tuple

    __hash__ = type.__hash__


class _PendingAlgos(metaclass=_TupleLikeType):
    def __init__(self, algos):
        self.remaining = iter(algos)

    def __iter__(self):
        # Even a fresh generator can drain the same queue of pending trades.
        yield from self.remaining


class _BatchStack(_StackWithoutInit):
    def __init__(self, *algos):
        self.batches = [algos]

    @property
    def algos(self):
        return self.batches.pop(0) if self.batches else ()


@pytest.mark.parametrize("stack", ["callable", "no_init", "pending", "batch"])
def test_new_date_hook_tolerates_a_replaced_stack(stack):
    dates = pd.date_range("2024-06-03", periods=3)
    algos = [bt.algos.RunOnce(), bt.algos.SelectAll(), bt.algos.WeighEqually(), bt.algos.Rebalance()]
    s = bt.Strategy("s")
    s.stack = (lambda target: all(algo(target) for algo in algos)) if stack == "callable" else _StackWithoutInit(*algos)
    if stack == "pending":
        s.stack.algos = _PendingAlgos(algos)
    elif stack == "batch":
        s.stack = _BatchStack(*algos)
    backtest = bt.Backtest(s, pd.DataFrame({"a": [10.0, 11.0, 12.0]}, index=dates), integer_positions=False, progress_bar=False)
    backtest.run()

    assert backtest.strategy.values.iloc[-1] == pytest.approx(1_200_000.0)


def test_turnover():
    dts = pd.date_range("2010-01-01", periods=5)
    data = pd.DataFrame(index=dts, columns=["a", "b"], data=100)

    data.loc[dts[1], "a"] = 105
    data.loc[dts[1], "b"] = 95

    data.loc[dts[2], "a"] = 110
    data.loc[dts[2], "b"] = 90

    data.loc[dts[3], "a"] = 115
    data.loc[dts[3], "b"] = 85

    s = bt.Strategy(
        "s", [bt.algos.SelectAll(), bt.algos.WeighEqually(), bt.algos.Rebalance()]
    )

    t = bt.Backtest(s, data, commissions=lambda x, y: 0, progress_bar=False)
    res = bt.run(t)

    t = res.backtests["s"]

    # these numbers were (tediously) calculated in excel
    assert np.allclose(t.turnover[dts[0]], 0.0 / 1000000)
    assert np.allclose(t.turnover[dts[1]], 24985.0 / 1000000)
    assert np.allclose(t.turnover[dts[2]], 24970.0 / 997490)
    assert np.allclose(t.turnover[dts[3]], 25160.0 / 992455)
    assert np.allclose(t.turnover[dts[4]], 76100.0 / 1015285)


@pytest.mark.parametrize(
    ("strategy_type", "initial_capital", "expected"),
    [(bt.Strategy, 1000.0, 0.0), (bt.Strategy, 0.0, np.nan), (bt.FixedIncomeStrategy, 1000.0, np.nan)],
)
def test_turnover_without_securities(strategy_type, initial_capital, expected):
    dates = pd.date_range("2024-01-02", periods=3, tz="America/New_York")
    prices = pd.DataFrame({"a": 100.0}, index=dates)
    backtest = bt.Backtest(strategy_type("cash", children=["a"]), prices, initial_capital=initial_capital)

    bt.run(backtest)

    assert not backtest.strategy.securities
    pd.testing.assert_series_equal(backtest.turnover, pd.Series(expected, index=backtest.dates))


@pytest.mark.parametrize("initial_capital", [0.0, 1_000_000.0])
@pytest.mark.parametrize(
    ("security_type", "quote"),
    [(bt.Security, 100.0), (bt.FixedIncomeSecurity, 0.8), (bt.FixedIncomeSecurity, 1.2)],
    ids=["market-value", "below-par", "above-par"],
)
def test_turnover_measures_fixed_income_strategies_on_notional(initial_capital, security_type, quote):
    dates = pd.date_range("2024-01-01", periods=3)
    prices = pd.DataFrame(quote, index=dates, columns=["a", "b"])
    weights = pd.DataFrame({"a": [1.0, 0.0], "b": [0.0, 1.0]}, index=dates[:2])
    strategy = bt.FixedIncomeStrategy(
        "fi",
        [bt.algos.WeighTarget("weights"), bt.algos.SetNotional("notional"), bt.algos.Rebalance()],
        children=[security_type("a", multiplier=2), security_type("b", multiplier=2)],
    )
    backtest = bt.Backtest(
        strategy,
        prices,
        initial_capital=initial_capital,
        integer_positions=False,
        progress_bar=False,
        additional_data={"weights": weights, "notional": pd.Series(2_000_000.0, index=dates)},
    )

    bt.run(backtest)

    # Capital is not used by a fixed income strategy: rotating its whole 2M book from a
    # to b is 100% turnover, whatever the initial capital.
    assert backtest.turnover.loc[dates].tolist() == pytest.approx([0.0, 1.0, 0.0])
    assert pd.isna(backtest.turnover.iloc[0])


@pytest.mark.parametrize("hedge_type", [bt.HedgeSecurity, bt.CouponPayingHedgeSecurity])
def test_fixed_income_turnover_counts_only_traded_book_notional(hedge_type):
    dates = pd.date_range("2024-01-01", periods=3)
    prices = pd.DataFrame({"a": [1.0, 0.5, 0.5], "b": 1.0, "hedge": 1.0}, index=dates)
    splits = pd.DataFrame({"a": [2.0]}, index=dates[1:2])
    fills = pd.DataFrame(
        {"quantity": [10.0, 10.0, -20.0, 10.0, -20.0, 10.0], "price": None},
        index=pd.MultiIndex.from_tuples(
            [(dates[0], "a"), (dates[0], "b"), (dates[1], "b"), (dates[1], "hedge"), (dates[2], "a"), (dates[2], "b")],
            names=["Date", "Security"],
        ),
    )
    strategy = bt.FixedIncomeStrategy(
        "fi",
        [bt.algos.CorporateActions(pd.DataFrame(), splits), bt.algos.ReplayTransactions("fills")],
        children=[bt.FixedIncomeSecurity("a"), bt.FixedIncomeSecurity("b"), hedge_type("hedge")],
    )
    backtest = bt.Backtest(strategy, prices, progress_bar=False, additional_data={"fills": fills, "coupons": pd.DataFrame({"hedge": 0.0}, index=dates)})
    backtest.run()

    assert backtest.strategy.notional_values.loc[dates].tolist() == [20.0, 30.0, 0.0]
    # On the split date the book only sells. Closing the long and short on the next date leaves zero book notional.
    assert backtest.turnover.loc[dates[:2]].tolist() == [0.0, 0.0]
    assert pd.isna(backtest.turnover.loc[dates[2]])


@pytest.mark.parametrize(
    ("weights", "expected"),
    [
        pytest.param({"a": 0.5, "b": 0.5}, 0.5, id="fully-invested"),
        pytest.param({"a": 0.25, "b": 0.25}, 0.5, id="cash-reserve"),
        pytest.param({"a": 2.0, "b": -1.0}, 5.0 / 9.0, id="leveraged-long-short"),
        pytest.param({"a": 0.2, "b": -0.1}, 5.0 / 9.0, id="scaled-long-short"),
    ],
)
def test_herfindahl_index_normalizes_gross_security_exposure(weights, expected):
    dates = pd.date_range("2024-01-01", periods=2)
    prices = pd.DataFrame(100.0, index=dates, columns=["a", "b"])
    strategy = bt.Strategy(
        "ordinary",
        [
            bt.algos.RunOnce(),
            bt.algos.WeighSpecified(**weights),
            bt.algos.Rebalance(),
        ],
    )
    backtest = bt.Backtest(
        strategy,
        prices,
        integer_positions=False,
        progress_bar=False,
    )

    bt.run(backtest)

    # Concentration depends on relative invested exposure, not cash or leverage scale.
    assert backtest.herfindahl_index.iloc[-1] == pytest.approx(expected)


@pytest.mark.parametrize("nested", [False, True])
def test_herfindahl_index_preserves_exposure_at_zero_nav(nested):
    dates = pd.date_range("2024-01-01", periods=2)
    prices = pd.DataFrame({"a": [100.0, 50.0], "b": [100.0, 150.0]}, index=dates)

    def make_strategy(name):
        return bt.Strategy(
            name,
            [bt.algos.RunOnDate(dates[0]), bt.algos.WeighSpecified(a=1.0, b=-1.0), bt.algos.Rebalance()],
        )

    if nested:
        strategy = bt.Strategy(
            "root",
            [bt.algos.RunOnce(), bt.algos.WeighSpecified(left=0.5, right=0.5), bt.algos.Rebalance()],
            children=[make_strategy("left"), make_strategy("right")],
        )
    else:
        strategy = make_strategy("root")
    backtest = bt.Backtest(strategy, prices, initial_capital=100.0, integer_positions=False, progress_bar=False)

    bt.run(backtest)

    # Cash offsets net security value, but the exposures are still 50 and -150.
    assert backtest.strategy.value == 0.0
    assert backtest.herfindahl_index.loc[dates[0]] == pytest.approx(0.5)
    assert backtest.herfindahl_index.loc[dates[1]] == pytest.approx(0.625)


def test_herfindahl_index_is_undefined_without_security_exposure():
    dates = pd.date_range("2024-01-01", periods=2)
    prices = pd.DataFrame(100.0, index=dates, columns=["a", "b"])
    strategy = bt.Strategy("cash_only")
    backtest = bt.Backtest(strategy, prices, progress_bar=False)

    bt.run(backtest)

    assert backtest.herfindahl_index.index.equals(backtest.strategy.values.index)
    assert backtest.herfindahl_index.isna().all()


def test_herfindahl_index_matches_fixed_income_gross_exposure():
    dates = pd.date_range("2024-01-01", periods=2)
    prices = pd.DataFrame(100.0, index=dates, columns=["a", "b"])
    weights = {"a": 2.0, "b": -1.0}
    ordinary = bt.Backtest(
        bt.Strategy(
            "ordinary",
            [
                bt.algos.RunOnce(),
                bt.algos.WeighSpecified(**weights),
                bt.algos.Rebalance(),
            ],
        ),
        prices,
        integer_positions=False,
        progress_bar=False,
    )
    fixed_income = bt.Backtest(
        bt.FixedIncomeStrategy(
            "fixed_income",
            [
                bt.algos.RunOnce(),
                bt.algos.WeighSpecified(**weights),
                bt.algos.SetNotional("notional"),
                bt.algos.Rebalance(),
            ],
        ),
        prices,
        initial_capital=0,
        integer_positions=False,
        progress_bar=False,
        additional_data={"notional": pd.Series(1_000_000.0, index=dates)},
    )

    bt.run(ordinary, fixed_income)

    # Equivalent signed exposures must agree across value- and notional-weighted strategies.
    assert ordinary.herfindahl_index.iloc[-1] == pytest.approx(5.0 / 9.0)
    assert ordinary.herfindahl_index.iloc[-1] == pytest.approx(
        fixed_income.herfindahl_index.iloc[-1]
    )


@pytest.mark.parametrize("commissions", [None, lambda q, p: 0.01 * abs(q)], ids=["no_fee", "fee"])
@pytest.mark.parametrize("integer_positions", [True, False])
def test_rebalance_closes_three_level_strategy_by_quantity(integer_positions, commissions):
    dates = pd.date_range("2024-01-01", periods=4)
    prices = pd.DataFrame({"a": [10.0, 10.0, 10.0, 11.0], "b": 10.0}, index=dates)
    leaf = bt.Strategy("leaf", [bt.algos.RunOnce(), bt.algos.SelectAll(), bt.algos.WeighSpecified(a=3 / 17, b=14 / 17), bt.algos.Rebalance()])
    mid = bt.Strategy("mid", [bt.algos.RunOnce(), bt.algos.SelectAll(), bt.algos.WeighEqually(), bt.algos.Rebalance()], [leaf])
    weights = pd.DataFrame({"mid": [1.0, 0.0]}, index=dates[[0, 2]])
    root = bt.Strategy("root", [bt.algos.WeighTarget(weights), bt.algos.Rebalance()], [mid])
    backtest = bt.Backtest(root, prices, initial_capital=170.0, commissions=commissions, integer_positions=integer_positions, progress_bar=False)

    # Closing "mid" must close the leaf holdings, not sell an extra share of "a".
    backtest.run()

    s = backtest.strategy
    held = s.positions.loc[dates[1]]
    fee_per_share = 0.0 if commissions is None else 0.01
    assert (s.positions.loc[dates[2] :] == 0.0).all().all()
    assert (s["mid"]["leaf"].values.loc[dates[2] :] == 0.0).all()
    assert s.values.loc[dates[2]] == pytest.approx(s.values.loc[dates[1]] - fee_per_share * held.abs().sum())
    assert s.values.loc[dates[3]] == s.values.loc[dates[2]]


def test_nested_capital_flow_is_neutral_in_result():
    dates = pd.date_range("2024-01-01", periods=3)
    prices = pd.DataFrame({"asset": [100.0, 100.0, 100.0]}, index=dates)

    def add_child_flow(target):
        target["sleeve"].adjust(100.0)
        return True

    flat = bt.Backtest(
        bt.Strategy(
            "flat",
            [bt.algos.RunOnce(), bt.algos.CapitalFlow(100.0)],
        ),
        prices,
        initial_capital=1000.0,
        progress_bar=False,
    )
    nested = bt.Backtest(
        bt.Strategy(
            "nested",
            [bt.algos.RunOnce(), add_child_flow],
            children=[bt.Strategy("sleeve")],
        ),
        prices,
        initial_capital=1000.0,
        progress_bar=False,
    )

    result = bt.run(flat, nested)

    # Equivalent deposits must produce the same value, flow history, and zero return.
    assert flat.strategy.value == nested.strategy.value == 1100.0
    pd.testing.assert_series_equal(nested.strategy.flows, flat.strategy.flows)
    pd.testing.assert_series_equal(
        result.prices["nested"],
        result.prices["flat"],
        check_names=False,
    )
    assert result.stats.loc["total_return", "nested"] == pytest.approx(0.0)


def test_withdrawing_dividend_preserves_return():
    dates = pd.date_range("2024-01-01", periods=3)
    prices = pd.DataFrame({"a": 100.0}, index=dates)
    dividends = pd.DataFrame({"a": [1.0]}, index=dates[1:2])
    strategy = bt.Strategy(
        "portfolio",
        [
            bt.algos.CorporateActions(dividends, pd.DataFrame()),
            bt.algos.RunOnce(),
            bt.algos.WeighSpecified(a=1.0),
            bt.algos.Rebalance(),
            bt.algos.run_always(bt.AlgoStack(bt.algos.RunOnDate(dates[1]), bt.algos.CapitalFlow(-10.0))),
        ],
    )
    backtest = bt.Backtest(strategy, prices, initial_capital=1000.0)
    backtest.run()

    np.testing.assert_allclose(backtest.strategy.values, 1000.0)
    np.testing.assert_allclose(backtest.strategy.flows, [1000.0, 0.0, -10.0, 0.0])
    np.testing.assert_allclose(backtest.strategy.prices, [100.0, 100.0, 101.0, 101.0])
    assert backtest.stats.total_return == pytest.approx(0.01)


@pytest.mark.parametrize("amount", [500.0, -500.0, -1000.0])
def test_capital_flow_after_price_move_is_return_neutral(amount):
    dates = pd.date_range("2024-01-01", periods=4)
    prices = pd.DataFrame({"asset": [100.0, 110.0, 110.0, 121.0]}, index=dates)
    strategy = bt.Strategy(
        "flow",
        [
            bt.algos.RunOnce(),
            bt.algos.SelectAll(),
            bt.algos.WeighEqually(),
            bt.algos.Rebalance(),
            bt.algos.run_always(bt.AlgoStack(bt.algos.RunOnDate(dates[1]), bt.algos.CapitalFlow(amount))),
        ],
    )
    backtest = bt.Backtest(strategy, prices, initial_capital=1000.0, integer_positions=False, progress_bar=False)
    backtest.run()

    s = backtest.strategy
    # Ten shares rise from 100 to 110 before the flow arrives: a 10% return.
    assert s.values.loc[dates[1]] == pytest.approx(1100.0 + amount)
    assert s.prices.loc[dates[1]] == pytest.approx(110.0)
    # The next move is earned on the value after the flow.
    assert s.prices.loc[dates[3]] == pytest.approx(110.0 * s.values.loc[dates[3]] / s.values.loc[dates[2]])


@pytest.mark.parametrize("deposit", [1000.0, 1e6, 1e9])
def test_capital_flow_into_emptied_strategy_keeps_price(deposit):
    dates = pd.date_range("2024-01-01", periods=5)
    prices = pd.DataFrame({"asset": [100.0, 110.0, 110.0, 110.0, 121.0]}, index=dates)

    def withdraw_then_deposit(target):
        if target.now == dates[1]:
            target.flatten()
            target.update(target.now)
            # A computed withdrawal can leave a rounding residue behind.
            target.adjust(-(target.value - 1e-12))
        elif target.now == dates[3]:
            target.adjust(deposit)
        return True

    strategy = bt.Strategy(
        "s",
        [withdraw_then_deposit, bt.algos.RunOnce(), bt.algos.SelectAll(), bt.algos.WeighEqually(), bt.algos.Rebalance()],
    )
    backtest = bt.Backtest(strategy, prices, initial_capital=1000.0, integer_positions=False, progress_bar=False)
    backtest.run()

    s = backtest.strategy
    assert s.values.loc[dates[2]] < 1e-11
    assert s.values.loc[dates[3]] == pytest.approx(deposit)
    # The 10% gain is kept, and cash neither gains nor loses on the deposit.
    assert s.prices.loc[dates[1] :].tolist() == pytest.approx([110.0] * 4)


def test_monthly_contributions_do_not_change_price_index():
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2020-01-01", "2022-12-30")
    prices = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0.0003, 0.012, (len(dates), 3)), axis=0)), index=dates, columns=["a", "b", "c"])

    def backtest(contribution):
        algos = [bt.algos.RunMonthly()]
        if contribution:
            algos.append(bt.algos.CapitalFlow(contribution))
        algos += [bt.algos.SelectAll(), bt.algos.WeighEqually(), bt.algos.Rebalance()]
        return bt.Backtest(bt.Strategy("s", algos), prices, initial_capital=10000.0, integer_positions=False, progress_bar=False)

    plain = backtest(0.0)
    contributing = backtest(1000.0)
    plain.run()
    contributing.run()

    # Contributions invested at the same weights scale the holdings, not the returns.
    assert contributing.strategy.values.iloc[-1] > plain.strategy.values.iloc[-1]
    pd.testing.assert_series_equal(contributing.strategy.prices, plain.strategy.prices, rtol=1e-12)


def test_can_disable_progress_bar_from_run():
    from contextlib import redirect_stderr
    from io import StringIO

    # Create an in-memory buffer
    output_capture = StringIO()

    data = pd.DataFrame(
        index=pd.date_range("2010-01-01", periods=5), columns=["a", "b"], data=100
    )
    s = bt.Strategy("test", [
        bt.algos.SelectAll(),
        bt.algos.WeighEqually(),
        bt.algos.Rebalance()
    ])

    b = bt.Backtest(s, data)

    # Redirect stderr to the buffer
    with redirect_stderr(output_capture):
        result = bt.run(b, progress_bar=False)

    # confirm that the output is empty
    assert output_capture.getvalue() is ""
    # confirm that we actually ran something
    assert  len(result.get_transactions()) > 0


@pytest.mark.parametrize("periods", [1, 5])
def test_progress_bar_finishes_after_trading(periods):
    completed_before_run = []

    def record_progress(target):
        completed_before_run.append(bar.return_value.update.call_count)
        return True

    data = pd.DataFrame(index=pd.date_range("2010-01-01", periods=periods), columns=["a"], data=100)
    b = bt.Backtest(bt.Strategy("test", [record_progress]), data, progress_bar=True)

    with mock.patch("pyprind.ProgBar") as bar:
        b.run()

    assert bar.call_args.args[0] == bar.return_value.update.call_count
    assert completed_before_run == list(range(periods))


@pytest.mark.parametrize("missing_position", [0, 2, 3])
@pytest.mark.parametrize("already_run", [False, True])
def test_benchmark_random_preserves_partial_missing_dates(missing_position, already_run):
    dates = pd.date_range("2020-01-01", periods=4)
    data = pd.DataFrame(
        {"a": [100.0, 150.0, 75.0, 100.0], "unused": 100.0},
        index=dates,
    )
    data.loc[dates[missing_position], "unused"] = np.nan

    # Both strategies select only a, so missing data for the unused asset cannot change returns.
    def make_strategy(name: str) -> bt.Strategy:
        return bt.Strategy(
            name,
            [
                bt.algos.RunOnce(),
                bt.algos.SelectThese(["a"]),
                bt.algos.WeighEqually(),
                bt.algos.Rebalance(),
            ],
        )

    backtest = bt.Backtest(make_strategy("original"), data, progress_bar=False)
    if already_run:
        backtest.run()
    original_data = backtest.data.copy(deep=True)
    result = bt.backtest.benchmark_random(backtest, make_strategy("random"), nsim=2)

    # Reconstructing a Backtest must replace only its synthetic row and preserve the real timeline.
    pd.testing.assert_frame_equal(backtest.data, original_data)
    expected_drawdown = 75.0 / 150.0 - 1.0
    assert result.stats.loc["max_drawdown", "original"] == pytest.approx(expected_drawdown)
    for name in ["random_0", "random_1"]:
        pd.testing.assert_frame_equal(result.backtests[name].data, original_data)
        assert result.stats.loc["max_drawdown", name] == pytest.approx(expected_drawdown)


def test_benchmark_random_preserves_all_missing_dates():
    dates = pd.date_range("2020-01-01", periods=5, tz="UTC")
    data = pd.DataFrame({"a": [np.nan, 100.0, np.nan, 110.0, np.nan]}, index=dates)
    # Stay in cash so an entirely missing real row does not require pricing a holding.
    backtest = bt.Backtest(bt.Strategy("original"), data, progress_bar=False)
    result = bt.backtest.benchmark_random(backtest, bt.Strategy("random"), nsim=2)

    for name in ["original", "random_0", "random_1"]:
        pd.testing.assert_frame_equal(result.backtests[name].data, backtest.data)
        pd.testing.assert_index_equal(result.backtests[name].dates[1:], dates)


def _make_benchmark_rebalance_strategy(name: str) -> bt.Strategy:
    return bt.Strategy(
        name,
        [
            bt.algos.RunOnce(),
            bt.algos.SelectAll(),
            bt.algos.WeighEqually(),
            bt.algos.Rebalance(),
        ],
    )


@pytest.mark.parametrize(
    "base_name, controls",
    [("random_0", ["random_1", "random_2"]), ("random_1", ["random_0", "random_2"])],
)
def test_benchmark_random_skips_the_base_name(base_name, controls):
    dates = pd.date_range("2020-01-01", periods=3)
    data = pd.DataFrame({"a": [100.0, 110.0, 120.0]}, index=dates)
    base = bt.Backtest(_make_benchmark_rebalance_strategy("original"), data, name=base_name)

    result = bt.backtest.benchmark_random(base, bt.Strategy("cash"), nsim=2)

    assert result.backtests[base_name] is base
    assert list(result.r_stats.columns) == controls
    assert result.b_stats["total_return"] == pytest.approx(0.2)
    assert list(result.r_stats.loc["total_return"]) == [0.0, 0.0]


def test_benchmark_random_reuses_template_without_renaming_it():
    class NamedStrategy(bt.Strategy):
        def use_integer_positions(self, integer_positions):
            # Backtest configures the copied tree before running the strategy.
            self.configured_name = self.name
            super().use_integer_positions(integer_positions)

    dates = pd.date_range("2020-01-01", periods=3)
    data = pd.DataFrame({"a": [100.0, 110.0, 120.0]}, index=dates)
    template = NamedStrategy("template", [bt.algos.RunOnce(), bt.algos.SelectAll(), bt.algos.WeighEqually(), bt.algos.Rebalance()])
    original = bt.Backtest(_make_benchmark_rebalance_strategy("original"), data, initial_capital=1000)
    bt.backtest.benchmark_random(original, template, nsim=2)
    reused = bt.Backtest(template, data, initial_capital=1000)
    result = bt.backtest.benchmark_random(reused, template, nsim=2)

    assert template.name == "template"
    assert list(result.backtests) == ["template", "random_0", "random_1"]
    for name, control in result.backtests.items():
        assert control.strategy.configured_name == control.strategy.name == name
        assert list(control.weights.columns) == [name, f"{name}>a"]
        assert control.strategy.value == 1200.0


def _make_random_benchmark_result(tz=None):
    dates = pd.date_range("2024-01-01", periods=4, tz=tz)
    backtests = []
    for name, prices in [
        ("benchmark", [100.0, 200.0, 100.0, 110.0]),
        ("random_a", [100.0, 50.0, 100.0, 120.0]),
        ("random_b", [100.0, 100.0, 120.0, 90.0]),
    ]:
        backtest = bt.Backtest(
            _make_benchmark_rebalance_strategy(name),
            pd.DataFrame({"a": prices}, index=dates),
            initial_capital=1000.0,
            integer_positions=False,
            progress_bar=False,
        )
        backtest.run()
        backtests.append(backtest)
    return dates, bt.backtest.RandomBenchmarkResult(*backtests)


def test_random_benchmark_result_preserves_empty_input_error():
    # Let GroupStats reject empty input before preparing any benchmark split.
    with pytest.raises(ValueError, match="No objects to concatenate"):
        bt.backtest.RandomBenchmarkResult()


@pytest.mark.parametrize("tz", [None, "UTC"])
def test_random_benchmark_statistics_follow_date_range(tz):
    from matplotlib import pyplot as plt

    plt.switch_backend("Agg")
    dates, result = _make_random_benchmark_result(tz)
    histories = [backtest.strategy.prices.copy(deep=True) for backtest in result.backtest_list]
    # Ten shares per strategy give these endpoint ratios, independent of ffn's calculations.
    for start, end, expected in [
        (dates[1], dates[-1], [-0.45, 1.4, -0.1]),
        (dates[0], dates[2], [0.0, 0.0, 0.2]),
        (dates[-1], dates[-1], [np.nan, np.nan, np.nan]),
        (None, None, [0.1, 0.2, -0.1]),
    ]:
        result.set_date_range(start=start, end=end)
        np.testing.assert_allclose(result.b_stats["total_return"], expected[0], atol=1e-15)
        np.testing.assert_allclose(
            result.r_stats.loc["total_return"].astype(float), expected[1:], atol=1e-15
        )
        pd.testing.assert_series_equal(result.b_stats, result.stats["benchmark"])
        pd.testing.assert_frame_equal(result.r_stats, result.stats[["random_a", "random_b"]])
        if start == dates[1]:
            # Check the actual comparison, not merely refreshed tables feeding a stale plot.
            try:
                figure, ax = plt.subplots()
                result.plot_histogram("total_return", ax=ax, bins=4)
                figure.canvas.draw()
                heights, edges = np.histogram([1.4, -0.1], bins=4, density=True)
                np.testing.assert_allclose(ax.lines[0].get_xdata(), [-0.45, -0.45])
                np.testing.assert_allclose([patch.get_height() for patch in ax.patches], heights)
                np.testing.assert_allclose([patch.get_x() for patch in ax.patches], edges[:-1])
            finally:
                plt.close("all")
    for backtest, history in zip(result.backtest_list, histories):
        pd.testing.assert_series_equal(backtest.strategy.prices, history)


@pytest.mark.parametrize("riskfree_kind", ["annual", "prices"])
def test_random_benchmark_statistics_follow_riskfree_rate(riskfree_kind):
    _, result = _make_random_benchmark_result()
    # Include the unchanged bootstrap-to-first-trade return of zero in each sample.
    returns = np.array(
        [[0.0, 1.0, -0.5, 0.1], [0.0, -0.5, 1.0, 0.2], [0.0, 0.0, 0.2, -0.25]]
    )
    if riskfree_kind == "annual":
        riskfree = 0.06
        excess = returns - ((1.06 ** (1.0 / 252)) - 1)
    else:
        riskfree = pd.Series([100.0, 100.1, 100.2, 100.3, 100.4], index=result.prices.index)
        excess = returns - np.array(
            [100.1 / 100 - 1, 100.2 / 100.1 - 1, 100.3 / 100.2 - 1, 100.4 / 100.3 - 1]
        )
    for rate, sample in [(riskfree, excess), (0.0, returns)]:
        result.set_riskfree_rate(rate)
        expected = sample.mean(axis=1) / sample.std(axis=1, ddof=1) * np.sqrt(252)
        np.testing.assert_allclose(result.b_stats["daily_sharpe"], expected[0])
        np.testing.assert_allclose(result.r_stats.loc["daily_sharpe"].astype(float), expected[1:])
        pd.testing.assert_series_equal(result.b_stats, result.stats["benchmark"])
        pd.testing.assert_frame_equal(result.r_stats, result.stats[["random_a", "random_b"]])


def test_benchmark_random_statistics_follow_analysis_updates():
    dates = pd.date_range("2024-01-01", periods=4)
    backtest = bt.Backtest(
        _make_benchmark_rebalance_strategy("original"),
        pd.DataFrame({"a": [100.0, 200.0, 100.0, 110.0]}, index=dates),
        initial_capital=1000.0,
        integer_positions=False,
        progress_bar=False,
    )
    result = bt.backtest.benchmark_random(backtest, _make_benchmark_rebalance_strategy("random"), nsim=2)
    result.set_date_range(start=dates[1])
    # The public wrapper renames controls; all three still hold the same ten shares.
    assert result.b_stats["total_return"] == pytest.approx(-0.45)
    np.testing.assert_allclose(result.r_stats.loc["total_return"].astype(float), [-0.45, -0.45])
    assert list(result.r_stats.columns) == ["random_0", "random_1"]
    result.set_riskfree_rate(0.06)
    assert result.b_stats["rf"] == 0.06
    np.testing.assert_allclose(result.r_stats.loc["rf"].astype(float), [0.06, 0.06])


@pytest.mark.parametrize("supplied_axes", [False, True])
@pytest.mark.parametrize(
    "samples, expected_kde",
    [
        ([0.1], False),
        ([0.1, 0.1], False),
        ([np.nan, 0.1], False),
        ([np.nan, 0.1, 0.1], False),
        ([0.1, 0.2], True),
        ([np.nan, 0.1, 0.2], True),
    ],
)
def test_random_benchmark_histogram_effective_sample(samples, expected_kde, supplied_axes):
    from matplotlib import pyplot as plt
    from matplotlib.colors import to_rgba
    from scipy.stats import gaussian_kde

    # Render without depending on a GUI toolkit being available on CI runners.
    plt.switch_backend("Agg")

    # Isolate the plotting owner with known statistics, independently of ffn's estimators.
    result = bt.backtest.RandomBenchmarkResult.__new__(bt.backtest.RandomBenchmarkResult)
    result.r_stats = pd.DataFrame([samples], index=["total_return"], dtype=float)
    result.b_stats = pd.Series({"total_return": 0.15})
    original_stats = result.r_stats.copy(deep=True)
    finite_samples = [value for value in samples if not np.isnan(value)]
    expected_heights, expected_edges = np.histogram(finite_samples, bins=4, density=True)

    try:
        kwargs = {}
        if supplied_axes:
            figure, (ax, neighbor) = plt.subplots(1, 2)
            (sentinel,) = neighbor.plot([0, 1], [2, 3])
            # The caller's subplot need not belong to pyplot's current figure.
            unrelated = plt.figure()
            kwargs["ax"] = ax
        figures_before = set(plt.get_fignums())
        assert result.plot_histogram("total_return", bins=4, title="Comparison", color="green", **kwargs) is None
        if supplied_axes:
            assert set(plt.get_fignums()) == figures_before
            assert ax.figure is figure
            assert not neighbor.patches
            assert list(neighbor.lines) == [sentinel]
            assert not unrelated.axes
        else:
            ax = plt.gca()
            assert len(set(plt.get_fignums()) - figures_before) == 1
        np.testing.assert_allclose(ax.figure.get_size_inches(), [15, 5])
        # Drawing the canvas catches failures that artist creation can defer.
        ax.figure.canvas.draw()
        assert ax.get_title() == "Comparison"
        np.testing.assert_allclose([patch.get_height() for patch in ax.patches], expected_heights)
        np.testing.assert_allclose([patch.get_x() for patch in ax.patches], expected_edges[:-1])
        np.testing.assert_allclose([patch.get_width() for patch in ax.patches], np.diff(expected_edges))
        assert all(patch.get_facecolor() == to_rgba("green") for patch in ax.patches)
        np.testing.assert_allclose(ax.lines[0].get_xdata(), [0.15, 0.15])
        assert ax.lines[0].get_color() == "r"
        assert len(ax.lines) == (2 if expected_kde else 1)
        if expected_kde:
            # Check the actual density curve, not just the presence of another line.
            line = ax.lines[1]
            np.testing.assert_allclose(line.get_ydata(), gaussian_kde(finite_samples)(line.get_xdata()))
        pd.testing.assert_frame_equal(result.r_stats, original_stats)
    finally:
        plt.close("all")


@pytest.mark.parametrize("grouped", [False, True])
def test_random_benchmark_histogram_completed_result_axes(grouped):
    from matplotlib import pyplot as plt

    plt.switch_backend("Agg")
    backtests = []
    for name, final_price in [("benchmark", 105.0), ("random_a", 103.0), ("random_b", 100.0)]:
        strategy = _make_benchmark_rebalance_strategy(name)
        data = pd.DataFrame({"a": [100.0, final_price]}, index=pd.date_range("2024-01-01", periods=2))
        backtest = bt.Backtest(strategy, data, initial_capital=1000.0, progress_bar=False)
        backtest.run()
        backtests.append(backtest)
    result = bt.backtest.RandomBenchmarkResult(*backtests)
    # Each portfolio buys ten shares at 100: returns are .05, .03 and zero.
    np.testing.assert_allclose(result.r_stats.loc["total_return"].astype(float), [0.03, 0.0], atol=1e-15)
    assert result.b_stats["total_return"] == pytest.approx(0.05)
    try:
        figure, ax = plt.subplots()
        unrelated = plt.figure()
        figures_before = set(plt.get_fignums())
        # pandas' grouped histogram already owns its supplied figure; do not
        # pass its ungrouped-only figure keyword down that separate branch.
        kwargs = {"by": ["one", "one"]} if grouped else {}
        assert result.plot_histogram("total_return", ax=ax, bins=4, **kwargs) is None
        figure.canvas.draw()
        assert set(plt.get_fignums()) == figures_before
        assert not unrelated.axes
        assert len(ax.patches) == 4
        assert ax.get_title() == "total_return histogram"
        np.testing.assert_allclose(ax.lines[0].get_xdata(), [0.05, 0.05])
        assert len(ax.lines) == 2
    finally:
        plt.close("all")


@pytest.mark.parametrize(
    "cumulative, orientation, end_prices, expected_bars",
    [
        (True, "vertical", [103.0, 112.0, 128.0], [1 / 3, 2 / 3, 1]),
        (-1, "vertical", [103.0, 112.0, 128.0], [1, 2 / 3, 1 / 3]),
        (True, "horizontal", [103.0, 112.0, 128.0], [1 / 3, 2 / 3, 1]),
        (-1, "horizontal", [103.0, 112.0, 128.0], [1, 2 / 3, 1 / 3]),
        (False, "vertical", [103.0, 112.0, 128.0], [20 / 3, 20 / 9, 5 / 3]),
        (False, "horizontal", [103.0, 112.0, 128.0], [20 / 3, 20 / 9, 5 / 3]),
        (False, "horizontal", [112.0, 112.0, 112.0], [0, 1 / 0.15, 0]),
        (True, "vertical", [112.0, 112.0, 112.0], [0, 1, 1]),
    ],
)
def test_random_benchmark_histogram_units(cumulative, orientation, end_prices, expected_bars):
    from matplotlib import pyplot as plt
    from scipy.stats import gaussian_kde

    plt.switch_backend("Agg")
    dates = pd.date_range("2024-01-01", periods=2)
    backtests = []
    for i, price in enumerate([118.0, *end_prices]):
        strategy = _make_benchmark_rebalance_strategy(f"portfolio_{i}")
        data = pd.DataFrame({"a": [100.0, price]}, index=dates)
        backtest = bt.Backtest(strategy, data, initial_capital=1000.0, progress_bar=False)
        backtest.run()
        backtests.append(backtest)
    result = bt.backtest.RandomBenchmarkResult(*backtests)
    # Ten shares bought at 100 produce the literal returns used by the bins.
    np.testing.assert_allclose(result.r_stats.loc["total_return"].astype(float), (np.array(end_prices) - 100) / 100)
    assert result.b_stats["total_return"] == pytest.approx(0.18)

    try:
        fig, (ax, neighbor) = plt.subplots(1, 2)
        neighbor.set_ylabel("Unrelated")
        unrelated = plt.figure()
        figures_before = set(plt.get_fignums())
        assert result.plot_histogram("total_return", ax=ax, bins=[0, 0.05, 0.2, 0.4], cumulative=cumulative, orientation=orientation) is None
        fig.canvas.draw()
        assert set(plt.get_fignums()) == figures_before
        assert not unrelated.axes
        assert neighbor.get_ylabel() == "Unrelated"
        assert not neighbor.lines and not neighbor.patches
        assert ax.get_title() == "total_return histogram"
        if orientation == "horizontal":
            bars = [patch.get_width() for patch in ax.patches]
            label = ax.get_xlabel()
            np.testing.assert_allclose(ax.lines[0].get_ydata(), [0.18, 0.18])
        else:
            bars = [patch.get_height() for patch in ax.patches]
            label = ax.get_ylabel()
            np.testing.assert_allclose(ax.lines[0].get_xdata(), [0.18, 0.18])
        np.testing.assert_allclose(bars, expected_bars)
        assert label == ("Cumulative probability" if cumulative else "Density")
        has_kde = not cumulative and len(set(end_prices)) > 1
        assert len(ax.lines) == (2 if has_kde else 1)
        if has_kde and orientation == "horizontal":
            # The curve's x values are densities at the returns on y. A
            # vertical overlay would also stretch the return axis to the KDE peak.
            density, returns = ax.lines[1].get_data()
            np.testing.assert_allclose(density, gaussian_kde([0.03, 0.12, 0.28])(returns))
            assert returns.min() < 0.03 and returns.max() > 0.28
            assert ax.get_ylim()[0] <= returns.min() and returns.max() <= ax.get_ylim()[1] < 1
            assert ax.get_xlim()[1] >= max(expected_bars)
            assert ax.get_ylabel() == ""
    finally:
        plt.close("all")


@pytest.mark.parametrize("cumulative", [False, True, -1])
@pytest.mark.parametrize("samples", [[], [np.nan, np.nan]])
def test_random_benchmark_histogram_preserves_empty_sample_error(samples, cumulative):
    from matplotlib import pyplot as plt

    # Render without depending on a GUI toolkit being available on CI runners.
    plt.switch_backend("Agg")

    result = bt.backtest.RandomBenchmarkResult.__new__(bt.backtest.RandomBenchmarkResult)
    result.r_stats = pd.DataFrame([samples], index=["total_return"], dtype=float)
    result.b_stats = pd.Series({"total_return": 0.15})
    try:
        # No observations is distinct from a constant sample; retain pandas' rejection.
        with pytest.raises(ValueError):
            result.plot_histogram("total_return", cumulative=cumulative)
    finally:
        plt.close("all")


@pytest.mark.parametrize("as_series", [False, True], ids=["dataframe", "series"])
def test_benchmark_random_preserves_additional_data(as_series: bool):
    dates = pd.date_range("2020-01-01", periods=3)
    data = pd.DataFrame({"a": 100.0}, index=dates)
    signal = pd.Series([1.0, 2.0, 3.0], index=dates, name="signal")
    if not as_series:
        signal = signal.to_frame()
    original_signal = signal.copy(deep=True)

    # Exercise the public named-data lookup from both supported container paths.
    def record_signal(target: bt.Strategy) -> bool:
        target.get_data("signal")
        target.perm["signal_loaded"] = True
        return True

    backtest = bt.Backtest(
        bt.Strategy("original", [record_signal]),
        data,
        additional_data={"signal": signal},
        progress_bar=False,
    )
    result = bt.backtest.benchmark_random(backtest, bt.Strategy("random", [record_signal]), nsim=1)

    # The reconstructed control must expose the named value without mutating caller data.
    random_backtest = result.backtests["random_0"]
    assert random_backtest.strategy.perm["signal_loaded"] is True
    assert signal.equals(original_signal)


@pytest.mark.parametrize("fee", [0.0, 10.0])
def test_benchmark_random_preserves_legacy_configuration(fee):
    dates = pd.date_range("2020-01-01", periods=3)
    data = pd.DataFrame({"a": 100.0}, index=dates)

    backtest = bt.Backtest(
        _make_benchmark_rebalance_strategy("original"),
        data,
        initial_capital=1_000.0,
        commissions=None if fee == 0.0 else lambda quantity, price: fee,
        integer_positions=False,
        progress_bar=False,
    )
    random_strategy = _make_benchmark_rebalance_strategy("random")
    random_strategy.set_commissions(lambda quantity, price: 25.0)
    result = bt.backtest.benchmark_random(backtest, random_strategy, nsim=1)
    random_backtest = result.backtests["random_0"]

    # A full allocation at 100 pays the original fee, not the random template's fee.
    assert random_backtest.initial_capital == 1_000.0
    assert random_backtest.strategy.integer_positions is False
    assert random_backtest.strategy["a"].position == pytest.approx((1000.0 - fee) / 100.0)
    assert random_backtest.strategy.fees.sum() == pytest.approx(fee)
    assert random_backtest.strategy.value == pytest.approx(1000.0 - fee)
    assert random_strategy.commission_fn(1, 100) == 25.0
    if fee == 0.0:
        assert random_backtest.strategy.commission_fn.__self__ is random_backtest.strategy


@pytest.mark.parametrize("as_series", [False, True], ids=["dataframe", "series"])
def test_benchmark_random_isolates_additional_data(as_series):
    dates = pd.date_range("2020-01-01", periods=3)
    data = pd.DataFrame({"a": 100.0}, index=dates)
    signal = pd.Series(0.0, index=dates, name="signal")
    if not as_series:
        signal = signal.to_frame()
    backtest = bt.Backtest(
        bt.Strategy("original"), data, additional_data={"signal": signal, "state": {"count": 0}}
    )
    original_signal = backtest.additional_data["signal"].copy(deep=True)

    def update_inputs(target):
        target.get_data("signal").loc[target.now] += 1.0
        target.get_data("state")["count"] += 1
        return True

    result = bt.backtest.benchmark_random(backtest, bt.Strategy("random", [update_inputs]), nsim=2)

    assert backtest.additional_data["signal"].equals(original_signal)
    assert backtest.additional_data["state"]["count"] == 0
    for name in ["random_0", "random_1"]:
        control = result.backtests[name]
        assert (control.additional_data["signal"].loc[dates].to_numpy() == 1.0).all()
        assert control.additional_data["state"]["count"] == len(dates)


def test_benchmark_random_preserves_cost_model_configuration():
    dates = pd.date_range("2020-01-01", periods=3)
    data = pd.DataFrame({"a": 100.0}, index=dates)
    volume = pd.DataFrame({"a": 1_000.0}, index=dates)
    volatility = pd.DataFrame({"a": 0.2}, index=dates)
    original_volume = volume.copy(deep=True)
    original_volatility = volatility.copy(deep=True)
    alpha, beta, epsilon = 2.0, 3.0, 0.01
    cost_model = bt.AlmgrenChrissCostModel(alpha=alpha, beta=beta, epsilon=epsilon)

    backtest = bt.Backtest(
        _make_benchmark_rebalance_strategy("original"),
        data,
        initial_capital=1_000.0,
        commissions=cost_model,
        integer_positions=False,
        volume=volume,
        volatility=volatility,
        progress_bar=False,
    )
    result = bt.backtest.benchmark_random(backtest, _make_benchmark_rebalance_strategy("random"), nsim=1)
    random_backtest = result.backtests["random_0"]

    # Solve capital = price * quantity + documented Almgren-Chriss cost independently.
    price = 100.0
    impact = (0.5 * alpha + beta) * 0.2 * price / 1_000.0
    linear = price * (1.0 + epsilon)
    expected_position = 2_000.0 / (linear + np.sqrt(linear**2 + 4.0 * impact * 1_000.0))
    expected_fee = 1_000.0 - price * expected_position

    # Both impact inputs and their downstream numerical effects must match the source Backtest.
    assert random_backtest.initial_capital == 1_000.0
    assert random_backtest.strategy.integer_positions is False
    assert isinstance(random_backtest.cost_model, bt.AlmgrenChrissCostModel)
    assert random_backtest.strategy["a"].position == pytest.approx(expected_position)
    assert random_backtest.strategy.fees.sum() == pytest.approx(expected_fee)
    assert random_backtest.strategy.value == pytest.approx(1_000.0 - expected_fee)
    pd.testing.assert_frame_equal(volume, original_volume)
    pd.testing.assert_frame_equal(volatility, original_volatility)


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("lazy", [False, True])
def test_backtest_weight_reports_stay_current_during_run(nested, lazy):
    dates = pd.date_range("2020-01-01", periods=3)
    data = pd.DataFrame({"a": [100.0, 120.0, 80.0]}, index=dates)
    holder = {}
    observations = []

    class Observe(bt.Algo):
        def __init__(self, phase):
            super().__init__()
            self.phase = phase

        def __call__(self, target):
            backtest = holder["backtest"]
            # Paper sleeves run separately; only the real portfolio is being observed.
            if target.root is not backtest.strategy:
                return True
            observations.append(
                (target.name, self.phase, target.now, backtest.weights, backtest.security_weights)
            )
            return True

    def make_backtest(observe):
        def trading_algos():
            algos = [
                bt.algos.RunOnce(),
                bt.algos.SelectAll(),
                bt.algos.WeighEqually(),
                bt.algos.Rebalance(),
            ]
            if observe:
                algos = [Observe("before"), *algos, bt.algos.run_always(Observe("after"))]
            return algos

        children = ["a"] if lazy else [bt.Security("a")]
        if nested:
            children = [bt.Strategy("sleeve", trading_algos(), children=children)]
        algos = trading_algos()
        return bt.Backtest(bt.Strategy("root", algos, children=children), data, initial_capital=1000.0)

    observed = make_backtest(True)
    holder["backtest"] = observed
    result = bt.run(observed)
    control = make_backtest(False)
    bt.run(control)

    # Observing reports must not change trades: 1000 / 100 buys ten shares.
    pd.testing.assert_frame_equal(observed.positions, control.positions)
    pd.testing.assert_series_equal(observed.strategy.values, control.strategy.values)
    np.testing.assert_allclose(observed.strategy.values, [1000.0, 1000.0, 1200.0, 800.0])
    assert observed.strategy.securities[0].position == 10.0
    assert len(observations) == (12 if nested else 6)
    for owner, phase, date, weights, security_weights in observations:
        expected_dates = observed.dates[:observed.dates.get_loc(date) + 1]
        pd.testing.assert_index_equal(weights.index, expected_dates)
        pd.testing.assert_index_equal(security_weights.index, expected_dates)
        # A parent's stack finishes before its children trade. On the first date,
        # only the leaf owner's post-rebalance read has exposure: 10*p / (10*p) = 1.
        before_first_trade = date == dates[0] and (phase == "before" or (nested and owner == "root"))
        expected_weight = 0.0 if before_first_trade else 1.0
        component = "root>sleeve>a" if nested else "root>a"
        if component in weights:
            assert weights.loc[date, component] == pytest.approx(expected_weight)
        else:
            assert expected_weight == 0.0
        if "a" in security_weights:
            assert security_weights.loc[date, "a"] == pytest.approx(expected_weight)
        else:
            assert expected_weight == 0.0

    pd.testing.assert_frame_equal(observed.weights, control.weights)
    pd.testing.assert_frame_equal(observed.security_weights, control.security_weights)
    pd.testing.assert_frame_equal(result.get_weights(), control.weights)
    pd.testing.assert_frame_equal(result.get_security_weights(), control.security_weights)
    # Completed reports still reuse the same cached objects through Result delegation.
    assert result.get_weights() is observed.weights
    assert result.get_security_weights() is observed.security_weights


def test_Results_helper_functions():

    names = ["foo", "bar"]
    dates = pd.date_range(
        start="2017-01-01", end="2017-12-31", freq=pd.tseries.offsets.BDay()
    )
    n = len(dates)
    rdf = pd.DataFrame(np.zeros((n, len(names))), index=dates, columns=names)

    np.random.seed(1)
    rdf[names[0]] = np.random.normal(loc=0.1 / n, scale=0.2 / np.sqrt(n), size=n)
    rdf[names[1]] = np.random.normal(loc=0.04 / n, scale=0.05 / np.sqrt(n), size=n)

    pdf = 100 * np.cumprod(1 + rdf)

    # algo to fire on the beginning of every month and to run on the first date
    runDailyAlgo = bt.algos.RunDaily(run_on_first_date=True)

    # algo to set the weights
    #  it will only run when runMonthlyAlgo returns true
    #  which only happens on the first of every month
    weights = pd.Series([0.6, 0.4], index=rdf.columns)
    weighSpecifiedAlgo = bt.algos.WeighSpecified(**weights)

    # algo to rebalance the current weights to weights set by weighSpecified
    #  will only run when weighSpecifiedAlgo returns true
    #  which happens every time it runs
    rebalAlgo = bt.algos.Rebalance()

    # a strategy that rebalances monthly to specified weights
    strat = bt.Strategy("static", [runDailyAlgo, weighSpecifiedAlgo, rebalAlgo])

    backtest = bt.Backtest(strat, pdf, integer_positions=False, progress_bar=False)

    res = bt.run(backtest)

    assert type(res.get_security_weights()) is pd.DataFrame

    assert type(res.get_transactions()) is pd.DataFrame

    assert type(res.get_weights()) is pd.DataFrame


def test_get_monthly_max_drawdown():
    dates = pd.to_datetime(["2020-01-31", "2020-02-14", "2020-02-28", "2020-03-15"])
    data = pd.DataFrame({"asset": [100.0, 50.0, 90.0, 80.0]}, index=dates)
    strategy = bt.Strategy(
        "strategy",
        [bt.algos.RunOnce(), bt.algos.SelectAll(), bt.algos.WeighEqually(), bt.algos.Rebalance()],
    )
    second_data = pd.DataFrame({"asset": [100.0, 90.0, 110.0, 99.0]}, index=dates)
    second_strategy = bt.Strategy(
        "second",
        [bt.algos.RunOnce(), bt.algos.SelectAll(), bt.algos.WeighEqually(), bt.algos.Rebalance()],
    )

    result = bt.run(
        bt.Backtest(strategy, data, progress_bar=False),
        bt.Backtest(second_strategy, second_data, progress_bar=False),
    )

    assert result["strategy"].max_drawdown == pytest.approx(-0.5)
    pd.testing.assert_series_equal(
        result.get_monthly_max_drawdown(),
        pd.Series({"strategy": -0.2, "second": -0.1}, name="monthly_max_drawdown"),
    )


def test_Results_helper_functions_fi():

    names = ["foo", "bar"]
    dates = pd.date_range(
        start="2017-01-01", end="2017-12-31", freq=pd.tseries.offsets.BDay()
    )
    n = len(dates)
    rdf = pd.DataFrame(np.zeros((n, len(names))), index=dates, columns=names)

    np.random.seed(1)
    rdf[names[0]] = np.random.normal(loc=0.1 / n, scale=0.2 / np.sqrt(n), size=n)
    rdf[names[1]] = np.random.normal(loc=0.04 / n, scale=0.05 / np.sqrt(n), size=n)

    pdf = 100 * np.cumprod(1 + rdf)
    notional = pd.Series(1e6, index=pdf.index)

    # algo to fire on the beginning of every month and to run on the first date
    runDailyAlgo = bt.algos.RunDaily(run_on_first_date=True)

    # algo to select all securities
    selectAll = bt.algos.SelectAll()

    # algo to set the weights
    #  it will only run when runMonthlyAlgo returns true
    #  which only happens on the first of every month
    weighRandomly = bt.algos.WeighRandomly()

    # algo to set the notional of the fixed income strategy
    setNotional = bt.algos.SetNotional("notional")

    # algo to rebalance the current weights to weights set by weighSpecified
    #  will only run when weighSpecifiedAlgo returns true
    #  which happens every time it runs
    rebalAlgo = bt.algos.Rebalance()

    # a strategy that rebalances monthly to specified weights
    strat = bt.FixedIncomeStrategy(
        "random", [runDailyAlgo, selectAll, weighRandomly, setNotional, rebalAlgo]
    )

    backtest = bt.Backtest(
        strat,
        pdf,
        initial_capital=0,
        integer_positions=False,
        progress_bar=False,
        additional_data={"mydata": pdf, "notional": notional},
    )
    bidoffer = 1.0
    backtest2 = bt.Backtest(
        strat,
        pdf,
        initial_capital=0,
        integer_positions=False,
        progress_bar=False,
        additional_data={
            "mydata": pdf,
            "notional": notional,
            "bidoffer": pd.DataFrame(bidoffer, pdf.index, pdf.columns),
        },
    )
    random.seed(1234)
    res = bt.run(backtest)
    random.seed(1234)
    res2 = bt.run(backtest2)

    assert type(res.get_security_weights()) is pd.DataFrame

    assert type(res.get_transactions()) is pd.DataFrame
    assert len(res.get_transactions()) > 0

    assert type(res.get_weights()) is pd.DataFrame

    # Make sure the insertion of the first row applies to additional data as well
    assert backtest.data.index.equals(backtest.additional_data["mydata"].index)

    # Check that bid/offer is accounted for
    transactions = res.get_transactions()
    transactions["price"] = transactions["price"] + 0.5 * bidoffer
    assert (
        res2.get_transactions().price - res2.get_transactions().price
    ).abs().sum() == 0


def test_cash_only_backtest_has_an_empty_transaction_report():
    dates = pd.date_range("2024-01-02", periods=4, tz="America/New_York")
    tickers = pd.CategoricalIndex(["asset"], categories=["asset", "unused"])
    prices = pd.DataFrame(100.0, index=dates, columns=tickers)
    strategy = bt.Strategy("cash", [bt.algos.RunAfterDays(20), bt.algos.SelectAll(), bt.algos.WeighEqually(), bt.algos.Rebalance()])
    backtest = bt.Backtest(strategy, prices, initial_capital=1000)

    result = bt.run(backtest)
    report = result.get_transactions()

    assert report.empty
    assert list(report.index.names) == ["Date", "Security"]
    assert report.index.get_level_values("Date").equals(dates[:0])
    assert report.index.get_level_values("Security").value_counts().empty
    assert list(report.columns) == ["price", "quantity"]
    assert report.dtypes.tolist() == [np.dtype(float), np.dtype(float)]
    assert not backtest.strategy.securities
    assert backtest.strategy.value == 1000


@pytest.mark.filterwarnings("error:A value is (being|trying to be) set on a copy of a DataFrame or Series through chained assignment")
def test_nested_backtest_sets_up_child_quotes_without_chained_assignment():
    dates = pd.date_range("2026-01-01", periods=2)
    prices = pd.DataFrame({"a": [100.0, 110.0], "b": [50.0, 60.0], "direct": [25.0, 30.0]}, index=dates)
    original = prices.copy(deep=True)

    def sleeve(name, ticker):
        return bt.Strategy(name, [bt.algos.RunOnce(), bt.algos.SelectAll(), bt.algos.WeighEqually(), bt.algos.Rebalance()], children=[ticker])

    stack = [bt.algos.RunOnce(), bt.algos.SelectAll(), bt.algos.WeighEqually(), bt.algos.Rebalance()]
    root = bt.Strategy("root", stack, children=[sleeve("left", "a"), "direct", sleeve("right", "b")])
    backtest = bt.Backtest(root, prices, initial_capital=1200.0, progress_bar=False)
    backtest.run()

    root = backtest.strategy
    assert list(root.universe.columns) == ["direct", "left", "right"]
    assert root["left"]["a"].position == 4.0
    assert root["right"]["b"].position == 8.0
    assert root["direct"].position == 16.0
    assert root.capital == 0.0
    assert root.value == 1400.0
    pd.testing.assert_frame_equal(prices, original)


def test_nested_strategy_backtest_handles_initial_paper_trade_value():
    names = ["foo", "bar", "rf"]
    dates = pd.date_range("2017-01-01", "2017-12-31", freq=pd.tseries.offsets.BDay())
    n = len(dates)
    returns = pd.DataFrame(np.zeros((n, len(names))), index=dates, columns=names)

    np.random.seed(1)
    returns["foo"] = np.random.normal(loc=0.1 / n, scale=0.2 / np.sqrt(n), size=n)
    returns["bar"] = np.random.normal(loc=0.04 / n, scale=0.05 / np.sqrt(n), size=n)
    returns["rf"] = 0.0

    prices = 100 * np.cumprod(1 + returns)

    weights = pd.Series([0.6, 0.2, 0.1], index=returns.columns)
    leaf = bt.Strategy(
        "leaf",
        [
            bt.algos.RunMonthly(run_on_first_date=True),
            bt.algos.WeighSpecified(**weights),
            bt.algos.Rebalance(),
        ],
    )
    middle = bt.Strategy(
        "middle",
        [
            bt.algos.RunMonthly(run_on_first_date=True),
            bt.algos.SelectAll(),
            bt.algos.WeighEqually(),
            bt.algos.Rebalance(),
        ],
        children=[leaf, "foo"],
    )
    root = bt.Strategy(
        "root",
        [
            bt.algos.RunMonthly(run_on_first_date=True),
            bt.algos.SelectAll(),
            bt.algos.WeighEqually(),
            bt.algos.Rebalance(),
        ],
        children=[middle, "bar"],
    )

    backtest = bt.Backtest(root, prices, integer_positions=False, progress_bar=False)

    result = bt.run(backtest)

    assert isinstance(result.prices, pd.DataFrame)
    assert np.isfinite(result.prices["root"]).all()
    assert result.prices["root"].iloc[0] == 100


@pytest.mark.parametrize(
    ("invalid_price", "multiplier", "message"),
    [
        pytest.param(np.inf, 1.0, "Price is infinite", id="infinite-price"),
        pytest.param(np.finfo(float).max, 2.0, "non-finite value", id="derived-overflow"),
    ],
)
def test_backtest_rejects_nonfinite_value_before_result_construction(
    invalid_price,
    multiplier,
    message,
):
    dates = pd.date_range("2026-01-01", periods=3)
    prices = pd.DataFrame({"asset": [100.0, invalid_price, 110.0]}, index=dates)
    strategy = bt.Strategy(
        "strategy",
        [
            bt.algos.RunOnce(),
            bt.algos.SelectAll(),
            bt.algos.WeighEqually(),
            bt.algos.Rebalance(),
        ],
        children=[bt.Security("asset", multiplier=multiplier)],
    )
    backtest = bt.Backtest(
        strategy,
        prices,
        integer_positions=False,
        progress_bar=False,
    )

    # Rejection must precede invalid portfolio arithmetic and result construction.
    with pytest.raises(ValueError, match=message), np.errstate(all="raise"):
        backtest.run()

    assert backtest.strategy["asset"].now == dates[0]
    assert np.isfinite(backtest.strategy["asset"]._value)
    assert backtest._stat_prices is None
    assert backtest.stats == {}


@pytest.mark.parametrize(
    ("position_values", "expected_start", "duplicate_dates"),
    [
        pytest.param(([0, 0, 1, 1], [0, 1, 1, 1]), 0, False, id="initial"),
        pytest.param(([0, 0, 0, 1], [0, 0, 1, 1]), 1, False, id="delayed"),
        pytest.param(([0, 0, 0, 0], [0, 0, 0, 0]), 0, False, id="absent"),
        pytest.param(([0, 1, 1, 1], [0, 0, 1, 1]), 0, True, id="duplicate-date"),
    ],
)
def test_compute_stat_prices_preserves_first_transaction_window(
    position_values,
    expected_start,
    duplicate_dates,
):
    dates = (
        pd.DatetimeIndex(["2025-12-31", "2026-01-01", "2026-01-01", "2026-01-02"])
        if duplicate_dates
        else pd.date_range("2026-01-01", periods=4)
    )
    prices = pd.Series(np.arange(len(dates), dtype=float) + 100.0, index=dates)
    securities = [mock.Mock(positions=pd.Series(values, index=dates)) for values in position_values]
    backtest = mock.Mock(strategy=mock.Mock(prices=prices, securities=securities))

    actual = bt.Backtest._compute_stat_prices(backtest)

    pd.testing.assert_series_equal(actual, prices.iloc[expected_start:])


def test_compute_stat_prices_stops_at_first_tradable_date():
    dates = pd.date_range("2026-01-01", periods=4)
    prices = pd.Series(np.arange(len(dates), dtype=float) + 100.0, index=dates)
    initial = mock.Mock(positions=pd.Series([0, 1, 1, 1], index=dates))
    unvisited = mock.Mock()
    unvisited_positions = mock.PropertyMock(side_effect=AssertionError("scanned past lower bound"))
    type(unvisited).positions = unvisited_positions
    backtest = mock.Mock(strategy=mock.Mock(prices=prices, securities=[initial, unvisited]))

    # Trading cannot precede the first date after the bootstrap row.
    actual = bt.Backtest._compute_stat_prices(backtest)

    pd.testing.assert_series_equal(actual, prices)
    unvisited_positions.assert_not_called()


def test_run_after_date_stats_include_first_transaction():
    dates = pd.date_range("2000-01-01", "2002-12-31", freq=pd.tseries.offsets.BDay())
    prices = pd.DataFrame(index=dates, data={"a": 100.0})
    prices.loc[dates[260]:, "a"] = np.linspace(100, 150, len(dates[260:]))

    strategy = bt.Strategy(
        "delayed",
        [
            bt.algos.RunAfterDate("2001-01-01"),
            bt.algos.SelectAll(),
            bt.algos.WeighEqually(),
            bt.algos.Rebalance(),
        ],
    )

    result = bt.run(
        bt.Backtest(
            strategy,
            prices,
            commissions=lambda q, p: 100.0,
            progress_bar=False,
        )
    )

    first_transaction_date = result.get_transactions().index.get_level_values(0)[0]
    first_transaction_position = result.backtests["delayed"].strategy.prices.index.get_loc(first_transaction_date)
    stats_start = result.backtests["delayed"].strategy.prices.index[first_transaction_position - 1]
    assert result.stats["delayed"].start == stats_start
    assert result.prices.index[0] == stats_start
    assert result.prices.loc[first_transaction_date, "delayed"] < result.prices.loc[stats_start, "delayed"]


def test_30_min_data():
    names = ["foo"]
    dates = pd.date_range(start="2017-01-01", end="2017-12-31", freq="30min")
    n = len(dates)
    rdf = pd.DataFrame(np.zeros((n, len(names))), index=dates, columns=names)

    np.random.seed(1)
    rdf[names[0]] = np.random.normal(loc=0.1 / n, scale=0.2 / np.sqrt(n), size=n)

    pdf = 100 * np.cumprod(1 + rdf)

    sma50 = pdf.rolling(50).mean()
    sma200 = pdf.rolling(200).mean()

    tw = sma200.copy()
    tw[sma50 > sma200] = 1.0
    tw[sma50 <= sma200] = -1.0
    tw[sma200.isnull()] = 0.0

    ma_cross = bt.Strategy("ma_cross", [bt.algos.WeighTarget(tw), bt.algos.Rebalance()])
    t = bt.Backtest(ma_cross, pdf, progress_bar=False)
    res = bt.run(t)

    wait = 1


def test_RenomalizedFixedIncomeResult():
    dts = pd.date_range("2010-01-01", periods=5)
    data = pd.DataFrame(index=dts, columns=["a"], data=1.0)
    data.loc[dts[0], "a"] = 0.99
    data.loc[dts[1], "a"] = 1.01
    data.loc[dts[2], "a"] = 0.99
    data.loc[dts[3], "a"] = 1.01
    data.loc[dts[4], "a"] = 0.99

    weights = pd.DataFrame(index=dts, columns=["a"], data=1.0)
    weights.loc[dts[0], "a"] = 1.0
    weights.loc[dts[1], "a"] = 2.0
    weights.loc[dts[2], "a"] = 1.0
    weights.loc[dts[3], "a"] = 2.0
    weights.loc[dts[4], "a"] = 1.0

    coupons = pd.DataFrame(index=dts, columns=["a"], data=0.0)

    algos = [
        bt.algos.SelectAll(),
        bt.algos.WeighTarget(weights),
        bt.algos.SetNotional("notional"),
        bt.algos.Rebalance(),
    ]
    children = [bt.CouponPayingSecurity("a")]

    s = bt.FixedIncomeStrategy("s", algos, children=children)

    t = bt.Backtest(
        s,
        data,
        initial_capital=0,
        additional_data={"notional": pd.Series(1e6, dts), "coupons": coupons},
        progress_bar=False,
    )
    res = bt.run(t)

    t = res.backtests["s"]

    # Due to the relationship between the time varying notional and the prices,
    # the strategy has lost money, but price == 100, so "total return" is zero
    assert t.strategy.value < 0.0
    assert t.strategy.price == pytest.approx(100.0)
    assert res.stats["s"].total_return == 0

    # Renormalizing results to a constant size "fixes" this
    norm_res = bt.backtest.RenormalizedFixedIncomeResult(1e6, *res.backtest_list)
    assert norm_res.stats["s"].total_return == pytest.approx(t.strategy.value / 1e6, 16)

    # Check that using the lagged notional value series leads to the same results
    # as the original calculation. This proves that we can re-derive the price
    # series from the other data available on the strategy
    notl_values = t.strategy.notional_values.shift(1)
    notl_values[dts[0]] = 1e6  # The notional value *before* any trades are put on
    norm_res = bt.backtest.RenormalizedFixedIncomeResult(
        notl_values, *res.backtest_list
    )

    assert norm_res.stats["s"].total_return == res.stats["s"].total_return
    assert norm_res.prices.equals(res.prices)

    # A missing interior denominator must not let ffn silently shorten the history.
    with pytest.raises(ValueError, match="finite, non-zero"):
        bt.backtest.RenormalizedFixedIncomeResult(
            notl_values.drop(dts[2]), *res.backtest_list
        )


def _fixed_income_result_backtest(name="s", stat_index=None):
    """Build a result-only backtest with independently specified additive P&L."""
    dates = pd.date_range("2026-01-01", periods=5)
    strategy = mock.Mock()
    strategy.name = name
    strategy.fixed_income = True
    strategy.values = pd.Series([0.0, 0.0, 100.0, 300.0, 600.0], index=dates)
    strategy.flows = pd.Series(0.0, index=dates)

    backtest = mock.Mock()
    backtest.name = name
    backtest.strategy = strategy
    backtest._stat_prices = (
        None if stat_index is None else pd.Series(100.0, index=stat_index)
    )
    return backtest


@pytest.mark.parametrize(
    "invalid_value",
    [
        pytest.param(None, id="missing"),
        pytest.param(0.0, id="zero"),
        pytest.param(np.nan, id="nan"),
        pytest.param(np.inf, id="positive-infinity"),
        pytest.param(-np.inf, id="negative-infinity"),
    ],
)
def test_renormalized_fixed_income_result_rejects_invalid_denominators(
    invalid_value,
):
    backtest = _fixed_income_result_backtest()
    dates = backtest.strategy.values.index
    normalizer = pd.Series(100.0, index=dates)
    if invalid_value is None:
        normalizer = normalizer.drop(dates[2])
    else:
        normalizer.loc[dates[2]] = invalid_value

    # Every post-bootstrap increment needs a usable same-date denominator.
    with pytest.raises(ValueError, match="finite, non-zero"):
        bt.backtest.RenormalizedFixedIncomeResult(normalizer, backtest)


def test_renormalized_fixed_income_result_ignores_unneeded_normalizer_labels():
    backtest = _fixed_income_result_backtest()
    dates = backtest.strategy.values.index
    extra_date = dates[0] - pd.Timedelta(days=1)
    normalizer = pd.Series(100.0, index=dates[1:].insert(0, extra_date))

    result = bt.backtest.RenormalizedFixedIncomeResult(normalizer, backtest)

    # The bootstrap denominator is unused, while extra labels must not enter prices.
    expected = pd.Series([100.0, 100.0, 200.0, 400.0, 700.0], index=dates)
    pd.testing.assert_series_equal(result.prices["s"], expected, check_names=False)
    assert result.stats.loc["total_return", "s"] == pytest.approx(6.0)


def test_renormalized_fixed_income_result_validates_each_mapped_backtest():
    first = _fixed_income_result_backtest("first")
    dates = first.strategy.values.index
    second = _fixed_income_result_backtest("second", stat_index=dates[3:])
    normalizers = {
        "first": 100.0,
        "second": pd.Series(100.0, index=dates.delete(2)),
    }

    # Validation precedes both result construction and the later statistics window.
    with pytest.raises(ValueError, match="second.*finite, non-zero"):
        bt.backtest.RenormalizedFixedIncomeResult(normalizers, first, second)


@pytest.mark.parametrize("kind", ["scalar", "float64", "Float64", "sparse"])
@pytest.mark.parametrize("mapped", [False, True])
def test_renormalized_fixed_income_result_preserves_numeric_history(kind, mapped):
    dates = pd.date_range("2024-01-02", periods=4)
    prices = pd.DataFrame({"A": [100.0, 110.0, 115.0, 120.0]}, index=dates)
    backtests = []
    for name in (["first", "second"] if mapped else ["first"]):
        strategy = bt.FixedIncomeStrategy(
            name,
            [
                bt.algos.RunOnce(),
                bt.algos.SetNotional("notional"),
                bt.algos.WeighSpecified(A=1.0),
                bt.algos.Rebalance(),
            ],
            children=[bt.FixedIncomeSecurity("A")],
        )
        backtest = bt.Backtest(
            strategy,
            prices,
            initial_capital=0,
            additional_data={"notional": pd.Series(2.0, index=dates)},
            progress_bar=False,
        )
        backtest.run()
        backtests.append(backtest)

    normalizers = {}
    for backtest, value in zip(backtests, [100.0, 200.0]):
        normalizer = value
        if kind != "scalar":
            dtype = pd.SparseDtype("float64", np.nan) if kind == "sparse" else kind
            normalizer = pd.Series(value, index=backtests[0].dates[::-1], dtype=dtype)
        normalizers[backtest.name] = normalizer

    supplied = normalizers if mapped else normalizers["first"]
    result = bt.backtest.RenormalizedFixedIncomeResult(supplied, *backtests)

    # Two units earn cash P&L 0, 20, 10, 10, independently of normalization.
    expected = {"first": [100.0, 100.0, 120.0, 130.0, 140.0]}
    if mapped:
        expected["second"] = [100.0, 100.0, 110.0, 115.0, 120.0]
    pd.testing.assert_frame_equal(
        result.prices,
        pd.DataFrame(expected, index=backtests[0].dates),
        check_dtype=False,
    )


@pytest.mark.parametrize("as_series", [False, True], ids=["dataframe", "series"])
def test_additional_data_auxiliary_bootstrap_boolean_dtype_no_warning(as_series):
    """Test that the bootstrap row stays missing without a bool concat warning."""
    import warnings

    dts = pd.date_range("2010-01-01", periods=5)
    data = pd.DataFrame(index=dts, columns=["a", "b"], data=100.0)

    # Exercise NumPy bool while retaining the warning regression covered by this test.
    signal = pd.Series([True, False, True, False, True], index=dts, name="signal")
    if not as_series:
        signal = signal.to_frame()

    s = bt.Strategy(
        "test", [bt.algos.SelectAll(), bt.algos.WeighEqually(), bt.algos.Rebalance()]
    )

    # Require both the missing-row contract and warning-free pandas concatenation.
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        t = bt.Backtest(s, data, additional_data={"signal": signal}, progress_bar=False)
        t.run()

        processed = t.additional_data["signal"]
        assert np.asarray(pd.isna(processed.iloc[0])).all()
        if as_series:
            pd.testing.assert_series_equal(processed.iloc[1:], signal, check_dtype=False, check_freq=False)
        else:
            pd.testing.assert_frame_equal(processed.iloc[1:], signal, check_dtype=False, check_freq=False)

        future_warnings = [warning for warning in w
                          if issubclass(warning.category, FutureWarning)
                          and "bool-dtype" in str(warning.message).lower()]
        assert len(future_warnings) == 0


@pytest.mark.filterwarnings("error::FutureWarning")
@pytest.mark.parametrize("as_series", [False, True], ids=["dataframe", "series"])
@pytest.mark.parametrize(
    ("dtype", "values", "expected_dtype"),
    [
        ("int64", [1, 0, 1, 0, 1], "float64"),
        ("int64", [2**53, 2**53 + 1, 2**53 + 2, 2**53 + 3, 2**53 + 4], "Int64"),
        ("int64", [-2**63, -2**63 + 1, -2**53 - 1, 2**63 - 2, 2**63 - 1], "Int64"),
        ("uint64", [0, 2**53, 2**53 + 1, 2**64 - 2, 2**64 - 1], "UInt64"),
        ("int64", [2**54, 2**54 + 4, 2**54 + 8, -2**54, -2**54 - 4], "float64"),
        ("Int64", [1, 0, 1, 0, 1], "Int64"),
        ("Int64", [2**53, pd.NA, 2**53 + 1, 0, 1], "Int64"),
        ("UInt64", [2**64 - 1, pd.NA, 2**64 - 2, 0, 1], "UInt64"),
        ("boolean", [True, False, True, False, True], "boolean"),
        (pd.SparseDtype(bool, False), [False] * 5, "Sparse[object, False]"),
        (pd.SparseDtype(bool, True), [True] * 5, "Sparse[object, True]"),
        (pd.SparseDtype(bool, False), [True, False, True, False, True], "Sparse[object, False]"),
        (pd.SparseDtype(bool, True), [True, False, True, False, True], "Sparse[object, True]"),
        ("float64", [1, 0, 1, 0, 1], "float64"),
        (pd.SparseDtype("int64", 0), [0, 2**53 + 1, 0, -2**63 + 1, 0], "Sparse[object, 0]"),
        (pd.SparseDtype("uint64", 1), [1, 2**53 + 1, 1, 2**64 - 1, 1], "Sparse[object, 1]"),
        (pd.SparseDtype("int64", np.nan), [2**53 + 1, 1, 2**53 + 3, 0, 1], "Sparse[object, nan]"),
        (pd.SparseDtype("int64", 0), [0, 2**54, 0, 2**54 + 4, 0], "Sparse[float64, 0]"),
        (pd.SparseDtype("int64", 2**53 + 1), [2**53 + 1] * 5, f"Sparse[object, {2**53 + 1}]"),
    ],
)
def test_additional_data_auxiliary_bootstrap_dtypes(as_series, dtype, values, expected_dtype):
    """Preserve dated auxiliary values while making the bootstrap row missing."""
    dates = pd.date_range("2010-01-01", periods=5)
    data = pd.DataFrame(100.0, index=dates, columns=["a"])
    auxiliary = pd.Series(values, index=dates, dtype=dtype, name="value")
    if not as_series:
        auxiliary = auxiliary.to_frame()
    original = auxiliary.copy(deep=True)
    strategy = bt.Strategy("test", [])

    backtest = bt.Backtest(
        strategy,
        data,
        additional_data={"auxiliary": auxiliary},
        progress_bar=False,
    )
    processed = backtest.additional_data["auxiliary"]

    # The synthetic row may widen dtype, but it must not alter dated observations.
    assert processed.index[0] == dates[0] - pd.DateOffset(days=1)
    column = processed if as_series else processed["value"]
    assert pd.isna(column.iloc[0])
    assert str(column.dtype) == expected_dtype
    # Compare Python integers: pandas float/int equality can round the oracle too.
    if pd.api.types.is_integer_dtype(dtype):
        assert [None if pd.isna(v) else int(v) for v in column.iloc[1:]] == [None if pd.isna(v) else int(v) for v in values]
    if isinstance(dtype, pd.SparseDtype):
        original_column = auxiliary if as_series else auxiliary["value"]
        # The missing row adds one stored point only when missingness is not the fill.
        assert column.sparse.npoints == original_column.sparse.npoints + (0 if pd.isna(dtype.fill_value) else 1)
        if dtype.subtype.kind == "b":
            assert all(isinstance(v, (bool, np.bool_)) for v in column.iloc[1:])
    assert_equal = pd.testing.assert_series_equal if as_series else pd.testing.assert_frame_equal
    assert_equal(processed.iloc[1:], auxiliary, check_dtype=False, check_freq=False)
    assert_equal(auxiliary, original)


@pytest.mark.filterwarnings("error::FutureWarning")
@pytest.mark.parametrize("named", [False, True], ids=["direct", "named"])
@pytest.mark.parametrize(
    ("fill", "signals", "positions", "values"),
    [
        (True, [True] * 5, [10.0] * 5, [1000.0, 1000.0, 1100.0, 1100.0, 1200.0]),
        (False, [False] * 5, [0.0] * 5, [1000.0] * 5),
        (False, [False, True, False, True, False], [0.0, 10.0, 0.0, 10.0, 0.0], [1000.0, 1000.0, 1100.0, 1100.0, 1200.0]),
        (True, [False, True, False, True, False], [0.0, 10.0, 0.0, 10.0, 0.0], [1000.0, 1000.0, 1100.0, 1100.0, 1200.0]),
    ],
)
def test_sparse_boolean_signals_preserve_allocations(named, fill, signals, positions, values):
    dates = pd.date_range("2024-01-01", periods=5)
    prices = pd.DataFrame({"a": [100.0, 100.0, 110.0, 110.0, 120.0]}, index=dates)
    signal = pd.DataFrame({"a": signals}, index=dates).astype(pd.SparseDtype(bool, fill))
    strategy = bt.Strategy(
        "test",
        [bt.algos.SelectWhere("signal" if named else signal), bt.algos.WeighEqually(), bt.algos.Rebalance()],
        children=[bt.Security("a")],
    )
    backtest = bt.Backtest(strategy, prices, initial_capital=1000.0, additional_data={"signal": signal} if named else None, progress_bar=False)
    backtest.run()

    # Zero fees and price 100 buy ten shares; each subsequent ten-point rise earns 100.
    assert backtest.strategy.positions["a"].iloc[1:].tolist() == positions
    np.testing.assert_allclose(backtest.strategy.values, [1000.0, *values], rtol=0, atol=1e-10)
    pd.testing.assert_index_equal(signal.index, dates)
    assert signal["a"].tolist() == signals


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("duplicate_columns", [False, True])
def test_additional_data_sparse_integer_mixed_columns(duplicate_columns):
    """Preserve mixed sparse and Boolean signals without dtype-inference warnings."""
    dates = pd.date_range("2026-01-01", periods=3, tz="UTC")
    auxiliary = pd.DataFrame(
        {
            "large": pd.Series([2**53 + 1] * 3, dtype=pd.SparseDtype("int64", 2**53 + 1)),
            "small": pd.Series([0] * 3, dtype=pd.SparseDtype("int64", 0)),
            "flag": [True, False, True],
        },
    )
    auxiliary.index = dates
    if duplicate_columns:
        auxiliary.columns = pd.Index(["same"] * 3, name="caller")
    original = auxiliary.copy(deep=True)
    backtest = bt.Backtest(bt.Strategy("test"), pd.DataFrame(100.0, index=dates, columns=["a"]), additional_data={"signals": auxiliary}, progress_bar=False)
    processed = backtest.additional_data["signals"]

    assert [int(v) for v in processed.iloc[1:, 0]] == [2**53 + 1] * 3
    assert [int(v) for v in processed.iloc[1:, 1]] == [0, 0, 0]
    assert processed.iloc[1:, 2].tolist() == [True, False, True]
    assert all(isinstance(v, (bool, np.bool_)) for v in processed.iloc[1:, 2])
    # Read cells separately so the check does not coerce mixed sparse columns.
    assert all(pd.isna(processed.iloc[0, i]) for i in range(3))
    assert processed.iloc[:, 0].sparse.npoints == processed.iloc[:, 1].sparse.npoints == 1
    assert processed.dtypes.iloc[1] == pd.SparseDtype("float64", 0)
    pd.testing.assert_index_equal(processed.index[1:], dates)
    pd.testing.assert_index_equal(processed.columns, auxiliary.columns)
    pd.testing.assert_frame_equal(auxiliary, original)


def test_additional_data_integer_precision_with_duplicate_columns():
    dates = pd.date_range("2020-01-01", periods=3, tz="America/New_York")
    auxiliary = pd.DataFrame({"id": [2**53, 2**53 + 1, 2**53 + 2], "small": [0, 1, 2]})
    auxiliary.index = dates
    auxiliary.columns = pd.Index(["value", "value"], name="observations")
    original = auxiliary.copy(deep=True)
    backtest = bt.Backtest(bt.Strategy("test"), pd.DataFrame(100.0, index=dates, columns=["a"]), additional_data={"ids": auxiliary})
    processed = backtest.additional_data["ids"]

    # Duplicate names must not convert the safe column along with the lossy one.
    pd.testing.assert_index_equal(processed.columns, auxiliary.columns)
    assert processed.iloc[0].isna().all()
    assert [int(v) for v in processed.iloc[1:, 0]] == [2**53, 2**53 + 1, 2**53 + 2]
    assert str(processed.dtypes.iloc[0]) == "Int64"
    assert str(processed.dtypes.iloc[1]) == "float64"
    pd.testing.assert_frame_equal(processed.iloc[1:], auxiliary, check_dtype=False, check_freq=False)
    pd.testing.assert_frame_equal(auxiliary, original)


@pytest.mark.parametrize("as_series", [False, True], ids=["dataframe", "series"])
def test_additional_data_integer_ids_preserve_allocations(as_series):
    dates = pd.date_range("2026-10-07", periods=5)
    base = pd.Timestamp("2026-10-07").value
    ids = pd.Series([base, base + 1, base, base + 1, base], index=dates, dtype="int64", name="id")
    auxiliary = ids if as_series else ids.to_frame()

    def lookup_weight(target):
        observations = target.get_data("ids")
        event_id = observations.at[target.now] if as_series else observations.at[target.now, "id"]
        target.temp["weights"] = {"a": {base: 0.0, base + 1: 1.0}[int(event_id)]}
        return True

    strategy = bt.Strategy("test", [lookup_weight, bt.algos.Rebalance()], children=[bt.Security("a")])
    backtest = bt.Backtest(strategy, pd.DataFrame(100.0, index=dates, columns=["a"]), initial_capital=100_000.0, additional_data={"ids": auxiliary})
    backtest.run()

    # With zero fees and constant price 100, each invested bar holds 100000 / 100.
    assert backtest.strategy.positions["a"].iloc[1:].tolist() == [0.0, 1000.0, 0.0, 1000.0, 0.0]
    np.testing.assert_allclose(backtest.strategy.values, 100_000.0)
    pd.testing.assert_series_equal(ids, pd.Series([base, base + 1, base, base + 1, base], index=dates, dtype="int64", name="id"))


@pytest.mark.parametrize("as_series", [False, True], ids=["dataframe", "series"])
@pytest.mark.parametrize("dtype", ["int64", "uint64"])
def test_additional_data_sparse_integer_ids_preserve_allocations(as_series, dtype):
    dates = pd.date_range("2026-10-07", periods=5)
    base = int(pd.Timestamp("2026-10-07").value)
    ids = pd.Series([0, base + 1, 0, base + 3, 0], index=dates, dtype=pd.SparseDtype(dtype, 0), name="id")
    weights = {0: 0.0, base + 1: 1.0, base + 3: 0.5}

    def lookup_weight(target):
        observations = target.get_data("ids")
        event_id = observations.at[target.now] if as_series else observations.at[target.now, "id"]
        target.temp["weights"] = {"a": weights.get(int(event_id), 0.0)}
        return True

    strategy = bt.Strategy("test", [lookup_weight, bt.algos.Rebalance()])
    prices = pd.DataFrame({"a": [100.0, 100.0, 110.0, 110.0, 120.0]}, index=dates)
    backtest = bt.Backtest(strategy, prices, initial_capital=1000.0, additional_data={"ids": ids if as_series else ids.to_frame()}, progress_bar=False)
    backtest.run()

    # Ten shares earn 100, then five earn 50; zero IDs close the intervening holdings.
    assert backtest.strategy.value == 1150.0
    assert backtest.strategy.positions["a"].iloc[1:].tolist() == [0.0, 10.0, 0.0, 5.0, 0.0]


def _impact_universe(n_periods=60, n_securities=3, seed=0):
    np.random.seed(seed)
    dates = pd.date_range("2020-01-01", periods=n_periods, freq="B")
    cols = [chr(ord("A") + i) for i in range(n_securities)]
    prices = pd.DataFrame(
        100 + np.random.randn(n_periods, n_securities).cumsum(axis=0),
        index=dates,
        columns=cols,
    )
    volume = pd.DataFrame(1_000_000.0, index=dates, columns=cols)
    volatility = pd.DataFrame(0.02, index=dates, columns=cols)
    return prices, volume, volatility


def _ew_strategy(name="ew"):
    return bt.Strategy(
        name,
        [
            bt.algos.RunQuarterly(),
            bt.algos.SelectAll(),
            bt.algos.WeighEqually(),
            bt.algos.Rebalance(),
        ],
    )


@pytest.mark.parametrize("cost_model_type", [bt.SqrtCostModel, bt.AlmgrenChrissCostModel])
def test_backtest_integer_volume_matches_float_volume(cost_model_type):
    """Treat integer and equivalent float volume identically in cost models."""
    prices, float_volume, volatility = _impact_universe()
    integer_volume = float_volume.astype("int64")

    # Use float volume as the numerical reference for each nonlinear cost model.
    float_backtest = bt.Backtest(
        _ew_strategy(),
        prices,
        name="float_volume",
        commissions=cost_model_type(),
        volume=float_volume,
        volatility=volatility,
        initial_capital=10_000_000.0,
        progress_bar=False,
    )
    integer_backtest = bt.Backtest(
        _ew_strategy(),
        prices,
        name="integer_volume",
        commissions=cost_model_type(),
        volume=integer_volume,
        volatility=volatility,
        initial_capital=10_000_000.0,
        progress_bar=False,
    )

    float_backtest.run()
    integer_backtest.run()

    # Alignment changes representation only; observed volume must remain unchanged.
    aligned_integer_volume = integer_backtest.volume
    assert aligned_integer_volume is not None
    assert aligned_integer_volume.iloc[0].isna().all()
    pd.testing.assert_frame_equal(
        aligned_integer_volume.iloc[1:],
        integer_volume,
        check_dtype=False,
        check_freq=False,
    )

    # Derive trades independently from position changes rather than result helpers.
    integer_positions = pd.DataFrame({security.name: security.positions for security in integer_backtest.strategy.securities})
    float_positions = pd.DataFrame({security.name: security.positions for security in float_backtest.strategy.securities})
    integer_trades = integer_positions.diff()
    integer_trades.iloc[0] = integer_positions.iloc[0]
    float_trades = float_positions.diff()
    float_trades.iloc[0] = float_positions.iloc[0]
    pd.testing.assert_frame_equal(integer_trades, float_trades)

    # Cost-model accounting must match for numerically equivalent volume inputs.
    np.testing.assert_allclose(integer_backtest.strategy.prices, float_backtest.strategy.prices)
    np.testing.assert_allclose(integer_backtest.strategy.fees, float_backtest.strategy.fees)


@pytest.mark.parametrize("source_run", [False, True], ids=["unrun", "completed"])
@pytest.mark.parametrize("cost_model", [False, True], ids=["callable", "cost-model"])
@pytest.mark.parametrize("tree", ["flat", "nested", "nested-lazy"])
def test_backtest_copies_cost_model_strategy_without_changing_source(source_run, cost_model, tree):
    dates = pd.date_range("2020-01-01", periods=3)
    prices = pd.DataFrame({"A": 100.0}, index=dates)

    def trade(target):
        # Use the current owner's dates so this logic is reusable on a new universe.
        if target.now == target._original_data.index[1]:
            target.transact(2.0, "A")
        elif target.now == target._original_data.index[-1]:
            target.close("A")
        return True

    def fund(target):
        if target.now == target._original_data.index[1]:
            target.allocate(1_000.0, "leaf")
        return True

    security = "A" if tree == "nested-lazy" else bt.Security("A")
    leaf = bt.Strategy("leaf", [trade], children=[security])
    strategy = leaf if tree == "flat" else bt.Strategy("root", [fund], children=[leaf])
    source = bt.Backtest(
        strategy, prices, initial_capital=10_000.0,
        commissions=bt.AlmgrenChrissCostModel(alpha=0, beta=0, epsilon=0.01),
        volume=prices * 10_000, volatility=prices * 0.0002,
    )
    source.strategy.perm["observer"] = {"labels": ["source"]}
    if source_run:
        source.run()
    source_setup = source.strategy.setup
    source_nodes = source.strategy.members[:]
    if source_run and tree != "flat":
        source_nodes += source.strategy["leaf"]._paper.members
    snapshots = [node.data.copy(deep=True) for node in source_nodes] if source_run else []

    new_prices = prices.set_axis(dates + pd.DateOffset(years=1))
    kwargs = {"commissions": lambda quantity, price: abs(quantity) * price * 0.02}
    if cost_model:
        kwargs = {
            "commissions": bt.AlmgrenChrissCostModel(alpha=0, beta=0, epsilon=0.02),
            "volume": new_prices * 20_000, "volatility": new_prices * 0.0003,
        }
    copied = bt.Backtest(source.strategy, new_prices, initial_capital=10_000.0, **kwargs)
    copied.run()

    copied_leaf = copied.strategy if tree == "flat" else copied.strategy["leaf"]
    # Two shares at 100 cost 4 per trade at the destination's 2% rate, not 2
    # at the source's 1% rate. Buy and liquidation independently total 8.
    assert copied_leaf.fees.sum() == pytest.approx(8.0)
    assert copied_leaf["A"].commission(2.0, 100.0) == pytest.approx(4.0)
    if tree != "flat":
        assert copied_leaf._paper.fees.sum() == pytest.approx(8.0)
    assert copied.strategy.data.index.equals(copied.dates)
    assert copied_leaf["A"].position == 0

    # Active mutations expose shared ownership that passive equality can hide.
    copied.strategy.perm["observer"]["labels"][0] = "copy"
    copied.strategy.data.iloc[0, 0] = -1.0
    copied.strategy.data.index = copied.strategy.data.index + pd.DateOffset(days=1)
    assert source.strategy.perm["observer"] == {"labels": ["source"]}
    assert source.strategy.setup is source_setup
    if source_run:
        for node, before in zip(source_nodes, snapshots):
            pd.testing.assert_frame_equal(node.data, before)
    else:
        assert not hasattr(source.strategy, "_setup_kwargs")


def test_backtest_copied_cost_model_preserves_caller_hooks():
    class CustomStrategy(bt.Strategy):
        def setup(self, universe, **kwargs):
            self.setup_calls = getattr(self, "setup_calls", 0) + 1
            return super().setup(universe, **kwargs)

    dates = pd.date_range("2020-01-01", periods=3)
    prices = pd.DataFrame({"A": 100.0}, index=dates)
    security = bt.Security("A")
    security.commission = lambda quantity, price: 13.0
    strategy = CustomStrategy("s", children=[security])
    strategy.set_commissions(lambda quantity, price: 17.0)
    source = bt.Backtest(
        strategy, prices,
        commissions=bt.AlmgrenChrissCostModel(alpha=0, beta=0, epsilon=0.01),
        volume=prices * 10_000, volatility=prices * 0.0002,
    )
    source.strategy.setup(source.data)
    source.strategy.update(dates[0])
    before = source.strategy.data.copy(deep=True)
    copied = bt.Backtest(source.strategy, prices)
    copied.strategy.setup(copied.data)

    # Omitting commissions preserves the template's original caller callables;
    # only the source Backtest's market-data-dependent binding is discarded.
    assert copied.strategy.setup_calls == 2
    assert source.strategy.setup_calls == 1
    assert copied.strategy.commission_fn(1.0, 100.0) == 17.0
    assert copied.strategy["A"].commission(1.0, 100.0) == 13.0
    assert source.strategy["A"].commission(1.0, 100.0) == 1.0
    pd.testing.assert_frame_equal(source.strategy.data, before)

    # Existing repeated wiring must not overwrite a later caller fee override.
    source.strategy["A"].commission = lambda quantity, price: 19.0
    source._wire_strategy_tree(source.strategy)
    source._wire_security(source.strategy["A"])
    assert source.strategy["A"].commission(1.0, 100.0) == 19.0


def test_backtest_copies_dynamic_cost_model_setup_hook():
    dates = pd.date_range("2020-01-01", periods=3)
    prices = pd.DataFrame({"A": 100.0}, index=dates)
    source = bt.Backtest(
        bt.Strategy("root"), prices,
        commissions=bt.AlmgrenChrissCostModel(alpha=0, beta=0, epsilon=0.01),
        volume=prices * 10_000, volatility=prices * 0.0002,
    )
    source.strategy.setup(source.data)
    leaf = bt.Strategy("leaf", children=["A"], parent=source.strategy)
    leaf.setup_from_parent()
    original_setup = leaf.setup_from_parent
    before = leaf.data.copy(deep=True)
    paper_before = leaf._paper.data.copy(deep=True)

    new_prices = prices.set_axis(dates + pd.DateOffset(years=1))
    copied = bt.Backtest(
        source.strategy, new_prices,
        commissions=bt.AlmgrenChrissCostModel(alpha=0, beta=0, epsilon=0.02),
        volume=new_prices * 20_000, volatility=new_prices * 0.0003,
    )
    copied.strategy.setup(copied.data)
    copied_leaf = copied.strategy["leaf"]
    copied_setup = copied_leaf.setup_from_parent
    copied._wire_nested_strategy(copied_leaf)
    assert copied_leaf.setup_from_parent is copied_setup
    # Calling the copied dynamic setup entry must operate on its new parent,
    # never replace the source leaf's real or paper history.
    copied_leaf.setup_from_parent()
    assert copied_leaf.data.index.equals(copied.dates)
    assert copied_leaf._paper.data.index.equals(copied.dates)
    copied.strategy.adjust(1_000.0)
    copied.strategy.update(new_prices.index[0])
    copied.strategy.allocate(1_000.0, "leaf")
    copied_leaf.transact(2.0, "A")
    copied_leaf._paper.transact(2.0, "A")
    # Recreating a paper tree must retain the destination's 2% cost binding,
    # not silently fall back to the default zero commission.
    assert copied_leaf["A"].commission(2.0, 100.0) == pytest.approx(4.0)
    assert copied_leaf._paper["A"].commission(2.0, 100.0) == pytest.approx(4.0)
    copied.strategy.update(new_prices.index[0])
    assert copied_leaf.fees.sum() == pytest.approx(4.0)
    assert copied_leaf._paper.fees.sum() == pytest.approx(4.0)
    assert leaf.setup_from_parent is original_setup
    pd.testing.assert_frame_equal(leaf.data, before)
    pd.testing.assert_frame_equal(leaf._paper.data, paper_before)


@pytest.mark.parametrize("entry", ["setup", "setup_from_parent"])
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("lazy", [False, True])
def test_backtest_repeated_setup_preserves_paper_cost_model(entry, nested, lazy):
    dates = pd.date_range("2020-01-01", periods=3)
    prices = pd.DataFrame({"A": 100.0}, index=dates)
    leaf = bt.Strategy("leaf", children=["A" if lazy else bt.Security("A")])
    child = bt.Strategy("branch", children=[leaf]) if nested else leaf
    backtest = bt.Backtest(
        bt.Strategy("root", children=[child]), prices,
        commissions=bt.AlmgrenChrissCostModel(alpha=0, beta=0, epsilon=0.02),
        volume=prices * 10_000, volatility=prices * 0.0002,
    )
    backtest.strategy.setup(backtest.data)
    backtest.strategy.adjust(1_000.0)
    backtest.strategy.update(dates[0])

    for repeated in [False, True]:
        if repeated:
            if entry == "setup":
                backtest.strategy.setup(backtest.data)
            else:
                backtest.strategy[child.name].setup_from_parent()
            backtest.strategy.update(dates[0])

        pending = [backtest.strategy]
        paper_leaves = []
        while pending:
            strategy = pending.pop()
            if strategy.name == "leaf":
                strategy._create_child_if_needed("A")
                assert strategy["A"].commission(2.0, 100.0) == pytest.approx(4.0)
                if strategy.parent is strategy:
                    paper_leaves.append(strategy)
            pending.extend(node for node in strategy._childrenv if isinstance(node, bt.core.StrategyBase))
            if strategy._paper_trade:
                pending.append(strategy._paper)

        assert len(paper_leaves) == (2 if nested else 1)
        if repeated:
            for paper in paper_leaves:
                before = paper.capital
                paper.transact(2.0, "A")
                paper.update(dates[0])
                assert paper.capital == pytest.approx(before - 204.0)
                assert paper.fees.sum() == pytest.approx(4.0)


def test_backtest_cost_model_runs_and_charges_fees():
    prices, volume, volatility = _impact_universe()
    bkt = bt.Backtest(
        _ew_strategy(),
        prices,
        commissions=bt.AlmgrenChrissCostModel(),
        volume=volume,
        volatility=volatility,
        initial_capital=10_000_000.0,
        progress_bar=False,
    )

    bt.run(bkt)

    assert bkt.has_run
    assert bkt.strategy.fees.sum() > 0.0
    assert len(bkt.strategy.prices) == len(bkt.dates)


def test_backtest_cost_model_ac_zero_alpha_beta_matches_flat_commission():
    prices, volume, volatility = _impact_universe()
    eps = 0.0005

    cost_model = bt.Backtest(
        _ew_strategy("cost_model"),
        prices,
        commissions=bt.AlmgrenChrissCostModel(alpha=0, beta=0, epsilon=eps),
        volume=volume,
        volatility=volatility,
        initial_capital=10_000_000.0,
        progress_bar=False,
    )
    legacy = bt.Backtest(
        _ew_strategy("legacy"),
        prices,
        commissions=lambda q, p: abs(q) * p * eps,
        initial_capital=10_000_000.0,
        progress_bar=False,
    )

    bt.run(cost_model, legacy)

    np.testing.assert_allclose(
        cost_model.strategy.prices.values, legacy.strategy.prices.values
    )
    np.testing.assert_allclose(
        cost_model.strategy.fees.sum(), legacy.strategy.fees.sum()
    )


@pytest.mark.parametrize("lazy_security", [False, True], ids=["explicit", "lazy"])
def test_backtest_cost_model_matches_legacy_in_nested_strategies(
    lazy_security: bool,
):
    dates = pd.date_range("2020-01-01", periods=3, freq="B")
    prices = pd.DataFrame({"A": 100.0}, index=dates)
    volume = pd.DataFrame({"A": 1_000_000.0}, index=dates)
    volatility = pd.DataFrame({"A": 0.02}, index=dates)
    epsilon = 0.01

    def trade_algos() -> list[bt.Algo]:
        return [
            bt.algos.RunOnDate(dates[0]),
            bt.algos.SelectAll(),
            bt.algos.WeighEqually(),
            bt.algos.Rebalance(),
        ]

    def nested_strategy(name: str) -> bt.Strategy:
        security = "A" if lazy_security else bt.Security("A")
        leaf = bt.Strategy("leaf", trade_algos(), children=[security])
        return bt.Strategy(name, trade_algos(), children=[leaf])

    def legacy_commission(q: float, p: float) -> float:
        return abs(q) * p * epsilon

    cost_model = bt.Backtest(
        nested_strategy("cost_model"),
        prices,
        commissions=bt.AlmgrenChrissCostModel(alpha=0, beta=0, epsilon=epsilon),
        volume=volume,
        volatility=volatility,
        initial_capital=10_000.0,
        integer_positions=False,
        progress_bar=False,
    )
    legacy = bt.Backtest(
        nested_strategy("legacy"),
        prices,
        commissions=legacy_commission,
        initial_capital=10_000.0,
        integer_positions=False,
        progress_bar=False,
    )

    bt.run(cost_model, legacy)

    cost_leaf = cost_model.strategy["leaf"]
    legacy_leaf = legacy.strategy["leaf"]

    # Derive the real trade and fee directly from the cost-inclusive unit outlay.
    expected_quantity = 10_000.0 / (100.0 * (1.0 + epsilon))
    expected_fee = expected_quantity * 100.0 * epsilon
    assert cost_leaf["A"].position == pytest.approx(expected_quantity)
    assert cost_leaf.fees.sum() == pytest.approx(expected_fee)
    assert cost_model.strategy.value == pytest.approx(10_000.0 - expected_fee)
    assert cost_model.strategy.value == pytest.approx(legacy.strategy.value)

    # Paper strategies trade a fixed independent amount but obey the same cost contract.
    expected_paper_quantity = 1_000_000.0 / (100.0 * (1.0 + epsilon))
    expected_paper_fee = expected_paper_quantity * 100.0 * epsilon
    assert cost_leaf._paper["A"].position == pytest.approx(expected_paper_quantity)
    assert cost_leaf._paper.fees.sum() == pytest.approx(expected_paper_fee)
    assert cost_leaf.price == pytest.approx(legacy_leaf.price)


def test_backtest_cost_model_applies_to_dynamic_nested_strategy():
    dates = pd.date_range("2020-01-01", periods=2, freq="B")
    prices = pd.DataFrame({"A": 100.0}, index=dates)
    volume = pd.DataFrame({"A": 1_000_000.0}, index=dates)
    volatility = pd.DataFrame({"A": 0.02}, index=dates)

    def add_leaf(target):
        leaf = bt.Strategy(
            "leaf",
            [bt.algos.RunOnce(), bt.algos.SelectAll(), bt.algos.WeighEqually(), bt.algos.Rebalance()],
            children=["A"],
            parent=target,
        )
        leaf.setup_from_parent()
        leaf.update(target.now)
        target.allocate(target.value, leaf.name)
        return True

    strategy = bt.Strategy("root", [bt.algos.RunOnce(), add_leaf])
    backtest = bt.Backtest(
        strategy,
        prices,
        commissions=bt.AlmgrenChrissCostModel(alpha=0, beta=0, epsilon=0.01),
        volume=volume,
        volatility=volatility,
        initial_capital=10_000.0,
        integer_positions=False,
        progress_bar=False,
    )

    backtest.run()

    leaf = backtest.strategy["leaf"]
    expected_quantity = 10_000.0 / 101.0
    assert leaf["A"].position == pytest.approx(expected_quantity)
    assert leaf.fees.sum() == pytest.approx(expected_quantity)
    assert leaf._paper["A"].position == pytest.approx(1_000_000.0 / 101.0)


def test_backtest_dynamic_strategy_inherits_legacy_commissions():
    dates = pd.date_range("2020-01-01", periods=2, freq="B")
    prices = pd.DataFrame({"A": 100.0}, index=dates)

    def add_leaf(target):
        leaf = bt.Strategy(
            "leaf",
            [
                bt.algos.RunOnce(),
                bt.algos.SelectAll(),
                bt.algos.WeighEqually(),
                bt.algos.Rebalance(),
            ],
            children=["A"],
            parent=target,
        )
        leaf.setup_from_parent()
        leaf.update(target.now)
        target.allocate(target.value, leaf.name)
        return True

    backtest = bt.Backtest(
        bt.Strategy("root", [bt.algos.RunOnce(), add_leaf]),
        prices,
        commissions=lambda quantity, price: 7.0,
        initial_capital=1_000.0,
        progress_bar=False,
    )

    backtest.run()

    leaf = backtest.strategy["leaf"]
    # A $7 fee makes 9 shares the largest affordable integer position.
    assert leaf["A"].position == 9
    assert leaf.fees.sum() == pytest.approx(7.0)
    assert backtest.strategy.value == pytest.approx(993.0)

    # The independent paper trade follows the same inherited cost contract.
    assert leaf._paper["A"].position == 9_999
    assert leaf._paper.fees.sum() == pytest.approx(7.0)


def test_backtest_cost_model_active_ac_costs_higher_than_flat_path():
    prices, volume, volatility = _impact_universe()
    eps = 0.0005

    flat = bt.Backtest(
        _ew_strategy("flat"),
        prices,
        commissions=bt.AlmgrenChrissCostModel(alpha=0, beta=0, epsilon=eps),
        volume=volume,
        volatility=volatility,
        initial_capital=10_000_000.0,
        progress_bar=False,
    )
    active = bt.Backtest(
        _ew_strategy("active"),
        prices,
        commissions=bt.AlmgrenChrissCostModel(alpha=1, beta=1, epsilon=eps),
        volume=volume,
        volatility=volatility,
        initial_capital=10_000_000.0,
        progress_bar=False,
    )

    bt.run(flat, active)

    assert active.strategy.fees.sum() > flat.strategy.fees.sum()


def test_backtest_sqrt_cost_model_runs():
    prices, volume, volatility = _impact_universe()
    bkt = bt.Backtest(
        _ew_strategy(),
        prices,
        commissions=bt.SqrtCostModel(Y=0.6),
        volume=volume,
        volatility=volatility,
        initial_capital=10_000_000.0,
        progress_bar=False,
    )

    bt.run(bkt)
    assert bkt.strategy.fees.sum() > 0.0


def test_backtest_cost_model_validates_index_alignment():
    prices, volume, volatility = _impact_universe()
    misaligned = volume.iloc[1:].copy()
    with pytest.raises(ValueError, match="index"):
        bt.Backtest(
            _ew_strategy(),
            prices,
            commissions=bt.AlmgrenChrissCostModel(),
            volume=misaligned,
            volatility=volatility,
            progress_bar=False,
        )


def test_backtest_cost_model_validates_columns_alignment():
    prices, volume, volatility = _impact_universe()
    misaligned = volume.rename(columns={volume.columns[0]: "Z"})
    with pytest.raises(ValueError, match="columns"):
        bt.Backtest(
            _ew_strategy(),
            prices,
            commissions=bt.AlmgrenChrissCostModel(),
            volume=misaligned,
            volatility=volatility,
            progress_bar=False,
        )


def test_backtest_cost_model_requires_volume_and_volatility():
    prices, volume, volatility = _impact_universe()
    with pytest.raises(ValueError, match="required"):
        bt.Backtest(
            _ew_strategy(),
            prices,
            commissions=bt.AlmgrenChrissCostModel(),
            progress_bar=False,
        )


@pytest.mark.parametrize("market_input", ["volume", "volatility"])
@pytest.mark.parametrize("dtype", ["float64", "Float64"])
@pytest.mark.parametrize(
    ("invalid_value", "case"),
    [
        pytest.param(-1.0, "negative", id="negative"),
        pytest.param(np.nan, "missing", id="missing"),
        pytest.param(np.inf, "infinite", id="infinite"),
    ],
)
def test_backtest_cost_model_rejects_invalid_market_data(
    market_input,
    dtype,
    invalid_value,
    case,
):
    prices, volume, volatility = _impact_universe(n_periods=2, n_securities=1)
    frames = {"volume": volume, "volatility": volatility}
    frame = frames[market_input].astype(dtype)
    frame.iloc[0, 0] = pd.NA if dtype == "Float64" and case == "missing" else invalid_value
    frames[market_input] = frame
    strategy = bt.Strategy(
        "strategy",
        [
            bt.algos.RunOnce(),
            bt.algos.SelectAll(),
            bt.algos.WeighEqually(),
            bt.algos.Rebalance(),
        ],
        children=[bt.Security("A")],
    )

    # Complete market inputs must be rejected before the strategy template is used.
    with pytest.raises(ValueError, match=market_input), np.errstate(all="raise"):
        bt.Backtest(
            strategy,
            prices,
            commissions=bt.SqrtCostModel(),
            volume=frames["volume"],
            volatility=frames["volatility"],
            initial_capital=1_000.0,
            integer_positions=False,
            progress_bar=False,
        )

    assert strategy["A"].position == 0.0
    assert strategy.capital == 0.0


@pytest.mark.parametrize("market_input", ["volume", "volatility"])
@pytest.mark.parametrize(
    "dtype",
    [np.complex64, pd.SparseDtype(np.complex128, 0j), "category", object],
    ids=["dense", "sparse", "category", "boxed"],
)
def test_backtest_cost_model_rejects_nonreal_market_data(market_input, dtype):
    prices, volume, volatility = _impact_universe(n_periods=2, n_securities=1)
    frames = {"volume": volume, "volatility": volatility}
    frame = frames[market_input]
    observations = frame.iloc[:, 0].tolist()
    # In an object column, NumPy complex scalars can still discard their
    # imaginary part during conversion to float.
    observations[-1] = np.complex64(observations[-1] + 1j)
    values = pd.Series(observations, index=frame.index, dtype=dtype)
    frames[market_input] = values.to_frame(name=frame.columns[0])
    original = frames[market_input].copy(deep=True)

    with pytest.raises(ValueError, match=rf"{market_input}.*real"):
        bt.Backtest(
            _ew_strategy(),
            prices,
            commissions=bt.SqrtCostModel(),
            volume=frames["volume"],
            volatility=frames["volatility"],
        )

    pd.testing.assert_frame_equal(frames[market_input], original)


@pytest.mark.parametrize("market_input", ["volume", "volatility"])
@pytest.mark.parametrize("numpy_first", [False, True])
def test_backtest_cost_model_preserves_native_complex_object_error(market_input, numpy_first):
    prices, volume, volatility = _impact_universe(n_periods=2, n_securities=1)
    frames = {"volume": volume, "volatility": volatility}
    frame = frames[market_input]
    column = frame.columns[0]
    observation = complex(frame.iloc[0, 0], 1)
    observations = [observation, np.complex64(observation)]
    if numpy_first:
        observations.reverse()
    frame[column] = pd.Series(observations, index=frame.index, dtype=object)

    with pytest.raises(TypeError):
        bt.Backtest(
            _ew_strategy(),
            prices,
            commissions=bt.SqrtCostModel(),
            volume=frames["volume"],
            volatility=frames["volatility"],
        )


def test_backtest_cost_model_preserves_native_validation_of_both_frames():
    prices, volume, volatility = _impact_universe(n_periods=2, n_securities=1)
    volume = volume + 1j
    volatility.iloc[-1, 0] = -1.0

    with pytest.raises(ValueError, match="volatility.*non-negative"):
        bt.Backtest(_ew_strategy(), prices, commissions=bt.SqrtCostModel(), volume=volume, volatility=volatility)


@pytest.mark.parametrize("market_input", ["volume", "volatility"])
@pytest.mark.parametrize(
    "subtype, fill_type, fill_observed",
    [
        (object, np.complex64, True),
        (object, complex, True),
        (object, np.complex64, False),
        (float, complex, True),
        (float, complex, False),
        (int, complex, True),
        (int, complex, False),
    ],
)
def test_backtest_cost_model_checks_observed_sparse_fills(market_input, subtype, fill_type, fill_observed):
    prices, volume, volatility = _impact_universe(n_periods=2, n_securities=2)
    frames = {"volume": volume, "volatility": volatility}
    frame = frames[market_input]
    column = frame.columns[-1]
    actual = frame[column].to_numpy(dtype=object, copy=True)
    if subtype is int:
        actual[:] = 16
    fill = fill_type(actual[-1] + 1j)
    try:
        dtype = pd.SparseDtype(subtype, fill)
    except ValueError:
        if subtype is object:
            raise
        pytest.skip("This pandas version rejects a complex fill for a real sparse subtype")
    if fill_observed:
        actual[-1] = fill
    values = pd.arrays.SparseArray(actual, dtype=dtype)
    frames[market_input] = frame.assign(**{column: values})

    def construct():
        return bt.Backtest(
            _ew_strategy(),
            prices,
            commissions=bt.SqrtCostModel(),
            volume=frames["volume"],
            volatility=frames["volatility"],
        )

    assert values.sp_index.npoints == (1 if fill_observed else 2)
    if fill_observed:
        with pytest.raises(ValueError, match=rf"{market_input}.*real"):
            construct()
    else:
        aligned = getattr(construct(), market_input)
        pd.testing.assert_frame_equal(aligned.iloc[1:], frames[market_input], check_dtype=subtype is object)


@pytest.mark.parametrize("market_input", ["volume", "volatility"])
def test_backtest_cost_model_accepts_zero_market_data(market_input):
    prices, volume, volatility = _impact_universe(n_periods=2, n_securities=1)
    frames = {"volume": volume, "volatility": volatility}
    frames[market_input].iloc[:, :] = 0.0
    backtest = bt.Backtest(
        _ew_strategy(),
        prices,
        commissions=bt.SqrtCostModel(),
        volume=frames["volume"],
        volatility=frames["volatility"],
        initial_capital=1_000.0,
        integer_positions=False,
        progress_bar=False,
    )

    backtest.run()

    # Neutral market inputs remain valid and produce no impact cost.
    assert backtest.strategy.fees.sum() == 0.0


def test_backtest_cost_model_rejects_runtime_invalid_input_before_trade():
    dates = pd.date_range("2026-01-01", periods=2)
    prices = pd.DataFrame({"asset": 100.0}, index=dates)
    volume = pd.DataFrame({"asset": 1_000.0}, index=dates)
    volatility = pd.DataFrame({"asset": 0.2}, index=dates)
    strategy = bt.Strategy(
        "strategy",
        [
            bt.algos.RunOnce(),
            bt.algos.SelectAll(),
            bt.algos.WeighEqually(),
            bt.algos.Rebalance(),
        ],
    )
    backtest = bt.Backtest(
        strategy,
        prices,
        commissions=bt.SqrtCostModel(),
        volume=volume,
        volatility=volatility,
        initial_capital=1_000.0,
        integer_positions=False,
        progress_bar=False,
    )
    backtest.volatility.loc[dates[0], "asset"] = -0.2

    # The per-trade guard protects callers that alter public inputs after construction.
    with pytest.raises(ValueError, match="volatility"), np.errstate(all="raise"):
        backtest.run()

    security = backtest.strategy["asset"]
    assert security.position == 0.0
    assert security._outlay == 0.0
    assert backtest.strategy.capital == 1_000.0
    assert backtest.strategy.fees.sum() == 0.0
    assert backtest.strategy.get_transactions().empty


@pytest.mark.parametrize("cost_model_type", [bt.SqrtCostModel, bt.AlmgrenChrissCostModel])
@pytest.mark.parametrize("market_input", ["volume", "volatility"])
@pytest.mark.parametrize(
    ("initial_position", "method", "amount"),
    [(0.0, "transact", 1.0), (2.0, "transact", 1.0), (2.0, "transact", -2.0), (2.0, "allocate", -200.0)],
    ids=["open", "add", "close", "allocate-close"],
)
def test_cost_model_rejection_preserves_transaction_state(cost_model_type, market_input, initial_position, method, amount):
    dates = pd.date_range("2026-01-01", periods=2)
    prices = pd.DataFrame({"asset": 100.0}, index=dates)
    backtest = bt.Backtest(
        bt.Strategy("strategy", children=[bt.Security("asset")]),
        prices,
        commissions=cost_model_type(),
        volume=prices * 10.0,
        volatility=prices * 0.002,
        initial_capital=1_000.0,
        integer_positions=False,
        progress_bar=False,
    )
    backtest.run()
    strategy = backtest.strategy
    security = strategy["asset"]
    security.transact(initial_position)
    strategy.update(strategy.now)
    getattr(backtest, market_input).loc[strategy.now, "asset"] = np.nan
    security_state = {name: getattr(security, name) for name in ("_position", "_needupdate", "_outlay", "_bidoffer_paid")}
    strategy_state = {name: getattr(strategy, name) for name in ("_capital", "_last_fee", "stale")}
    security_data = security.data.copy()
    strategy_data = strategy.data.copy()
    transactions = strategy.get_transactions().copy()

    with pytest.raises(ValueError, match=market_input), np.errstate(all="raise"):
        getattr(security, method)(amount)

    assert {name: getattr(security, name) for name in security_state} == security_state
    assert {name: getattr(strategy, name) for name in strategy_state} == strategy_state
    pd.testing.assert_frame_equal(security.data, security_data)
    pd.testing.assert_frame_equal(strategy.data, strategy_data)
    pd.testing.assert_frame_equal(strategy.get_transactions(), transactions)


def test_backtest_cost_model_does_not_pollute_legacy_path():
    """Running a Backtest with a CostModel must not perturb the unmodified path."""
    prices, volume, volatility = _impact_universe()

    bt.run(
        bt.Backtest(
            _ew_strategy(),
            prices,
            commissions=bt.AlmgrenChrissCostModel(),
            volume=volume,
            volatility=volatility,
            progress_bar=False,
        )
    )
    legacy = bt.Backtest(_ew_strategy(), prices, progress_bar=False)
    bt.run(legacy)

    assert legacy.strategy.fees.sum() == 0.0


def test_backtest_cost_model_cost_scales_with_qty_via_volume():
    """Halving available volume (raising participation 10x) should raise AC depth/perm
    cost roughly proportionally."""
    prices, volume, volatility = _impact_universe()

    base_vol = volume.copy()
    thin_vol = volume / 10.0  # same trades execute at 10x participation

    base = bt.Backtest(
        _ew_strategy("base"),
        prices,
        commissions=bt.AlmgrenChrissCostModel(alpha=1, beta=1, epsilon=0.0),
        volume=base_vol,
        volatility=volatility,
        initial_capital=10_000_000.0,
        progress_bar=False,
    )
    thin = bt.Backtest(
        _ew_strategy("thin"),
        prices,
        commissions=bt.AlmgrenChrissCostModel(alpha=1, beta=1, epsilon=0.0),
        volume=thin_vol,
        volatility=volatility,
        initial_capital=10_000_000.0,
        progress_bar=False,
    )

    bt.run(base, thin)

    # AC depth + perm scale linearly in (|q|/V) -> 10x participation -> ~10x cost
    assert thin.strategy.fees.sum() > 5 * base.strategy.fees.sum()


def test_fractional_backtest_with_commissions_rounded_to_cents():
    # An order that lands on a jump of the rounded fee used to end the backtest
    # with a RuntimeError, usually within a few hundred orders.
    returns = np.random.default_rng(1).normal(0.0003, 0.01, (300, 4))
    prices = pd.DataFrame(100 * np.exp(returns.cumsum(axis=0)), index=pd.bdate_range("2020-01-01", periods=300), columns=list("abcd")).round(2)

    def backtest(name, commissions):
        strategy = bt.Strategy(name, [bt.algos.RunDaily(), bt.algos.SelectAll(), bt.algos.WeighEqually(), bt.algos.Rebalance()])
        return bt.Backtest(strategy, prices, commissions=commissions, integer_positions=False, progress_bar=False)

    exact = backtest("exact", lambda q, p: abs(q) * p * 0.003)
    rounded = backtest("rounded", lambda q, p: round(abs(q) * p * 0.003, 2))
    bt.run(exact, rounded)

    assert rounded.strategy.value == pytest.approx(exact.strategy.value, rel=1e-6)
    # Rebalancing still uses up the capital, apart from the cents left over at a jump.
    assert rounded.strategy.data["cash"].iloc[1:].abs().max() < 0.05


def test_result_accepts_numpy_integer_backtest_index():
    data = pd.DataFrame(index=pd.date_range("2020-01-01", periods=5), columns=["a", "b"], data=100.0)
    first = bt.Strategy("first", [bt.algos.RunOnce(), bt.algos.SelectAll(), bt.algos.WeighEqually(), bt.algos.Rebalance()])
    second = bt.Strategy("second", [bt.algos.RunOnce(), bt.algos.SelectAll(), bt.algos.WeighEqually(), bt.algos.Rebalance()])
    res = bt.run(bt.Backtest(first, data, progress_bar=False), bt.Backtest(second, data, progress_bar=False))

    for i in np.arange(2):
        pd.testing.assert_frame_equal(res.get_weights(i), res.get_weights(int(i)))
        pd.testing.assert_frame_equal(res.get_security_weights(i), res.get_security_weights(int(i)))


@pytest.mark.parametrize(
    ("names", "query", "expected_index"),
    [
        pytest.param((20, 60), 20, 0, id="out-of-range-first"),
        pytest.param((20, 60), 60, 1, id="out-of-range-second"),
        pytest.param((20, 60), np.int64(20), 0, id="out-of-range-numpy"),
        pytest.param((20, 60), 0, 0, id="positional-fallback-first"),
        pytest.param((20, 60), np.int64(1), 1, id="positional-fallback-numpy"),
        pytest.param((20, 60), -1, 1, id="positional-fallback-negative"),
        pytest.param((1, "other"), 1, 0, id="colliding-name-beats-position"),
        pytest.param((1, "other"), np.int64(1), 0, id="colliding-numpy-name"),
        pytest.param((1, "other"), 0, 0, id="non-colliding-zero-position"),
        pytest.param((1, "other"), -1, 1, id="non-colliding-negative-position"),
        pytest.param((1, 0), 1, 0, id="swapped-one-matches-name"),
        pytest.param((1, 0), 0, 1, id="swapped-zero-matches-name"),
        pytest.param(("0", 0), "0", 0, id="str-zero-matches-str-name"),
        pytest.param(("0", 0), 0, 1, id="int-zero-matches-int-name"),
        pytest.param((-1, 20), -1, 0, id="negative-name-beats-position"),
    ],
)
def test_result_resolves_integer_backtest_names_before_positions(names, query, expected_index):
    dates = pd.date_range("2024-01-02", periods=5, freq="B")
    data = pd.DataFrame(
        {
            "a": [100.0, 105.0, 110.0, 115.0, 120.0],
            "b": [100.0, 95.0, 90.0, 85.0, 80.0],
        },
        index=dates,
    )
    first = bt.Backtest(
        bt.Strategy("long_a", [bt.algos.RunOnce(), bt.algos.WeighSpecified(a=1.0), bt.algos.Rebalance()]),
        data,
        name=names[0],
        progress_bar=False,
    )
    second = bt.Backtest(
        bt.Strategy("long_b", [bt.algos.RunOnce(), bt.algos.WeighSpecified(b=1.0), bt.algos.Rebalance()]),
        data,
        name=names[1],
        progress_bar=False,
    )
    res = bt.run(first, second)
    expected_backtest = (first, second)[expected_index]
    expected_security = ("a", "b")[expected_index]

    pd.testing.assert_frame_equal(res.get_weights(query), expected_backtest.weights)
    pd.testing.assert_frame_equal(res.get_security_weights(query), expected_backtest.security_weights)
    assert list(res.get_security_weights(query).columns) == [expected_security]
    assert res[query].total_return == pytest.approx(expected_backtest.stats.total_return)

    with pytest.raises(IndexError):
        res.get_weights(99)
    with pytest.raises(IndexError):
        res.get_weights(-3)


@pytest.mark.parametrize(
    "names",
    [
        pytest.param(("first", 0), id="str-and-int-zero"),
        pytest.param((1, 0), id="int-one-and-int-zero"),
        pytest.param(("0", 0), id="str-zero-and-int-zero"),
        pytest.param(("first", False), id="str-and-false"),
        pytest.param(("first", 0.0), id="str-and-float-zero"),
    ],
)
def test_result_omitted_argument_keeps_first_entry_with_integer_backtest_name(names, capsys):
    import inspect
    from matplotlib import pyplot as plt

    plt.switch_backend("Agg")
    dates = pd.date_range("2024-01-02", "2024-03-29", freq="B")
    data = pd.DataFrame(
        {
            "a": np.linspace(100.0, 120.0, len(dates)),
            "b": np.linspace(100.0, 80.0, len(dates)),
        },
        index=dates,
    )
    first = bt.Backtest(
        bt.Strategy("long_a", [bt.algos.RunOnce(), bt.algos.WeighSpecified(a=1.0), bt.algos.Rebalance()]),
        data,
        name=names[0],
        progress_bar=False,
    )
    second = bt.Backtest(
        bt.Strategy("long_b", [bt.algos.RunOnce(), bt.algos.WeighSpecified(b=1.0), bt.algos.Rebalance()]),
        data,
        name=names[1],
        progress_bar=False,
    )
    res = bt.run(first, second)

    # Omitting backtest consistently targets the first entry, matching get_transactions().
    pd.testing.assert_frame_equal(res.get_weights(), first.weights)
    pd.testing.assert_frame_equal(res.get_weights(filter=["long_a"]), first.weights[["long_a"]])
    pd.testing.assert_frame_equal(res.get_security_weights(), first.security_weights)
    assert list(res.get_security_weights().columns) == ["a"]
    assert list(res.get_transactions().index.get_level_values("Security")) == ["a"]

    # Explicit 0 targets the second entry whose stored name equals 0.
    pd.testing.assert_frame_equal(res.get_weights(0), second.weights)
    pd.testing.assert_frame_equal(res.get_weights(0, filter=["long_b"]), second.weights[["long_b"]])
    pd.testing.assert_frame_equal(res.get_security_weights(0), second.security_weights)
    assert list(res.get_security_weights(0).columns) == ["b"]
    assert list(res.get_transactions(0).index.get_level_values("Security")) == ["b"]

    first.stats.display_monthly_returns()
    first_monthly = capsys.readouterr().out
    second.stats.display_monthly_returns()
    second_monthly = capsys.readouterr().out
    assert first_monthly != second_monthly

    res.display_monthly_returns()
    assert capsys.readouterr().out == first_monthly
    res.display_monthly_returns(0)
    assert capsys.readouterr().out == second_monthly

    try:
        _, ((ax_w1, ax_sw1), (ax_w2, ax_sw2)) = plt.subplots(2, 2)
        res.plot_weights(ax=ax_w1)
        res.plot_security_weights(ax=ax_sw1)
        assert [line.get_label() for line in ax_w1.get_lines()] == list(first.weights.columns)
        assert [line.get_label() for line in ax_sw1.get_lines()] == ["a"]

        res.plot_weights(0, ax=ax_w2)
        res.plot_security_weights(0, ax=ax_sw2)
        assert [line.get_label() for line in ax_w2.get_lines()] == list(second.weights.columns)
        assert [line.get_label() for line in ax_sw2.get_lines()] == ["b"]

        res.plot_histogram()
        hist_default = plt.gca()
        assert hist_default.get_title() == f"{first.name} Return Histogram"
        default_centers = [p.get_x() + p.get_width() / 2 for p in hist_default.patches if p.get_height() > 0]
        assert default_centers and all(center > 0 for center in default_centers)

        res.plot_histogram(0)
        hist_zero = plt.gca()
        assert hist_zero.get_title() == f"{second.name} Return Histogram"
        zero_centers = [p.get_x() + p.get_width() / 2 for p in hist_zero.patches if p.get_height() > 0]
        assert zero_centers and all(center < 0 for center in zero_centers)
    finally:
        plt.close("all")

    # Explicit None is not remapped to the default sentinel.
    with pytest.raises(KeyError):
        res.get_weights(None)
    with pytest.raises(AttributeError):
        res.display_monthly_returns(None)
    with pytest.raises(AttributeError):
        res.plot_histogram(None)

    for method_name in (
        "display_monthly_returns",
        "get_weights",
        "plot_weights",
        "get_security_weights",
        "plot_security_weights",
        "plot_histogram",
    ):
        default = inspect.signature(getattr(bt.backtest.Result, method_name)).parameters["backtest"].default
        assert default is not None
        assert default != 0
        assert "0x" not in repr(default)


@pytest.mark.parametrize(
    ("names", "query", "expected_index"),
    [
        pytest.param((20, 60), 20, 0, id="out-of-range-first-int"),
        pytest.param((20, 60), 60, 1, id="out-of-range-second-int"),
        pytest.param((20, 60), np.int64(20), 0, id="out-of-range-numpy-int"),
        pytest.param((20, 60), 0, 0, id="positional-fallback-with-int-name"),
        pytest.param((1, "other"), 1, 0, id="colliding-int"),
        pytest.param((1, 0), 0, 1, id="swapped-zero-int"),
    ],
)
def test_result_display_and_plot_helpers_resolve_integer_backtest_names(names, query, expected_index, capsys):
    from matplotlib import pyplot as plt

    plt.switch_backend("Agg")
    dates = pd.date_range("2024-01-02", "2024-03-29", freq="B")
    data = pd.DataFrame(
        {
            "a": np.linspace(100.0, 120.0, len(dates)),
            "b": np.linspace(100.0, 80.0, len(dates)),
        },
        index=dates,
    )
    first = bt.Backtest(
        bt.Strategy("long_a", [bt.algos.RunOnce(), bt.algos.WeighSpecified(a=1.0), bt.algos.Rebalance()]),
        data,
        name=names[0],
        progress_bar=False,
    )
    second = bt.Backtest(
        bt.Strategy("long_b", [bt.algos.RunOnce(), bt.algos.WeighSpecified(b=1.0), bt.algos.Rebalance()]),
        data,
        name=names[1],
        progress_bar=False,
    )
    res = bt.run(first, second)
    expected_backtest = (first, second)[expected_index]
    other_backtest = (second, first)[expected_index]
    expected_security = ("a", "b")[expected_index]

    res.display_monthly_returns(query)
    actual_monthly = capsys.readouterr().out
    expected_backtest.stats.display_monthly_returns()
    expected_monthly = capsys.readouterr().out
    other_backtest.stats.display_monthly_returns()
    other_monthly = capsys.readouterr().out
    assert actual_monthly == expected_monthly
    assert actual_monthly != other_monthly

    mdd = res.get_monthly_max_drawdown()
    assert list(mdd.index) == list(names)
    assert mdd.loc[first.name] == pytest.approx(first.stats.monthly_prices.calc_max_drawdown())
    assert mdd.loc[second.name] == pytest.approx(second.stats.monthly_prices.calc_max_drawdown())
    assert mdd.loc[first.name] == pytest.approx(0.0)
    assert mdd.loc[second.name] < -0.05

    try:
        _, (ax_w, ax_sw) = plt.subplots(1, 2)
        res.plot_weights(query, ax=ax_w)
        res.plot_security_weights(query, ax=ax_sw)
        assert [line.get_label() for line in ax_w.get_lines()] == list(expected_backtest.weights.columns)
        assert [line.get_label() for line in ax_sw.get_lines()] == [expected_security]

        res.plot_histogram(query)
        hist_ax = plt.gca()
        assert hist_ax.get_title() == f"{expected_backtest.name} Return Histogram"
        nonzero_centers = [p.get_x() + p.get_width() / 2 for p in hist_ax.patches if p.get_height() > 0]
        assert nonzero_centers
        if expected_index == 0:
            assert all(center > 0 for center in nonzero_centers)
        else:
            assert all(center < 0 for center in nonzero_centers)
    finally:
        plt.close("all")


def test_result_statistics_helpers_respect_subclass_lookup(capsys):
    class RedirectedResult(bt.backtest.Result):
        def __getitem__(self, key):
            if key == "first":
                key = "second"
            return super().__getitem__(key)

    dates = pd.date_range("2024-01-02", "2024-03-29", freq="B")
    prices = pd.DataFrame({"a": np.linspace(100.0, 80.0, len(dates))}, index=dates)
    first = bt.Backtest(bt.Strategy("first"), prices)
    stack = [bt.algos.RunOnce(), bt.algos.WeighSpecified(a=1.0), bt.algos.Rebalance()]
    second = bt.Backtest(bt.Strategy("second", stack), prices)
    bt.run(first, second)
    result = RedirectedResult(first, second)

    result.display_monthly_returns("first")
    redirected = capsys.readouterr().out
    second.stats.display_monthly_returns()
    assert redirected == capsys.readouterr().out
    assert result.get_monthly_max_drawdown()["first"] < -0.05


def test_result_subclasses_resolve_integer_backtest_names(capsys):
    from matplotlib import pyplot as plt

    plt.switch_backend("Agg")
    dates = pd.date_range("2024-01-02", "2024-03-29", freq="B")
    data = pd.DataFrame(
        {
            "a": np.linspace(100.0, 120.0, len(dates)),
            "b": np.linspace(100.0, 80.0, len(dates)),
        },
        index=dates,
    )

    # RandomBenchmarkResult: base named 1 must not resolve to control random_0 at position 1.
    base = bt.Backtest(
        bt.Strategy("base", [bt.algos.RunOnce(), bt.algos.WeighSpecified(a=1.0), bt.algos.Rebalance()]),
        data,
        name=1,
        progress_bar=False,
    )
    random_res = bt.backtest.benchmark_random(base, bt.Strategy("cash"), nsim=2)
    pd.testing.assert_frame_equal(random_res.get_security_weights(), base.security_weights)
    pd.testing.assert_frame_equal(random_res.get_security_weights(1), base.security_weights)
    assert list(random_res.get_security_weights(1).columns) == ["a"]
    random_res.display_monthly_returns(1)
    actual_random_monthly = capsys.readouterr().out
    base.stats.display_monthly_returns()
    expected_random_monthly = capsys.readouterr().out
    assert actual_random_monthly == expected_random_monthly
    assert random_res.get_monthly_max_drawdown().loc[1] == pytest.approx(base.stats.monthly_prices.calc_max_drawdown())

    # RenormalizedFixedIncomeResult: integer backtest names resolve by name.
    fi_data = pd.DataFrame(
        {
            "a": np.linspace(1.0, 1.08, len(dates)),
            "b": np.linspace(1.0, 0.94, len(dates)),
        },
        index=dates,
    )
    fi_first = bt.Backtest(
        bt.FixedIncomeStrategy(
            "fi_a",
            [bt.algos.RunOnce(), bt.algos.SetNotional("notional"), bt.algos.WeighSpecified(a=1.0), bt.algos.Rebalance()],
            children=[bt.FixedIncomeSecurity("a")],
        ),
        fi_data,
        name=20,
        initial_capital=0.0,
        additional_data={"notional": pd.Series(1000.0, index=dates)},
        progress_bar=False,
    )
    fi_second = bt.Backtest(
        bt.FixedIncomeStrategy(
            "fi_b",
            [bt.algos.RunOnce(), bt.algos.SetNotional("notional"), bt.algos.WeighSpecified(b=1.0), bt.algos.Rebalance()],
            children=[bt.FixedIncomeSecurity("b")],
        ),
        fi_data,
        name=60,
        initial_capital=0.0,
        additional_data={"notional": pd.Series(1000.0, index=dates)},
        progress_bar=False,
    )
    bt.run(fi_first, fi_second)
    renorm_res = bt.backtest.RenormalizedFixedIncomeResult({20: 1000.0, 60: 1000.0}, fi_first, fi_second)
    pd.testing.assert_frame_equal(renorm_res.get_security_weights(), fi_first.security_weights)
    pd.testing.assert_frame_equal(renorm_res.get_security_weights(20), fi_first.security_weights)
    pd.testing.assert_frame_equal(renorm_res.get_security_weights(60), fi_second.security_weights)
    renorm_res.display_monthly_returns(20)
    renorm_20_monthly = capsys.readouterr().out
    renorm_res.display_monthly_returns(60)
    renorm_60_monthly = capsys.readouterr().out
    assert renorm_20_monthly != renorm_60_monthly
    assert renorm_res.get_monthly_max_drawdown().loc[20] == pytest.approx(0.0)
    assert renorm_res.get_monthly_max_drawdown().loc[60] < 0.0
    try:
        renorm_res.plot_histogram(60)
        assert plt.gca().get_title() == "60 Return Histogram"
    finally:
        plt.close("all")


def test_result_default_sentinel_identity_integer_backtest():
    import copy
    import inspect
    import pickle

    default = inspect.signature(bt.backtest.Result.get_security_weights).parameters["backtest"].default
    assert default is bt.backtest._DEFAULT_BACKTEST
    assert type(default)() is default
    assert copy.copy(default) is default
    assert copy.deepcopy(default) is default
    assert pickle.HIGHEST_PROTOCOL >= 5
    for protocol in range(pickle.HIGHEST_PROTOCOL + 1):
        assert pickle.loads(pickle.dumps(default, protocol=protocol)) is default


@pytest.mark.parametrize(
    "names",
    [
        pytest.param((1, "other"), id="int-first"),
        pytest.param(("first", 0), id="int-zero-second"),
    ],
)
def test_result_default_sentinel_roundtrip_forwarding_integer_backtest(names, capsys):
    import copy
    import inspect
    import pickle
    from matplotlib import pyplot as plt

    plt.switch_backend("Agg")
    dates = pd.date_range("2024-01-02", "2024-03-29", freq="B")
    data = pd.DataFrame(
        {
            "a": np.linspace(100.0, 120.0, len(dates)),
            "b": np.linspace(100.0, 80.0, len(dates)),
        },
        index=dates,
    )
    first = bt.Backtest(
        bt.Strategy("long_a", [bt.algos.RunOnce(), bt.algos.WeighSpecified(a=1.0), bt.algos.Rebalance()]),
        data,
        name=names[0],
        progress_bar=False,
    )
    second = bt.Backtest(
        bt.Strategy("long_b", [bt.algos.RunOnce(), bt.algos.WeighSpecified(b=1.0), bt.algos.Rebalance()]),
        data,
        name=names[1],
        progress_bar=False,
    )
    res = bt.run(first, second)

    first.stats.display_monthly_returns()
    first_monthly = capsys.readouterr().out
    second.stats.display_monthly_returns()
    second_monthly = capsys.readouterr().out
    assert first_monthly != second_monthly

    protocols = tuple(range(pickle.HIGHEST_PROTOCOL + 1))

    def _roundtrip_calls(fn):
        sig = inspect.signature(fn)
        default = sig.parameters["backtest"].default
        bound = sig.bind()
        bound.apply_defaults()

        # Direct sentinel copy/deepcopy/pickle values (positional and keyword)
        yield (copy.copy(default),), {}
        yield (copy.deepcopy(default),), {}
        yield (), {"backtest": copy.copy(default)}
        yield (), {"backtest": copy.deepcopy(default)}
        for proto in protocols:
            rt_default = pickle.loads(pickle.dumps(default, protocol=proto))
            yield (rt_default,), {}
            yield (), {"backtest": rt_default}

        # BoundArguments copy/deepcopy/pickle forwarding
        for rt_bound in (
            copy.copy(bound),
            copy.deepcopy(bound),
            *(pickle.loads(pickle.dumps(bound, protocol=proto)) for proto in protocols),
        ):
            yield rt_bound.args, rt_bound.kwargs

        # Signature copy/deepcopy/pickle then bind + apply_defaults
        for rt_sig in (
            copy.copy(sig),
            copy.deepcopy(sig),
            *(pickle.loads(pickle.dumps(sig, protocol=proto)) for proto in protocols),
        ):
            rt_bound = rt_sig.bind()
            rt_bound.apply_defaults()
            yield rt_bound.args, rt_bound.kwargs

    for args, kwargs in _roundtrip_calls(res.get_weights):
        pd.testing.assert_frame_equal(res.get_weights(*args, **kwargs), first.weights)

    for args, kwargs in _roundtrip_calls(res.get_security_weights):
        sec_weights = res.get_security_weights(*args, **kwargs)
        pd.testing.assert_frame_equal(sec_weights, first.security_weights)
        assert list(sec_weights.columns) == ["a"]

    for args, kwargs in _roundtrip_calls(res.display_monthly_returns):
        res.display_monthly_returns(*args, **kwargs)
        assert capsys.readouterr().out == first_monthly

    try:
        _, (ax_w, ax_sw) = plt.subplots(1, 2)
        for args, kwargs in _roundtrip_calls(res.plot_weights):
            ax_w.clear()
            res.plot_weights(*args, **{**kwargs, "ax": ax_w})
            assert [line.get_label() for line in ax_w.get_lines()] == list(first.weights.columns)

        for args, kwargs in _roundtrip_calls(res.plot_security_weights):
            ax_sw.clear()
            res.plot_security_weights(*args, **{**kwargs, "ax": ax_sw})
            assert [line.get_label() for line in ax_sw.get_lines()] == ["a"]

        for args, kwargs in _roundtrip_calls(res.plot_histogram):
            res.plot_histogram(*args, **kwargs)
            hist_ax = plt.gca()
            assert hist_ax.get_title() == f"{first.name} Return Histogram"
            centers = [p.get_x() + p.get_width() / 2 for p in hist_ax.patches if p.get_height() > 0]
            assert centers and all(center > 0 for center in centers)
            plt.close(hist_ax.figure)
    finally:
        plt.close("all")
