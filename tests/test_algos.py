from __future__ import division
from datetime import datetime, timedelta
from typing import ClassVar
from unittest import mock
import warnings

import numpy as np
import pandas as pd
import pytest
import random
import pickle

import bt
import bt.algos as algos


def test_algo_name():
    class TestAlgo(algos.Algo):
        pass

    actual = TestAlgo()

    assert actual.name == "TestAlgo"


class DummyAlgo(algos.Algo):
    def __init__(self, return_value=True):
        self.return_value = return_value
        self.called = False

    def __call__(self, target):
        self.called = True
        return self.return_value


def test_algo_stack():
    algo1 = DummyAlgo(return_value=True)
    algo2 = DummyAlgo(return_value=False)
    algo3 = DummyAlgo(return_value=True)

    target = mock.MagicMock()

    stack = bt.AlgoStack(algo1, algo2, algo3)

    actual = stack(target)
    assert not actual
    assert algo1.called
    assert algo2.called
    assert not algo3.called


def test_print_temp_data():
    target = mock.MagicMock()
    target.temp = {}
    target.temp["selected"] = ["c1", "c2"]
    target.temp["weights"] = [0.5, 0.5]

    algo = algos.PrintTempData()
    assert algo(target)

    algo = algos.PrintTempData("Selected: {selected}")
    assert algo(target)


def test_print_info():
    target = bt.Strategy("s", [])
    target.temp = {}

    algo = algos.PrintInfo()
    assert algo(target)

    algo = algos.PrintInfo("{now}: {name}")
    assert algo(target)


def test_run_once():
    algo = algos.RunOnce()
    assert algo(None)
    assert not algo(None)
    assert not algo(None)


def test_run_period():
    target = mock.MagicMock()

    dts = pd.date_range("2010-01-01", periods=35)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100)

    algo = algos.RunPeriod()

    # adds the initial day
    backtest = bt.Backtest(bt.Strategy("", [algo]), data)
    target.data = backtest.data
    dts = target.data.index

    target.now = None
    assert not algo(target)

    # run on first date
    target.now = dts[0]
    assert not algo(target)

    # run on first supplied date
    target.now = dts[1]
    assert algo(target)

    # run on last date
    target.now = dts[len(dts) - 1]
    assert not algo(target)

    algo = algos.RunPeriod(
        run_on_first_date=False, run_on_end_of_period=True, run_on_last_date=True
    )

    # adds the initial day
    backtest = bt.Backtest(bt.Strategy("", [algo]), data)
    target.data = backtest.data
    dts = target.data.index

    # run on first date
    target.now = dts[0]
    assert not algo(target)

    # first supplied date
    target.now = dts[1]
    assert not algo(target)

    # run on last date
    target.now = dts[len(dts) - 1]
    assert algo(target)

    # date not in index
    target.now = datetime(2009, 2, 15)
    assert not algo(target)


@pytest.mark.parametrize(
    "scheduler,dates",
    [
        (algos.RunDaily, ["2024-01-30 09:00", "2024-01-30 16:00", "2024-01-31 09:00"]),
        (algos.RunWeekly, ["2015-12-31", "2016-01-01", "2016-01-04"]),
        (algos.RunMonthly, ["2024-01-30", "2024-01-31", "2024-02-01"]),
        (algos.RunQuarterly, ["2024-03-27", "2024-03-28", "2024-04-01"]),
        (algos.RunYearly, ["2023-12-28", "2023-12-29", "2024-01-02"]),
    ],
)
@pytest.mark.parametrize(
    "last,end,expected",
    [
        (False, False, [False, False]),
        (True, False, [True, True]),
        (None, False, [False, True]),
        (False, True, [False, False]),
        (True, True, [True, True]),
        (None, True, [False, False]),
    ],
)
@pytest.mark.parametrize("timezone", [None, "America/New_York"])
def test_run_period_last_date_policy(scheduler, dates, last, end, expected, timezone):
    # Two supplied bars end within a period; the third starts the next one.
    # The weekly pair spans New Year within the same ISO week.
    data = pd.DataFrame({"asset": 100.0}, index=pd.DatetimeIndex(dates, tz=timezone))
    actual = []
    for stop in [2, 3]:
        backtest = bt.Backtest(bt.Strategy("s"), data.iloc[:stop])
        target = mock.Mock(data=backtest.data, now=data.index[stop - 1])
        algo = scheduler(run_on_first_date=False, run_on_end_of_period=end, run_on_last_date=last)
        actual.append(algo(target))
    assert actual == expected


@pytest.mark.parametrize("first", [False, True])
@pytest.mark.parametrize("last", [False, True, None])
@pytest.mark.parametrize("end", [False, True])
def test_run_period_single_supplied_date_keeps_first_date_precedence(first, last, end):
    data = pd.DataFrame({"asset": [100.0]}, index=pd.to_datetime(["2024-02-01"]))
    backtest = bt.Backtest(bt.Strategy("s"), data)
    target = mock.Mock(data=backtest.data, now=data.index[0])
    algo = algos.RunMonthly(run_on_first_date=first, run_on_end_of_period=end, run_on_last_date=last)
    assert algo(target) is first


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("last,expected_units", [(False, 0), (True, 10), (None, 10)])
def test_run_period_last_boundary_rebalance(nested, last, expected_units):
    class RecordDates(bt.Algo):
        def __init__(self):
            self.dates = []

        def __call__(self, target):
            self.dates.append(target.now)
            return True

    dates = pd.to_datetime(["2024-01-29", "2024-01-30", "2024-01-31", "2024-02-01"])
    data = pd.DataFrame({"asset": 100.0}, index=dates)
    strategy = bt.Strategy(
        "sleeve",
        [algos.RunMonthly(run_on_first_date=False, run_on_last_date=last), RecordDates(), algos.WeighSpecified(asset=1), algos.Rebalance()],
    )
    if nested:
        strategy = bt.Strategy(
            "root", [algos.RunOnce(), algos.SelectThese(["sleeve"]), algos.WeighEqually(), algos.Rebalance()], children=[strategy]
        )
    backtest = bt.Backtest(strategy, data, initial_capital=1000.0, progress_bar=False)
    backtest.run()

    node = backtest.strategy["sleeve"] if nested else backtest.strategy
    assert node.stack.algos[1].dates == ([dates[-1]] if expected_units else [])
    # A single all-in rebalance at price 100 buys ten units from 1000 cash.
    asset = node.children.get("asset")
    assert (asset.position if asset is not None else 0) == expected_units
    assert node.capital == 1000.0 - 100.0 * expected_units
    assert backtest.strategy.value == 1000.0


def test_run_daily():
    target = mock.MagicMock()

    dts = pd.date_range("2010-01-01", periods=35)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100)

    algo = algos.RunDaily()

    # adds the initial day
    backtest = bt.Backtest(bt.Strategy("", [algo]), data)
    target.data = backtest.data

    target.now = dts[1]
    assert algo(target)


@pytest.mark.parametrize(
    "dates,expected_start,expected_end",
    [
        (pd.date_range("2015-12-28", periods=9), "2016-01-04", "2016-01-03"),
        (pd.date_range("2018-12-28", periods=9), "2018-12-31", "2018-12-30"),
        (
            pd.to_datetime(["2018-12-27", "2018-12-28", "2018-12-31", "2019-01-02", "2019-01-03"]),
            "2018-12-31",
            "2018-12-28",
        ),
    ],
)
@pytest.mark.parametrize("run_on_end_of_period", [False, True])
@pytest.mark.parametrize("timezone", [None, "America/New_York"])
def test_run_weekly_does_not_split_an_iso_week_at_new_year(
    dates, expected_start, expected_end, run_on_end_of_period, timezone
):
    class RecordDates(bt.Algo):
        def __init__(self):
            self.dates = []

        def __call__(self, target):
            self.dates.append(target.now)
            return True

    data = pd.DataFrame({"asset": 100.0}, index=dates.tz_localize(timezone))
    strategy = bt.Strategy(
        "weekly",
        [
            algos.RunWeekly(
                run_on_first_date=False,
                run_on_end_of_period=run_on_end_of_period,
            ),
            RecordDates(),
        ],
    )
    backtest = bt.Backtest(strategy, data)
    backtest.run()

    expected = expected_end if run_on_end_of_period else expected_start
    assert backtest.strategy.stack.algos[1].dates == [pd.Timestamp(expected, tz=timezone)]


def test_run_weekly():
    dts = pd.date_range("2010-01-01", periods=367)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100)

    target = mock.MagicMock()
    target.data = data

    algo = algos.RunWeekly()
    # adds the initial day
    backtest = bt.Backtest(bt.Strategy("", [algo]), data)
    target.data = backtest.data

    # end of week
    target.now = dts[2]
    assert not algo(target)

    # new week
    target.now = dts[3]
    assert algo(target)

    algo = algos.RunWeekly(
        run_on_first_date=False, run_on_end_of_period=True, run_on_last_date=True
    )
    # adds the initial day
    backtest = bt.Backtest(bt.Strategy("", [algo]), data)
    target.data = backtest.data

    # end of week
    target.now = dts[2]
    assert algo(target)

    # new week
    target.now = dts[3]
    assert not algo(target)

    dts = pd.DatetimeIndex(
        [datetime(2016, 1, 3), datetime(2017, 1, 8), datetime(2018, 1, 7)]
    )
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100)
    # adds the initial day
    backtest = bt.Backtest(bt.Strategy("", [algo]), data)
    target.data = backtest.data

    # check next year
    target.now = dts[1]
    assert algo(target)


def test_run_monthly():
    dts = pd.date_range("2010-01-01", periods=367)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100)

    target = mock.MagicMock()
    target.data = data

    algo = algos.RunMonthly()
    # adds the initial day
    backtest = bt.Backtest(bt.Strategy("", [algo]), data)
    target.data = backtest.data

    # end of month
    target.now = dts[30]
    assert not algo(target)

    # new month
    target.now = dts[31]
    assert algo(target)

    algo = algos.RunMonthly(
        run_on_first_date=False, run_on_end_of_period=True, run_on_last_date=True
    )
    # adds the initial day
    backtest = bt.Backtest(bt.Strategy("", [algo]), data)
    target.data = backtest.data

    # end of month
    target.now = dts[30]
    assert algo(target)

    # new month
    target.now = dts[31]
    assert not algo(target)

    dts = pd.DatetimeIndex(
        [datetime(2016, 1, 3), datetime(2017, 1, 8), datetime(2018, 1, 7)]
    )
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100)
    # adds the initial day
    backtest = bt.Backtest(bt.Strategy("", [algo]), data)
    target.data = backtest.data

    # check next year
    target.now = dts[1]
    assert algo(target)


def test_run_quarterly():
    dts = pd.date_range("2010-01-01", periods=367)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100)

    target = mock.MagicMock()
    target.data = data

    algo = algos.RunQuarterly()
    # adds the initial day
    backtest = bt.Backtest(bt.Strategy("", [algo]), data)
    target.data = backtest.data

    # end of quarter
    target.now = dts[89]
    assert not algo(target)

    # new quarter
    target.now = dts[90]
    assert algo(target)

    algo = algos.RunQuarterly(
        run_on_first_date=False, run_on_end_of_period=True, run_on_last_date=True
    )
    # adds the initial day
    backtest = bt.Backtest(bt.Strategy("", [algo]), data)
    target.data = backtest.data

    # end of quarter
    target.now = dts[89]
    assert algo(target)

    # new quarter
    target.now = dts[90]
    assert not algo(target)

    dts = pd.DatetimeIndex(
        [datetime(2016, 1, 3), datetime(2017, 1, 8), datetime(2018, 1, 7)]
    )
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100)
    # adds the initial day
    backtest = bt.Backtest(bt.Strategy("", [algo]), data)
    target.data = backtest.data

    # check next year
    target.now = dts[1]
    assert algo(target)


def test_run_yearly():
    dts = pd.date_range("2010-01-01", periods=367)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100)

    target = mock.MagicMock()
    target.data = data

    algo = algos.RunYearly()
    # adds the initial day
    backtest = bt.Backtest(bt.Strategy("", [algo]), data)
    target.data = backtest.data

    # end of year
    target.now = dts[364]
    assert not algo(target)

    # new year
    target.now = dts[365]
    assert algo(target)

    algo = algos.RunYearly(
        run_on_first_date=False, run_on_end_of_period=True, run_on_last_date=True
    )
    # adds the initial day
    backtest = bt.Backtest(bt.Strategy("", [algo]), data)
    target.data = backtest.data

    # end of year
    target.now = dts[364]
    assert algo(target)

    # new year
    target.now = dts[365]
    assert not algo(target)


def test_run_on_date():
    target = mock.MagicMock()
    target.now = pd.to_datetime("2010-01-01")

    algo = algos.RunOnDate("2010-01-01", "2010-01-02")
    assert algo(target)

    target.now = pd.to_datetime("2010-01-02")
    assert algo(target)

    target.now = pd.to_datetime("2010-01-03")
    assert not algo(target)


@pytest.mark.parametrize("dates", [["2010-01-01", "2010-01-02"], pd.DatetimeIndex(["2010-01-01", "2010-01-02"])])
@pytest.mark.parametrize("tz", [None, "America/New_York"])
def test_run_on_date_accepts_a_list_of_dates(dates, tz):
    target = mock.MagicMock()
    algo = algos.RunOnDate(dates)

    target.now = pd.Timestamp("2010-01-01", tz=tz)
    assert algo(target)

    target.now = pd.Timestamp("2010-01-02", tz=tz)
    assert algo(target)

    target.now = pd.Timestamp("2010-01-03", tz=tz)
    assert not algo(target)


def test_run_on_date_with_tz_aware_dates():
    target = mock.MagicMock()
    algo = algos.RunOnDate("2010-01-02")

    target.now = pd.Timestamp("2010-01-02", tz="America/New_York")
    assert algo(target)

    target.now = pd.Timestamp("2010-01-03", tz="America/New_York")
    assert not algo(target)


def test_run_on_date_refreshes_localized_schedule():
    target = mock.MagicMock()
    algo = algos.RunOnDate("2024-01-02")

    target.now = pd.Timestamp("2024-01-03", tz="UTC")
    assert not algo(target)
    algo.dates.append(pd.Timestamp("2024-01-03"))
    assert algo(target)
    algo.dates.pop()
    assert not algo(target)

    target.now = pd.Timestamp("2024-01-02", tz="America/New_York")
    assert algo(target)
    target.now = pd.Timestamp("2024-01-03", tz="America/New_York")
    assert not algo(target)
    algo.dates[0] = pd.Timestamp("2024-01-03")
    assert algo(target)


@pytest.mark.parametrize("invalid_date", ["2024-11-03 01:30", "2024-03-10 02:30"])
def test_run_on_date_matches_before_invalid_local_date(invalid_date):
    with pytest.raises(Exception) as expected:
        pd.Timestamp(invalid_date).tz_localize("America/New_York")

    target = mock.MagicMock()
    algo = algos.RunOnDate("2024-01-02", invalid_date)
    target.now = pd.Timestamp("2024-01-02", tz="America/New_York")
    assert algo(target)

    target.now = pd.Timestamp("2024-01-03", tz="America/New_York")
    with pytest.raises(type(expected.value)):
        algo(target)


def test_run_if_out_of_bounds():
    algo = algos.RunIfOutOfBounds(0.5)
    dts = pd.date_range("2010-01-01", periods=3)

    s = bt.Strategy("s")
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100)
    s.setup(data)

    s.temp["selected"] = ["c1", "c2"]
    s.temp["weights"] = {"c1": 0.5, "c2": 0.5}
    s.update(dts[0])
    s.children["c1"] = bt.core.SecurityBase("c1")
    s.children["c2"] = bt.core.SecurityBase("c2")

    s.children["c1"]._weight = 0.5
    s.children["c2"]._weight = 0.5
    assert not algo(s)

    s.children["c1"]._weight = 0.25
    s.children["c2"]._weight = 0.75
    assert not algo(s)

    s.children["c1"]._weight = 0.24
    s.children["c2"]._weight = 0.76
    assert algo(s)

    s.children["c1"]._weight = 0.75
    s.children["c2"]._weight = 0.25
    assert not algo(s)
    s.children["c1"]._weight = 0.76
    s.children["c2"]._weight = 0.24
    assert algo(s)

    s.temp["weights"] = {"c1": 0.0, "c2": 0.5}
    s.children["c1"]._weight = 0.0
    s.children["c2"]._weight = 0.5
    assert not algo(s)

    s.children["c1"]._weight = 0.2
    assert algo(s)
    s.children["c1"]._weight = -0.2
    assert algo(s)

    s.children["c1"]._weight = 0.0
    s.children["c2"]._weight = 0.9
    assert algo(s)


@pytest.mark.parametrize("route", ["specified", "specified_array", "table"])
@pytest.mark.parametrize("initial, expected", [(5051, 5000), (5049, 5049), (4949, 5000), (4951, 4951)])
def test_run_if_out_of_bounds_preserves_narrow_target_drift(route, initial, expected):
    """Trade beyond 1% of 5000 shares (51 shares) and hold inside it (49 shares)."""
    dates = pd.date_range("2026-01-05", periods=3)
    prices = pd.DataFrame({"A": [1.0, 1.0, 2.0]}, index=dates)
    if route == "specified":
        weights = algos.WeighSpecified(A=np.float16(0.5))
    elif route == "specified_array":
        weights = algos.WeighSpecified(A=np.array(0.5, dtype=np.float16))
    else:
        weights = algos.WeighTarget(pd.DataFrame({"A": [0.5]}, index=dates[1:2], dtype=np.float16))

    def seed_position(strategy):
        if strategy.now == dates[0]:
            strategy.transact(initial, "A")
        return strategy.now == dates[1]

    strategy = bt.Strategy("s", [seed_position, weights, algos.RunIfOutOfBounds(0.01), algos.Rebalance()])
    test = bt.Backtest(strategy, prices, initial_capital=10000, integer_positions=False, progress_bar=False)
    test.run()

    assert test.strategy["A"].positions.loc[dates[1]] == pytest.approx(expected, rel=0, abs=1e-10)
    assert test.strategy.capital == pytest.approx(10000 - expected, rel=0, abs=1e-10)
    assert test.strategy.value == pytest.approx(10000 + expected, rel=0, abs=1e-10)


@pytest.mark.parametrize("cash", [np.float16(0.3), np.array(0.3, dtype=np.float16)])
def test_run_if_out_of_bounds_matches_narrow_cash_reserve(cash):
    """A fully invested slice should stay in bounds even with zero tolerance."""
    date = pd.Timestamp("2026-01-05")
    strategy = bt.Strategy("s")
    strategy.setup(pd.DataFrame({"A": [1.0]}, index=[date]))
    strategy.adjust(8192.0)
    strategy.update(date)
    strategy.temp = {"weights": {"A": np.float64(1.0)}, "cash": cash}

    # The stored reserve is exactly 2458 of 8192. A float64 weight exposes the
    # two-share error if the cash complement rounds before multiplication.
    assert algos.Rebalance()(strategy)
    assert strategy["A"].position == 5734
    assert strategy.capital == 2458
    assert not algos.RunIfOutOfBounds(0.0)(strategy)


@pytest.mark.parametrize("gap, should_trade", [(82, False), (83, True), (84, True)])
def test_run_if_out_of_bounds_preserves_narrow_cash_drift(gap, should_trade):
    """Only cash exceeds the limit. Rounding 83 units to 82 would suppress the trade."""
    date = pd.Timestamp("2026-01-05")
    strategy = bt.Strategy("s")
    strategy.setup(pd.DataFrame({"A": [1.0], "B": [1.0]}, index=[date]))
    strategy.adjust(8192.0)
    strategy.update(date)
    strategy.transact(8539, "A")
    strategy.transact(-2805 - gap, "B")
    strategy.update(date)
    strategy.temp = {"weights": {"A": np.float16(1.5), "B": np.float16(-0.5)}, "cash": np.float16(0.3)}

    # The targets are 8601 and -2867 shares. Both drifts stay inside the limit
    # while the cash balance crosses it by one unit.
    assert strategy.capital == 2458 + gap
    assert algos.RunIfOutOfBounds(82 / 8192)(strategy) is should_trade


@pytest.mark.parametrize(
    ("initial_targets", "next_targets", "current_weight", "target_weight", "should_run", "expected_position"),
    [
        pytest.param({}, {"asset": 1.0}, 0.0, 1.0, True, 10.0, id="target-only-dict"),
        pytest.param({}, pd.Series({"asset": 1.0}), 0.0, 1.0, True, 10.0, id="target-only-series"),
        pytest.param({"asset": 1.0}, {}, 1.0, 0.0, True, 0.0, id="current-only"),
        pytest.param({}, {"asset": 0.0}, 0.0, 0.0, False, 0.0, id="target-only-zero"),
    ],
)
def test_run_if_out_of_bounds_checks_names_on_either_side(
    initial_targets: object,
    next_targets: object,
    current_weight: float,
    target_weight: float,
    should_run: bool,
    expected_position: float,
):
    algo = algos.RunIfOutOfBounds(0.5)
    rebalance = algos.Rebalance()
    date = pd.Timestamp("2020-01-01")
    strategy = bt.Strategy("s")
    strategy.setup(pd.DataFrame({"asset": [100.0]}, index=[date]))
    strategy.adjust(1000.0)
    strategy.update(date)

    # Establish an optional current position before checking the next sparse target.
    strategy.temp["weights"] = initial_targets
    assert rebalance(strategy)
    strategy.temp["weights"] = next_targets

    # Missing names have weight zero; apply the documented deviation rules independently.
    if target_weight == 0:
        expected_decision = current_weight != 0
    else:
        expected_decision = abs((current_weight - target_weight) / target_weight) > 0.5
    assert bool(expected_decision) is should_run
    child_exists_before = "asset" in strategy.children
    assert algo(strategy) is should_run
    assert ("asset" in strategy.children) is child_exists_before
    assert strategy.temp["weights"] is next_targets

    # Rebalance provides the downstream position oracle for each sparse-target direction.
    assert rebalance(strategy)
    position = strategy["asset"].position if "asset" in strategy.children else 0.0
    assert position == expected_position


@pytest.mark.parametrize(
    ("cash", "expected_position"),
    [
        pytest.param(0.0, 10.0, id="fully-invested"),
        pytest.param(0.5, 5.0, id="partly-invested"),
        pytest.param(1.0, 0.0, id="all-cash"),
    ],
)
def test_cash_targets_are_idempotent_and_in_bounds(cash: float, expected_position: float):
    date = pd.Timestamp("2020-01-01")
    strategy = bt.Strategy("s")
    strategy.setup(pd.DataFrame({"asset": [100.0]}, index=[date]))
    strategy.adjust(1000.0)
    strategy.update(date)
    strategy.temp["weights"] = {"asset": 1.0}
    strategy.temp["cash"] = cash

    rebalance = algos.Rebalance()
    gate = algos.RunIfOutOfBounds(0.01)

    # Full value is the independent base; cash scales the investable-slice target.
    assert rebalance(strategy)
    position = strategy["asset"].position if "asset" in strategy.children else 0.0
    outlay = strategy["asset"].outlays.loc[date] if "asset" in strategy.children else 0.0
    assert position == expected_position
    assert strategy.capital == pytest.approx(1000.0 * cash)
    assert strategy.value == pytest.approx(1000.0)
    assert not gate(strategy)

    # Reapplying unchanged targets must preserve allocation and transaction history.
    assert rebalance(strategy)
    position = strategy["asset"].position if "asset" in strategy.children else 0.0
    assert position == expected_position
    assert strategy.capital == pytest.approx(1000.0 * cash)
    assert strategy.value == pytest.approx(1000.0)
    assert not gate(strategy)
    if "asset" in strategy.children:
        assert strategy["asset"].outlays.loc[date] == outlay


@pytest.mark.parametrize(
    ("weights", "cash"),
    [
        pytest.param({"asset": 0.8}, 0.5, id="child-drift"),
        pytest.param({"asset": 0.625}, 0.2, id="cash-drift"),
    ],
)
def test_run_if_out_of_bounds_detects_cash_target_drift(weights: dict[str, float], cash: float):
    date = pd.Timestamp("2020-01-01")
    strategy = bt.Strategy("s")
    strategy.setup(pd.DataFrame({"asset": [100.0]}, index=[date]))
    strategy.adjust(1000.0)
    strategy.update(date)
    strategy.temp["weights"] = {"asset": 1.0}
    strategy.temp["cash"] = 0.5
    assert algos.Rebalance()(strategy)

    strategy.temp["weights"] = weights
    strategy.temp["cash"] = cash

    # Each case isolates one allocation beyond five percent of its effective target.
    assert algos.RunIfOutOfBounds(0.05)(strategy)


def test_run_if_out_of_bounds_handles_zero_value_cash_target():
    date = pd.Timestamp("2020-01-01")
    strategy = bt.Strategy("s")
    strategy.setup(pd.DataFrame(index=[date]))
    strategy.update(date)
    strategy.temp["weights"] = {}
    strategy.temp["cash"] = 0.5

    # Zero total value and zero capital have no cash-dollar mismatch.
    assert not algos.RunIfOutOfBounds(0.01)(strategy)


@pytest.mark.parametrize("hedge_type", [bt.HedgeSecurity, bt.CouponPayingHedgeSecurity])
def test_run_if_out_of_bounds_preserves_omitted_zero_weight_hedges(hedge_type: type[bt.core.SecurityBase]):
    date = pd.Timestamp("2020-01-01")
    prices = pd.DataFrame({"hedge": [100.0]}, index=[date])
    strategy = bt.FixedIncomeStrategy("s", children=[hedge_type("hedge")])
    strategy.setup(prices, coupons=prices * 0.0)
    strategy.update(date)
    strategy["hedge"].transact(-2)
    strategy.update(date)
    assert strategy["hedge"].weight == 0.0

    # An omitted zero-notional hedge is not an economic weight deviation or a close request.
    strategy.temp["weights"] = {}
    assert not algos.RunIfOutOfBounds(0.5)(strategy)
    assert algos.Rebalance()(strategy)
    assert strategy["hedge"].position == -2


@pytest.mark.parametrize("security_type", [bt.FixedIncomeSecurity, bt.Security])
@pytest.mark.parametrize(("base", "expected"), [(100.0, False), (105.0, False), (200.0, True), (50.0, True)])
def test_run_if_out_of_bounds_fixed_income_explicit_notional(security_type, base, expected):
    date = pd.Timestamp("2020-01-01")
    strategy = bt.FixedIncomeStrategy("s", children=[security_type("a", multiplier=5), security_type("b", multiplier=5)])
    strategy.use_integer_positions(False)
    strategy.setup(pd.DataFrame(2.0, index=[date], columns=["a", "b"]))
    strategy.adjust(20000.0)
    strategy.update(date)
    strategy.temp["notional_value"] = 100.0
    strategy.temp["weights"] = {"a": 0.5, "b": 0.5}
    assert algos.Rebalance()(strategy)
    assert not algos.RunIfOutOfBounds(0.1)(strategy)

    # The mix still matches, so only the requested base can move the holdings off target.
    strategy.temp["notional_value"] = base
    assert algos.RunIfOutOfBounds(0.1)(strategy) is expected


def test_run_if_out_of_bounds_fixed_income_explicit_notional_backtest():
    dates = pd.date_range("2020-01-01", periods=4)
    strategy = bt.FixedIncomeStrategy(
        "s",
        [algos.SetNotional("notionals"), algos.WeighSpecified(a=0.5, b=0.5), algos.RunIfOutOfBounds(0.1), algos.Rebalance()],
        children=[bt.FixedIncomeSecurity("a"), bt.FixedIncomeSecurity("b")],
    )
    prices = pd.DataFrame(100.0, index=dates, columns=["a", "b"])
    notionals = pd.Series([100.0, 100.0, 200.0, 200.0], index=dates)
    backtest = bt.Backtest(strategy, prices, additional_data={"notionals": notionals}, integer_positions=False, progress_bar=False)
    backtest.run()

    # The doubled base is out of bounds, so the holdings follow it as Rebalance alone would.
    expected = pd.DataFrame({"a": [50.0, 50.0, 100.0, 100.0], "b": [50.0, 50.0, 100.0, 100.0]}, index=dates)
    pd.testing.assert_frame_equal(backtest.strategy.positions.loc[dates], expected, check_freq=False, check_names=False)


def test_run_if_out_of_bounds_allows_sparse_target_rotation():
    dates = pd.date_range("2020-01-01", periods=2)
    prices = pd.DataFrame(100.0, index=dates, columns=["A", "B"])
    targets = pd.DataFrame({"A": [np.nan, 1.0], "B": [1.0, np.nan]}, index=dates)

    def make_backtest(name: str, gate: list[bt.Algo]) -> bt.Backtest:
        strategy = bt.Strategy(
            name,
            [algos.WeighTarget("targets"), *gate, algos.Rebalance()],
        )
        return bt.Backtest(
            strategy,
            prices,
            initial_capital=1000.0,
            additional_data={"targets": targets},
            progress_bar=False,
        )

    gated = make_backtest("gated", [algos.Or([algos.RunOnce(), algos.RunIfOutOfBounds(0.5)])])
    control = make_backtest("control", [])
    bt.run(gated, control)

    # At a constant price, 1,000 capital independently implies a complete 10-share rotation.
    for backtest in (gated, control):
        asset_a = backtest.strategy["A"]
        asset_b = backtest.strategy["B"]
        assert asset_b.positions.loc[dates[0]] == 10.0
        assert asset_a.position == 10.0
        assert asset_b.position == 0.0
        assert asset_a.outlays.loc[dates[1]] == 1000.0
        assert asset_b.outlays.loc[dates[1]] == -1000.0


def test_run_after_date():
    target = mock.MagicMock()
    target.now = pd.to_datetime("2010-01-01")

    algo = algos.RunAfterDate("2010-01-02")
    assert not algo(target)

    target.now = pd.to_datetime("2010-01-02")
    assert not algo(target)

    target.now = pd.to_datetime("2010-01-03")
    assert algo(target)


def test_run_after_date_with_tz_aware_dates():
    target = mock.MagicMock()
    algo = algos.RunAfterDate("2010-01-02")

    target.now = pd.Timestamp("2010-01-02", tz="America/New_York")
    assert not algo(target)

    target.now = pd.Timestamp("2010-01-03", tz="America/New_York")
    assert algo(target)


def test_run_after_days():
    target = mock.MagicMock()
    target.now = pd.to_datetime("2010-01-01")

    algo = algos.RunAfterDays(3)
    assert not algo(target)
    assert not algo(target)
    assert not algo(target)
    target.now = pd.to_datetime("2010-01-02")
    assert not algo(target)
    target.now = pd.to_datetime("2010-01-03")
    assert not algo(target)
    assert not algo(target)
    target.now = pd.to_datetime("2010-01-04")
    assert algo(target)
    assert algo(target)


@pytest.mark.parametrize("days", [-1, 0, 1, 3])
def test_run_after_days_counts_each_warmup_date_once(days):
    target = bt.Strategy("s")
    algo = algos.RunAfterDays(days)
    if days <= 0:
        target.now = None
        assert algo(target)
        assert algo(target)

    for offset, date in enumerate(pd.bdate_range("2024-01-01", periods=max(days, 0) + 3)):
        target.now = date
        expected = offset >= days
        for _ in range(3):
            assert algo(target) is expected


@pytest.mark.parametrize("days", [1, 3])
@pytest.mark.parametrize("nested", [False, True])
def test_run_after_days_shared_gate_preserves_warmup(days, nested):
    dates = pd.bdate_range("2024-01-01", periods=days + 2)
    data = pd.DataFrame({"asset": 100.0}, index=dates)
    gate = algos.RunAfterDays(days)
    strategy = bt.Strategy("sleeve", [algos.Or([gate, gate]), algos.WeighSpecified(asset=1), algos.Rebalance()])
    if nested:
        strategy = bt.Strategy("root", [algos.RunOnce(), algos.WeighSpecified(sleeve=1), algos.Rebalance()], children=[strategy])
    backtest = bt.Backtest(strategy, data, initial_capital=1000.0, progress_bar=False)
    backtest.run()

    node = backtest.strategy["sleeve"] if nested else backtest.strategy
    expected = pd.Series([0.0] * days + [10.0, 10.0], index=dates, name="position")
    pd.testing.assert_series_equal(node["asset"].positions.loc[dates], expected, check_freq=False)
    assert node.capital == 0.0
    assert backtest.strategy.value == 1000.0


def test_set_notional():
    algo = algos.SetNotional("notional")

    s = bt.FixedIncomeStrategy("s")

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100.0)
    notional = pd.Series(index=dts[:2], data=[1e6, 5e6])

    s.setup(data, notional=notional)

    s.update(dts[0])
    assert algo(s)
    assert s.temp["notional_value"] == 1e6

    s.update(dts[1])
    assert algo(s)
    assert s.temp["notional_value"] == 5e6

    s.update(dts[2])
    assert not algo(s)


@pytest.mark.parametrize(
    ("price_tz", "notional_tz"),
    [(None, None), ("America/New_York", None), ("America/New_York", "America/New_York")],
    ids=["naive", "naive-notional", "aware-notional"],
)
def test_set_notional_reads_naive_dates_in_backtest_timezone(price_tz, notional_tz):
    dates = pd.date_range("2024-06-03", periods=3)
    data = pd.DataFrame(100.0, index=dates.tz_localize(price_tz), columns=["c1"])
    notional = pd.Series([1e6, 5e6], index=dates[:2].tz_localize(notional_tz))
    algo = algos.SetNotional("notional")
    s = bt.FixedIncomeStrategy("s")
    s.setup(data, notional=notional)

    s.update(data.index[1])
    assert algo(s)
    assert s.temp["notional_value"] == 5e6

    s.update(data.index[2])
    assert not algo(s)


def test_rebalance():
    algo = algos.Rebalance()

    s = bt.Strategy("s")

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100)

    s.setup(data)
    s.adjust(1000)
    s.update(dts[0])

    s.temp["weights"] = {"c1": 1}
    assert algo(s)
    assert s.value == 1000
    assert s.capital == 0
    c1 = s["c1"]
    assert c1.value == 1000
    assert c1.position == 10
    assert c1.weight == pytest.approx(1.0)

    s.temp["weights"] = {"c2": 1}

    assert algo(s)
    assert s.value == 1000
    assert s.capital == 0
    c2 = s["c2"]
    assert c1.value == 0
    assert c1.position == 0
    assert c1.weight == 0
    assert c2.value == 1000
    assert c2.position == 10
    assert c2.weight == pytest.approx(1.0)


def test_rebalance_uses_current_price_for_stale_explicit_child():
    dates = pd.date_range("2020-01-01", periods=2)
    data = pd.DataFrame({"asset": [np.nan, 100.0]}, index=dates)
    strategy = bt.Strategy("strategy", children=[bt.Security("asset")])
    strategy.setup(data)
    strategy.adjust(1000.0)
    strategy.update(dates[0])
    strategy.update(dates[1])
    security = strategy["asset"]

    # Zero-position children stay on the bootstrap row until allocation.
    assert security.now == dates[0]
    assert pd.isna(security._price)
    strategy.temp["weights"] = {"asset": 1.0}

    assert algos.Rebalance()(strategy)
    assert security.now == dates[1]
    assert security.price == 100.0
    assert security.position == 10.0


@pytest.mark.parametrize(
    ("resolution", "invalid_price"),
    [
        pytest.param("existing", 0.0, id="existing-zero"),
        pytest.param("lazy", np.nan, id="lazy-nan"),
        pytest.param("default", None, id="default-missing"),
        pytest.param("existing", np.inf, id="existing-positive-infinity"),
        pytest.param("existing", -np.inf, id="existing-negative-infinity"),
        pytest.param("lazy", np.inf, id="lazy-positive-infinity"),
        pytest.param("lazy", -np.inf, id="lazy-negative-infinity"),
        pytest.param("default", np.inf, id="default-positive-infinity"),
        pytest.param("default", -np.inf, id="default-negative-infinity"),
    ],
)
def test_rebalance_invalid_direct_target_preserves_state(
    resolution, invalid_price
):
    dates = pd.date_range("2020-01-01", periods=2)
    data = pd.DataFrame({"held": [100.0, 100.0], "valid": [100.0, 100.0]}, index=dates)
    children = [bt.Security("held"), bt.Security("valid")]
    if invalid_price is not None:
        data["invalid"] = [100.0, invalid_price]
        children.append(bt.Security("invalid", lazy_add=resolution == "lazy"))

    # Default creation needs the full universe rather than a restricted child list.
    strategy = bt.Strategy("strategy", children=None if resolution == "default" else children)
    strategy.setup(data)
    strategy.adjust(1000.0)
    strategy.update(dates[0])
    strategy.allocate(200.0, "held")
    strategy.update(dates[0])
    # Idle children refresh the later price only when allocation reaches them.
    strategy.update(dates[1])
    # A valid first target and omitted holding expose any mutation before rejection.
    strategy.temp["weights"] = {"valid": 0.5, "invalid": 0.5}

    # Child resolution, portfolio state, and histories must remain exact.
    before_children = tuple(strategy.children)
    before_lazy_children = tuple(strategy._lazy_children)
    before_positions = {
        name: child.position for name, child in strategy.children.items()
    }
    # Reading positions/outlays would refresh an idle child's invalid price.
    before_histories = {
        name: child.data.copy() for name, child in strategy.children.items()
    }
    before_capital = strategy.capital
    before_value = strategy.value
    before_weights = strategy.temp["weights"].copy()
    before_stale = strategy.root.stale

    with pytest.raises(ValueError) as error:
        algos.Rebalance()(strategy)

    assert tuple(strategy.children) == before_children
    assert tuple(strategy._lazy_children) == before_lazy_children
    assert {
        name: child.position for name, child in strategy.children.items()
    } == before_positions
    assert strategy.capital == before_capital
    assert strategy.value == before_value
    assert strategy.temp["weights"] == before_weights
    assert strategy.root.stale == before_stale
    for name, history in before_histories.items():
        pd.testing.assert_frame_equal(strategy[name].data, history)
    assert "Cannot allocate capital to invalid" in str(error.value)


@pytest.mark.parametrize(
    ("resolution", "invalid_price"),
    [
        pytest.param("lazy", np.nan, id="lazy-nan"),
        pytest.param("lazy", None, id="lazy-missing"),
        pytest.param("existing", np.inf, id="existing-positive-infinity"),
        pytest.param("existing", -np.inf, id="existing-negative-infinity"),
        pytest.param("lazy", np.inf, id="lazy-positive-infinity"),
        pytest.param("lazy", -np.inf, id="lazy-negative-infinity"),
    ],
)
def test_rebalance_invalid_fixed_income_target_preserves_state(resolution, invalid_price):
    dates = pd.date_range("2020-01-01", periods=2)
    data = pd.DataFrame(
        {"held": [100.0, 100.0], "valid": [100.0, 100.0], "invalid": [100.0, invalid_price]}, index=dates
    )
    if invalid_price is None:
        data = data.drop(columns="invalid")
    strategy = bt.FixedIncomeStrategy(
        "strategy",
        children=[
            bt.FixedIncomeSecurity("held"),
            bt.FixedIncomeSecurity("valid"),
            bt.FixedIncomeSecurity("invalid", lazy_add=resolution == "lazy"),
        ],
    )
    strategy.setup(data)
    strategy.update(dates[0])
    strategy.transact(2.0, "held")
    strategy.update(dates[0])
    strategy.update(dates[1])
    # Quantity-notional targets use transact but share the direct-price gate.
    strategy.temp["notional_value"] = 1000.0
    strategy.temp["weights"] = {"valid": 0.5, "invalid": 0.5}

    # Preserve both quantity-notional and market-value state on rejection.
    before_children = tuple(strategy.children)
    before_lazy_children = tuple(strategy._lazy_children)
    before_positions = {
        name: child.position for name, child in strategy.children.items()
    }
    before_capital = strategy.capital
    before_value = strategy.value
    before_notional_value = strategy.notional_value

    with pytest.raises(ValueError) as error:
        algos.Rebalance()(strategy)

    assert tuple(strategy.children) == before_children
    assert tuple(strategy._lazy_children) == before_lazy_children
    assert {
        name: child.position for name, child in strategy.children.items()
    } == before_positions
    assert strategy.capital == before_capital
    assert strategy.value == before_value
    assert strategy.notional_value == before_notional_value
    assert "Cannot allocate capital to invalid" in str(error.value)


@pytest.mark.parametrize("security_type", [bt.FixedIncomeSecurity, bt.CouponPayingSecurity])
@pytest.mark.parametrize("lazy", [False, True])
def test_rebalance_opens_zero_price_fixed_income_target(security_type, lazy):
    date = pd.Timestamp("2020-01-01")
    data = pd.DataFrame({"asset": [0.0]}, index=[date])
    strategy = bt.FixedIncomeStrategy(
        "strategy", children=[security_type("asset", lazy_add=lazy)]
    )
    strategy.setup(data, coupons=data * 0.0)
    strategy.update(date)
    strategy.temp["notional_value"] = 10.0
    strategy.temp["weights"] = {"asset": 1.0}

    assert algos.Rebalance()(strategy)
    assert strategy["asset"].position == 10.0
    assert strategy.notional_value == 10.0
    assert strategy.capital == 0.0
    assert strategy.value == 0.0


@pytest.mark.parametrize("security_type", [bt.FixedIncomeSecurity, bt.CouponPayingSecurity])
@pytest.mark.parametrize("position", [10.0, -10.0])
@pytest.mark.parametrize("target_weight", [0.0, 1e-17, 0.5, 1.5])
def test_rebalance_adjusts_zero_price_fixed_income_target(security_type, position, target_weight):
    dates = pd.date_range("2020-01-01", periods=2)
    data = pd.DataFrame({"asset": [100.0, 0.0]}, index=dates)
    strategy = bt.FixedIncomeStrategy("strategy", children=[security_type("asset")])
    strategy.setup(data, coupons=data * 0.0)
    strategy.update(dates[0])
    strategy.transact(position, "asset")
    strategy.update(dates[0])
    strategy.update(dates[1])
    before_capital = strategy.capital
    strategy.temp["notional_value"] = abs(position)
    strategy.temp["weights"] = {"asset": np.sign(position) * target_weight}

    assert algos.Rebalance()(strategy)
    expected_position = 0.0 if target_weight < 1e-16 else position * target_weight
    assert strategy["asset"].position == expected_position
    assert strategy.notional_value == abs(expected_position)
    assert strategy.capital == before_capital
    assert strategy.value == before_capital


@pytest.mark.parametrize("target_weight", [None, 0.0, 1e-17], ids=["omitted", "explicit-zero", "near-zero"])
@pytest.mark.parametrize("amount", [1000.0, -1000.0])
def test_rebalance_closes_zero_price_position(amount, target_weight):
    dates = pd.date_range("2010-01-01", periods=2)
    data = pd.DataFrame({"asset": [100.0, 0.0]}, index=dates)
    strategy = bt.Strategy("strategy", children=["asset"])
    strategy.setup(data)
    strategy.update(dates[0])
    strategy.adjust(1000.0)
    strategy.allocate(amount, "asset")
    strategy.update(dates[0])
    strategy.update(dates[1])
    security = strategy["asset"]
    initial_position = security.position
    initial_cash = strategy.capital
    initial_value = strategy.value
    # Omission and an explicit neutral target both close the live position.
    strategy.temp["weights"] = (
        {} if target_weight is None else {"asset": target_weight}
    )

    assert algos.Rebalance()(strategy)

    transactions = strategy.get_transactions()
    assert security.position == 0.0
    assert strategy.capital == initial_cash
    assert strategy.value == initial_value
    assert transactions.iloc[-1]["quantity"] == -initial_position
    assert transactions.iloc[-1]["price"] == 0.0


def test_rebalance_closes_omitted_zero_value_nested_strategy():
    dates = pd.date_range("2010-01-01", periods=2)
    data = pd.DataFrame({"asset": [100.0, 0.0]}, index=dates)
    sleeve = bt.Strategy("sleeve", children=["asset"])
    strategy = bt.Strategy("strategy", children=[sleeve])
    strategy.setup(data)
    strategy.update(dates[0])
    strategy.adjust(1000.0)
    strategy.rebalance(1.0, "sleeve")
    sleeve = strategy["sleeve"]
    sleeve.allocate(1000.0, "asset")
    strategy.update(dates[0])
    strategy.update(dates[1])
    initial_cash = strategy.capital
    initial_value = strategy.value
    strategy.temp["weights"] = {}

    assert algos.Rebalance()(strategy)

    assert sleeve["asset"].position == 0.0
    assert strategy.capital == initial_cash
    assert strategy.value == initial_value


def test_rebalance_with_commissions():
    algo = algos.Rebalance()

    s = bt.Strategy("s")
    s.set_commissions(lambda q, p: 1)

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100)

    s.setup(data)
    s.adjust(1000)
    s.update(dts[0])

    s.temp["weights"] = {"c1": 1}

    assert algo(s)
    assert s.value == 999
    assert s.capital == 99
    c1 = s["c1"]
    assert c1.value == 900
    assert c1.position == 9
    assert c1.weight == pytest.approx(900 / 999.0)

    s.temp["weights"] = {"c2": 1}

    assert algo(s)
    assert s.value == 997
    assert s.capital == 97
    c2 = s["c2"]
    assert c1.value == 0
    assert c1.position == 0
    assert c1.weight == 0
    assert c2.value == 900
    assert c2.position == 9
    assert c2.weight == pytest.approx(900.0 / 997)


def test_rebalance_scales_narrow_target_before_sizing():
    # The million-dollar base overflows float16 even though the half allocation is finite.
    dates = pd.date_range("2026-01-05", periods=2)
    prices = pd.DataFrame({"A": [10.0, 11.0]}, index=dates)
    strategy = bt.Strategy("s", [algos.RunOnce(), algos.WeighSpecified(A=np.float16(0.5)), algos.Rebalance()])
    test = bt.Backtest(strategy, prices, initial_capital=1000000, progress_bar=False)
    with np.errstate(over="raise"):
        test.run()
    assert test.strategy["A"].position == 50000
    assert test.strategy.capital == 500000
    assert test.strategy.value == 1050000


def test_rebalance_with_cash():
    algo = algos.Rebalance()

    s = bt.Strategy("s")
    s.set_commissions(lambda q, p: 1)

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100)

    s.setup(data)
    s.adjust(1000)
    s.update(dts[0])

    s.temp["weights"] = {"c1": 1}
    # set cash amount
    s.temp["cash"] = 0.5

    assert algo(s)
    assert s.value == 999
    assert s.capital == 599
    c1 = s["c1"]
    assert c1.value == 400
    assert c1.position == 4
    assert c1.weight == pytest.approx(400.0 / 999)

    s.temp["weights"] = {"c2": 1}
    # change cash amount
    s.temp["cash"] = 0.25

    assert algo(s)
    assert s.value == 997
    assert s.capital == 297
    c2 = s["c2"]
    assert c1.value == 0
    assert c1.position == 0
    assert c1.weight == 0
    assert c2.value == 700
    assert c2.position == 7
    assert c2.weight == pytest.approx(700.0 / 997)


def test_rebalance_updatecount():

    algo = algos.Rebalance()

    s = bt.Strategy("s")
    s.use_integer_positions(False)

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2", "c3", "c4", "c5"], data=100)

    s.setup(data)
    s.adjust(1000)
    s.update(dts[0])

    s.temp["weights"] = {"c1": 0.25, "c2": 0.25, "c3": 0.25, "c4": 0.25}

    update = bt.core.SecurityBase.update
    bt.core.SecurityBase._update_call_count = 0

    def side_effect(self, *args, **kwargs):
        bt.core.SecurityBase._update_call_count += 1
        return update(self, *args, **kwargs)

    with mock.patch.object(bt.core.SecurityBase, "update", side_effect) as mock_update:
        assert algo(s)

    assert s.value == 1000
    assert s.capital == 0

    # Update is called once when each weighted security is created (4)
    # and once for each security after all allocations are made (4)
    assert bt.core.SecurityBase._update_call_count == 8

    s.update(dts[1])
    s.temp["weights"] = {"c1": 0.5, "c2": 0.5}

    update = bt.core.SecurityBase.update
    bt.core.SecurityBase._update_call_count = 0

    def side_effect(self, *args, **kwargs):
        bt.core.SecurityBase._update_call_count += 1
        return update(self, *args, **kwargs)

    with mock.patch.object(bt.core.SecurityBase, "update", side_effect) as mock_update:
        assert algo(s)

    # Update is called once for each weighted security before allocation (4)
    # and once for each security after all allocations are made (4)
    assert bt.core.SecurityBase._update_call_count == 8

    s.update(dts[2])
    s.temp["weights"] = {"c1": 0.25, "c2": 0.25, "c3": 0.25, "c4": 0.25}

    update = bt.core.SecurityBase.update
    bt.core.SecurityBase._update_call_count = 0

    def side_effect(self, *args, **kwargs):
        bt.core.SecurityBase._update_call_count += 1
        return update(self, *args, **kwargs)

    with mock.patch.object(bt.core.SecurityBase, "update", side_effect) as mock_update:
        assert algo(s)

    # Update is called once for each weighted security before allocation (2)
    # and once for each security after all allocations are made (4)
    assert bt.core.SecurityBase._update_call_count == 6


def test_rebalance_fixedincome():
    algo = algos.Rebalance()
    c1 = bt.Security("c1")
    c2 = bt.CouponPayingSecurity("c2")
    s = bt.FixedIncomeStrategy("s", children=[c1, c2])

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100)
    coupons = pd.DataFrame(index=dts, columns=["c2"], data=0)
    s.setup(data, coupons=coupons)
    s.update(dts[0])
    s.temp["notional_value"] = 1000
    s.temp["weights"] = {"c1": 1}
    s.temp["cash"] = 0.5
    assert algo(s)
    assert s.value == pytest.approx(0.0)
    assert s.notional_value == 1000
    assert s.capital == -1000
    c1 = s["c1"]
    assert c1.value == 1000
    assert c1.notional_value == 1000
    assert c1.position == 10
    assert c1.weight == pytest.approx(1.0)
    assert not algos.RunIfOutOfBounds(0.01)(s)

    s.temp["weights"] = {"c2": 1}

    assert algo(s)
    assert s.value == pytest.approx(0.0)
    assert s.notional_value == 1000
    assert s.capital == -1000 * 100
    c2 = s["c2"]
    assert c1.value == 0
    assert c1.notional_value == 0
    assert c1.position == 0
    assert c1.weight == 0
    assert c2.value == 1000 * 100
    assert c2.notional_value == 1000
    assert c2.position == 1000
    assert c2.weight == pytest.approx(1.0)


@pytest.mark.parametrize("lazy_add", [False, True], ids=["explicit", "lazy"])
def test_rebalance_fixed_income_security_targets_notional(lazy_add):
    date = pd.Timestamp("2020-01-01")
    prices = pd.DataFrame({"bond": [100.0]}, index=[date])
    strategy = bt.FixedIncomeStrategy(
        "strategy",
        children=[bt.FixedIncomeSecurity("bond", multiplier=2, lazy_add=lazy_add)],
    )
    strategy.setup(prices)
    strategy.update(date)
    strategy.temp["notional_value"] = 1000.0
    strategy.temp["weights"] = {"bond": 1.0}

    # Both child-resolution paths must dispatch the target as quantity notional.
    assert algos.Rebalance()(strategy)
    security = strategy["bond"]
    assert security.fixed_income
    assert security.position == 1000.0
    assert security.notional_value == 1000.0
    assert security.value == 200000.0

    # Repeating the same Algo target must not add another transaction.
    outlays = security.outlays.copy()
    assert algos.Rebalance()(strategy)
    assert security.position == 1000.0
    pd.testing.assert_series_equal(security.outlays, outlays)


def test_select_all():
    algo = algos.SelectAll()

    s = bt.Strategy("s")

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100.0)
    data.loc[dts[1], "c1"] = np.nan
    data.loc[dts[1], "c2"] = 95
    data.loc[dts[2], "c1"] = -5

    s.setup(data)
    s.update(dts[0])

    assert algo(s)
    selected = s.temp["selected"]
    assert len(selected) == 2
    assert "c1" in selected
    assert "c2" in selected

    # make sure don't keep nan
    s.update(dts[1])

    assert algo(s)
    selected = s.temp["selected"]
    assert len(selected) == 1
    assert "c2" in selected

    # if specify include_no_data then 2
    algo2 = algos.SelectAll(include_no_data=True)

    assert algo2(s)
    selected = s.temp["selected"]
    assert len(selected) == 2
    assert "c1" in selected
    assert "c2" in selected

    # behavior on negative prices
    s.update(dts[2])

    assert algo(s)
    selected = s.temp["selected"]
    assert len(selected) == 1
    assert "c2" in selected

    algo3 = algos.SelectAll(include_negative=True)

    assert algo3(s)
    selected = s.temp["selected"]
    assert len(selected) == 2
    assert "c1" in selected
    assert "c2" in selected


def test_select_randomly_n_none():
    algo = algos.SelectRandomly(n=None)  # Behaves like SelectAll

    s = bt.Strategy("s")

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100.0)
    data.loc[dts[1], "c1"] = np.nan
    data.loc[dts[1], "c2"] = 95
    data.loc[dts[2], "c1"] = -5

    s.setup(data)
    s.update(dts[0])

    assert algo(s)
    selected = s.temp.pop("selected")
    assert len(selected) == 2
    assert "c1" in selected
    assert "c2" in selected

    # make sure don't keep nan
    s.update(dts[1])

    assert algo(s)
    selected = s.temp.pop("selected")
    assert len(selected) == 1
    assert "c2" in selected

    # if specify include_no_data then 2
    algo2 = algos.SelectRandomly(n=None, include_no_data=True)

    assert algo2(s)
    selected = s.temp.pop("selected")
    assert len(selected) == 2
    assert "c1" in selected
    assert "c2" in selected

    # behavior on negative prices
    s.update(dts[2])

    assert algo(s)
    selected = s.temp.pop("selected")
    assert len(selected) == 1
    assert "c2" in selected

    algo3 = algos.SelectRandomly(n=None, include_negative=True)

    assert algo3(s)
    selected = s.temp.pop("selected")
    assert len(selected) == 2
    assert "c1" in selected
    assert "c2" in selected


def test_select_randomly_samples_distinct_tickers():
    s = bt.Strategy("s")
    dates = pd.date_range("2010-01-01", periods=2)
    s.setup(pd.DataFrame(100.0, index=dates, columns=["a", "b"]))
    s.update(dates[0])

    assert algos.SelectThese(["a", "a", "b"])(s)
    assert algos.SelectRandomly(n=3)(s)
    assert sorted(s.temp["selected"]) == ["a", "b"]


def test_select_randomly():

    s = bt.Strategy("s")

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2", "c3"], data=100.0)
    data.loc[dts[0], "c1"] = np.nan
    data.loc[dts[0], "c2"] = 95
    data.loc[dts[0], "c3"] = -5

    s.setup(data)
    s.update(dts[0])

    algo = algos.SelectRandomly(n=1)
    assert algo(s)
    assert s.temp.pop("selected") == ["c2"]

    random.seed(1000)
    algo = algos.SelectRandomly(n=1, include_negative=True)
    assert algo(s)
    assert s.temp.pop("selected") == ["c3"]

    random.seed(1009)
    algo = algos.SelectRandomly(n=1, include_no_data=True)
    assert algo(s)
    assert s.temp.pop("selected") == ["c1"]

    random.seed(1009)
    # If selected already set, it will further filter it
    s.temp["selected"] = ["c2"]
    algo = algos.SelectRandomly(n=1, include_no_data=True)
    assert algo(s)
    assert s.temp.pop("selected") == ["c2"]


def test_select_randomly_after_select_all_with_all_includes():
    s = bt.Strategy("s")

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2", "c3"], data=100.0)

    s.setup(data)
    s.update(dts[0])

    # With both include flags, SelectAll stores the universe columns as an Index
    assert algos.SelectAll(include_no_data=True, include_negative=True)(s)
    algo = algos.SelectRandomly(n=2, include_no_data=True, include_negative=True)
    assert algo(s)
    selected = s.temp.pop("selected")
    assert len(selected) == 2
    assert set(selected) <= {"c1", "c2", "c3"}


def test_select_these():
    s = bt.Strategy("s")

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100.0)
    data.loc[dts[1], "c1"] = np.nan
    data.loc[dts[1], "c2"] = 95
    data.loc[dts[2], "c1"] = -5

    s.setup(data)
    s.update(dts[0])

    algo = algos.SelectThese(["c1", "c2"])
    assert algo(s)
    selected = s.temp["selected"]
    assert len(selected) == 2
    assert "c1" in selected
    assert "c2" in selected

    algo = algos.SelectThese(["c1"])
    assert algo(s)
    selected = s.temp["selected"]
    assert len(selected) == 1
    assert "c1" in selected

    # make sure don't keep nan
    s.update(dts[1])

    algo = algos.SelectThese(["c1", "c2"])
    assert algo(s)
    selected = s.temp["selected"]
    assert len(selected) == 1
    assert "c2" in selected

    # if specify include_no_data then 2
    algo2 = algos.SelectThese(["c1", "c2"], include_no_data=True)

    assert algo2(s)
    selected = s.temp["selected"]
    assert len(selected) == 2
    assert "c1" in selected
    assert "c2" in selected

    # behavior on negative prices
    s.update(dts[2])

    assert algo(s)
    selected = s.temp["selected"]
    assert len(selected) == 1
    assert "c2" in selected

    algo3 = algos.SelectThese(["c1", "c2"], include_negative=True)

    assert algo3(s)
    selected = s.temp["selected"]
    assert len(selected) == 2
    assert "c1" in selected
    assert "c2" in selected


@pytest.mark.parametrize("flags", [{}, {"include_no_data": True}, {"include_negative": True}])
def test_select_these_accepts_tuple_of_tickers(flags):
    s = bt.Strategy("s")

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2", "c3"], data=100.0)

    s.setup(data)
    s.update(dts[0])

    algo = algos.SelectThese(("c1", "c2"), **flags)
    assert algo(s)
    assert list(s.temp["selected"]) == ["c1", "c2"]


def test_select_where_all():
    s = bt.Strategy("s")

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100.0)
    data.loc[dts[1], "c1"] = np.nan
    data.loc[dts[1], "c2"] = 95
    data.loc[dts[2], "c1"] = -5

    where = pd.DataFrame(index=dts, columns=["c1", "c2"], data=True)

    s.setup(data, where=where)
    s.update(dts[0])

    algo = algos.SelectWhere("where")
    assert algo(s)
    selected = s.temp["selected"]
    assert len(selected) == 2
    assert "c1" in selected
    assert "c2" in selected

    # make sure don't keep nan
    s.update(dts[1])

    algo = algos.SelectThese(["c1", "c2"])
    assert algo(s)
    selected = s.temp["selected"]
    assert len(selected) == 1
    assert "c2" in selected

    # if specify include_no_data then 2
    algo2 = algos.SelectWhere("where", include_no_data=True)

    assert algo2(s)
    selected = s.temp["selected"]
    assert len(selected) == 2
    assert "c1" in selected
    assert "c2" in selected

    # behavior on negative prices
    s.update(dts[2])

    assert algo(s)
    selected = s.temp["selected"]
    assert len(selected) == 1
    assert "c2" in selected

    algo3 = algos.SelectWhere("where", include_negative=True)

    assert algo3(s)
    selected = s.temp["selected"]
    assert len(selected) == 2
    assert "c1" in selected
    assert "c2" in selected


def test_select_where():
    s = bt.Strategy("s")

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100.0)

    where = pd.DataFrame(index=dts, columns=["c1", "c2"], data=True)
    where.loc[dts[1]] = False
    where.loc[dts[2], "c1"] = False

    algo = algos.SelectWhere("where")

    s.setup(data, where=where)
    s.update(dts[0])

    assert algo(s)
    selected = s.temp["selected"]
    assert len(selected) == 2
    assert "c1" in selected
    assert "c2" in selected

    s.update(dts[1])
    assert algo(s)
    assert s.temp["selected"] == []

    s.update(dts[2])
    assert algo(s)
    assert s.temp["selected"] == ["c2"]


def test_select_where_legacy():
    s = bt.Strategy("s")

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100.0)

    where = pd.DataFrame(index=dts, columns=["c1", "c2"], data=True)
    where.loc[dts[1]] = False
    where.loc[dts[2], "c1"] = False

    algo = algos.SelectWhere(where)

    s.setup(data)
    s.update(dts[0])

    assert algo(s)
    selected = s.temp["selected"]
    assert len(selected) == 2
    assert "c1" in selected
    assert "c2" in selected

    s.update(dts[1])
    assert algo(s)
    assert s.temp["selected"] == []

    s.update(dts[2])
    assert algo(s)
    assert s.temp["selected"] == ["c2"]


def test_select_where_missing_date():
    dts = pd.date_range("2010-01-01", periods=2)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100.0)
    signal = pd.DataFrame([[True, False]], index=[dts[0]], columns=data.columns)
    s = bt.Strategy("s")
    s.setup(data, where=signal)
    s.update(dts[1])

    assert not algos.SelectWhere("where")(s)
    assert "selected" not in s.temp


def test_select_where_missing_date_stops_algo_stack():
    dts = pd.date_range("2010-01-01", periods=2)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100.0)
    signal = pd.DataFrame([[True, False]], index=[dts[0]], columns=data.columns)
    s = bt.Strategy("s")
    s.setup(data)
    s.update(dts[1])

    stack = bt.AlgoStack(algos.SelectAll(), algos.SelectWhere(signal), algos.WeighEqually())
    assert not stack(s)
    assert s.temp["selected"] == ["c1", "c2"]
    assert "weights" not in s.temp


@pytest.mark.parametrize("include_no_data", [False, True])
def test_select_where_ignores_signal_outside_universe(include_no_data):
    # One signal can be shared by sub-strategies whose children cover different securities.
    dts = pd.date_range("2010-01-01", periods=2)
    data = pd.DataFrame(100.0, index=dts, columns=["c1", "c2"])
    signal = pd.DataFrame(True, index=dts, columns=["c1", "c2"])
    s = bt.Strategy("s", children=["c1"])
    s.setup(data, signal=signal)
    s.update(dts[0])

    assert algos.SelectWhere("signal", include_no_data=include_no_data)(s)
    assert s.temp["selected"] == ["c1"]


@pytest.mark.parametrize(
    ("price_tz", "signal_tz"),
    [(None, None), ("America/New_York", None), ("America/New_York", "America/New_York")],
    ids=["naive", "naive-signal", "aware-signal"],
)
def test_select_where_reads_naive_dates_in_backtest_timezone(price_tz, signal_tz):
    dates = pd.date_range("2024-06-03", periods=3)
    data = pd.DataFrame({"a": [100.0, 101.0, 102.0], "b": [50.0, 51.0, 52.0]}, index=dates.tz_localize(price_tz))
    # Select only "a", on the second date only.
    signal = pd.DataFrame({"a": [True], "b": [False]}, index=dates[1:2].tz_localize(signal_tz))
    strategy = bt.Strategy("s", [algos.SelectWhere("signal"), algos.WeighEqually(), algos.Rebalance()], children=["a", "b"])
    backtest = bt.Backtest(strategy, data, initial_capital=10100.0, additional_data={"signal": signal}, progress_bar=False)
    backtest.run()

    assert backtest.strategy.positions.to_dict("list") == {"a": [0.0, 0.0, 100.0, 100.0]}


def test_select_regex():
    s = bt.Strategy("s")
    algo = algos.SelectRegex("c1")

    s.temp["selected"] = ["a1", "c1", "c2", "c11", "cc1"]
    assert algo(s)
    assert s.temp["selected"] == ["c1", "c11", "cc1"]

    algo = algos.SelectRegex("^c1$")
    assert algo(s)
    assert s.temp["selected"] == ["c1"]


@pytest.mark.parametrize("perm, expected", [
    ({}, ["c", "a", "b", "a"]),
    ({"rolled": {"b"}}, ["c", "a", "a"]),
    ({"closed": {"a"}}, ["c", "b"]),
    ({"rolled": {"a", "b"}, "closed": {"b", "c"}}, []),
])
@pytest.mark.parametrize("selected_count", [4, 31, 32])
def test_select_active_preserves_order_and_registries(perm, expected, selected_count):
    target = bt.Strategy("s")
    # Check the short path and both sides of the preparation cutoff with the same oracle.
    padding = [f"other_{i}" for i in range(selected_count - 4)]
    selected = ["c", "a", "b", "a"] + padding
    target.temp = {"selected": selected, "other": 42}
    target.perm = perm
    original = {key: value.copy() for key, value in perm.items()}
    references = perm.copy()

    assert algos.SelectActive()(target)
    assert target.temp == {"selected": expected + padding, "other": 42}
    assert selected == ["c", "a", "b", "a"] + padding
    assert target.perm == original
    assert all(target.perm[key] is value for key, value in references.items())


@pytest.mark.parametrize("representation", ["iterator", "list_subclass", "label_subclass"])
def test_select_active_observes_registry_updates_during_selection(representation):
    target = bt.Strategy("s")
    target.perm["closed"] = set()
    # Reach the size gate so each hook still challenges snapshot eligibility.
    padding = [f"other_{i}" for i in range(30)]

    def labels():
        yield "first"
        target.perm["closed"].add("second")
        yield "second"
        yield from padding

    class UpdatingList(list):
        def __iter__(self):
            return labels()

    class UpdatingLabel(str):
        def __hash__(self):
            target.perm["closed"].add("second")
            return super().__hash__()

    selected = {"iterator": labels(), "list_subclass": UpdatingList(["first", "second"] + padding), "label_subclass": [UpdatingLabel("first"), "second"] + padding}[representation]
    # A snapshot before iteration/hash hooks would incorrectly retain the later label.
    stack = bt.AlgoStack(algos.SelectThese(selected, include_no_data=True, include_negative=True), algos.SelectActive())
    assert stack(target)
    assert target.temp["selected"] == ["first"] + padding
    assert target.perm["closed"] == {"second"}


@pytest.mark.parametrize("registry", ["rolled", "closed"])
def test_select_active_preserves_registry_label_hooks(registry):
    target = bt.Strategy("s")
    target.perm["closed"] = set()

    class ClosingLabel(str):
        __hash__ = str.__hash__

        def __eq__(self, other):
            target.perm["closed"].add("second")
            return super().__eq__(other)

    target.perm[registry] = {ClosingLabel("first")}
    padding = [f"other_{i}" for i in range(30)]
    target.temp["selected"] = ["first", "second"] + padding
    # Registry equality can close a later candidate, even with an ordinary selection list.
    assert algos.SelectActive()(target)
    assert target.temp["selected"] == padding
    assert "second" in target.perm["closed"]


def test_select_active_preserves_consumable_registry():
    target = bt.Strategy("s")
    target.perm["closed"] = iter(["second"])
    padding = [f"other_{i}" for i in range(30)]
    target.temp["selected"] = ["first", "second"] + padding
    # The first union consumes the registry; the second candidate sees it exhausted.
    assert algos.SelectActive()(target)
    assert target.temp["selected"] == ["first", "second"] + padding


@pytest.mark.parametrize("container", [list, tuple, iter])
def test_select_active_no_work_does_not_evaluate_registries(container):
    target = bt.Strategy("s")
    target.perm = {"rolled": None, "closed": None}
    target.temp["selected"] = container([])
    assert algos.SelectActive()(target)
    assert target.temp["selected"] == []
    assert target.perm == {"rolled": None, "closed": None}


def test_resolve_on_the_run():
    s = bt.Strategy("s")
    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2", "b1"], data=100.0)
    data.loc[dts[1], "c1"] = np.nan
    data.loc[dts[1], "c2"] = 95
    data.loc[dts[2], "c2"] = -5

    on_the_run = pd.DataFrame(index=dts, columns=["c"], data="c1")
    on_the_run.loc[dts[2], "c"] = "c2"

    s.setup(data, on_the_run=on_the_run)
    s.update(dts[0])

    s.temp["selected"] = ["c", "b1"]
    algo = algos.ResolveOnTheRun("on_the_run")
    assert algo(s)
    selected = s.temp["selected"]
    assert len(selected) == 2
    assert "c1" in selected
    assert "b1" in selected

    # make sure don't keep nan
    s.update(dts[1])

    s.temp["selected"] = ["c", "b1"]
    assert algo(s)
    selected = s.temp["selected"]
    assert len(selected) == 1
    assert "b1" in selected

    # if specify include_no_data then 2
    algo2 = algos.ResolveOnTheRun("on_the_run", include_no_data=True)
    s.temp["selected"] = ["c", "b1"]
    assert algo2(s)
    selected = s.temp["selected"]
    assert len(selected) == 2
    assert "c1" in selected
    assert "b1" in selected

    # behavior on negative prices
    s.update(dts[2])

    s.temp["selected"] = ["c", "b1"]
    assert algo(s)
    selected = s.temp["selected"]
    assert len(selected) == 1
    assert "b1" in selected

    algo3 = algos.ResolveOnTheRun("on_the_run", include_negative=True)
    s.temp["selected"] = ["c", "b1"]
    assert algo3(s)
    selected = s.temp["selected"]
    assert len(selected) == 2
    assert "c2" in selected
    assert "b1" in selected


@pytest.mark.parametrize(
    ("price_tz", "otr_tz"),
    [(None, None), ("America/New_York", None), ("America/New_York", "America/New_York")],
    ids=["naive", "naive-table", "aware-table"],
)
def test_resolve_on_the_run_reads_naive_dates_in_backtest_timezone(price_tz, otr_tz):
    dates = pd.date_range("2024-06-03", periods=2)
    data = pd.DataFrame(100.0, index=dates.tz_localize(price_tz), columns=["c1", "c2"])
    on_the_run = pd.DataFrame({"c": ["c1", "c2"]}, index=dates.tz_localize(otr_tz))
    s = bt.Strategy("s")
    s.setup(data, on_the_run=on_the_run)
    s.update(data.index[1])
    s.temp["selected"] = ["c"]

    assert algos.ResolveOnTheRun("on_the_run")(s)
    assert s.temp["selected"] == ["c2"]


def test_select_types():
    c1 = bt.Security("c1")
    c2 = bt.CouponPayingSecurity("c2")
    c3 = bt.HedgeSecurity("c3")
    c4 = bt.CouponPayingHedgeSecurity("c4")
    c5 = bt.FixedIncomeSecurity("c5")

    s = bt.Strategy("p", children=[c1, c2, c3, c4, c5])

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2", "c3", "c4", "c5"], data=100.0)
    coupons = pd.DataFrame(index=dts, columns=["c2", "c4"], data=0.0)
    s.setup(data, coupons=coupons)

    i = 0
    s.update(dts[i])

    algo = algos.SelectTypes(
        include_types=(bt.Security, bt.HedgeSecurity), exclude_types=()
    )
    assert algo(s)
    assert s.temp.pop("selected") == ["c1", "c3"]

    algo = algos.SelectTypes(
        include_types=(bt.core.SecurityBase,), exclude_types=(bt.CouponPayingSecurity,)
    )
    assert algo(s)
    assert s.temp.pop("selected") == ["c1", "c3", "c5"]

    s.temp["selected"] = ["c1", "c2", "c3"]
    algo = algos.SelectTypes(include_types=(bt.core.SecurityBase,))
    assert algo(s)
    assert s.temp.pop("selected") == ["c1", "c2", "c3"]


def test_select_types_includes_lazily_added_children():
    # Children given by name or with lazy_add=True are only added to target.children when first traded.
    s = bt.Strategy("p", children=[bt.Security("c1"), "c2", bt.HedgeSecurity("c3", lazy_add=True), bt.Security("c4", lazy_add=True)])

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2", "c3", "c4"], data=100.0)
    s.setup(data)
    s.update(dts[0])

    assert algos.SelectTypes(include_types=(bt.Security,))(s)
    assert s.temp.pop("selected") == ["c1", "c2", "c4"]

    s.temp["selected"] = ["c1", "c2", "c3"]
    assert algos.SelectTypes(exclude_types=(bt.HedgeSecurity,))(s)
    assert s.temp.pop("selected") == ["c1", "c2"]


@pytest.mark.parametrize(
    ("include_types", "expected"),
    [((bt.core.Node,), ["a", "b"]), ((bt.HedgeSecurity,), ["b"])],
)
def test_select_types_prefers_active_child_with_same_name(include_types, expected):
    strategy = bt.Strategy("s", children=[bt.Security("a"), bt.HedgeSecurity("a", lazy_add=True), bt.HedgeSecurity("b", lazy_add=True)])

    assert algos.SelectTypes(include_types=include_types)(strategy)
    assert strategy.temp["selected"] == expected


def test_select_types_trades_securities_given_by_name():
    dates = pd.date_range("2024-01-01", periods=3)
    data = pd.DataFrame({"a": [100.0, 110.0, 121.0], "b": [50.0, 50.0, 50.0]}, index=dates)
    stack = [bt.algos.RunOnce(), bt.algos.SelectAll(), bt.algos.SelectTypes(include_types=(bt.Security,)), bt.algos.WeighEqually(), bt.algos.Rebalance()]

    backtest = bt.Backtest(bt.Strategy("s", stack, ["a", "b"]), data, initial_capital=1000.0, integer_positions=False)
    backtest.run()

    # 500 in each name on the first date: 5 of a and 10 of b, then a gains 21%.
    assert backtest.strategy.positions.iloc[-1].to_dict() == {"a": 5.0, "b": 10.0}
    assert backtest.strategy.value == pytest.approx(1105.0)


@pytest.mark.parametrize(
    "prior,expected",
    [
        pytest.param([], [], id="empty-list"),
        pytest.param(["beta", "missing", "beta"], ["beta"], id="partial-list"),
        pytest.param(["beta", "alpha"], ["alpha", "beta"], id="reordered-list"),
        pytest.param(pd.Series(["beta"], index=["alpha"]), ["alpha"], id="series-index-membership"),
        pytest.param(pd.Index(["beta", "alpha"]), ["alpha", "beta"], id="index"),
        pytest.param(("beta", "alpha"), ["alpha", "beta"], id="tuple"),
        pytest.param(["beta", []], ["beta"], id="unhashable-nonmatch"),
        pytest.param([np.str_("beta")], ["beta"], id="numpy-string"),
    ],
)
def test_select_types_prior_selection(prior, expected):
    target = bt.Strategy("parent", children=[bt.Security("alpha"), bt.Strategy("sleeve"), bt.Security("beta")])
    original = prior.copy(deep=True) if isinstance(prior, pd.Series) else list(prior)
    marker = object()
    target.temp["other"] = marker
    selector = algos.SelectThese(prior, include_no_data=True, include_negative=True)

    assert bt.AlgoStack(selector, algos.SelectTypes(include_types=(bt.Security,)))(target)

    assert target.temp["selected"] == expected
    assert target.temp["other"] is marker
    assert selector.tickers is prior
    if isinstance(prior, pd.Series):
        # Series membership uses its index, not the values produced by iteration.
        pd.testing.assert_series_equal(prior, original)
    else:
        assert list(prior) == original


@pytest.mark.parametrize("extra", [["missing"], [[]], [np.str_("missing")]])
def test_select_types_large_prior_selection_preserves_child_order(extra):
    names = [f"asset_{i}" for i in range(100)]
    target = bt.Strategy("parent", children=[bt.Security(name) for name in names])
    prior = list(reversed(names[::2])) + [names[0]] + extra
    target.temp["selected"] = prior

    assert algos.SelectTypes()(target)

    assert target.temp["selected"] == names[::2]
    assert prior == list(reversed(names[::2])) + [names[0]] + extra


def test_select_types_preserves_custom_membership_and_prior_rereads():
    target = bt.Strategy("parent", children=[bt.Security("alpha"), bt.Security("beta")])

    class Selection(list):
        def __contains__(self, name):
            # Caller-defined membership can replace the selection for the next child.
            target.temp["selected"] = ["beta"]
            return name == "alpha"

    prior = Selection(["alpha"])
    target.temp["selected"] = prior

    assert algos.SelectTypes()(target)

    assert target.temp["selected"] == ["alpha", "beta"]
    assert prior == ["alpha"]


@pytest.mark.parametrize("custom_child", [False, True], ids=["prior-label", "child-label"])
@pytest.mark.parametrize("filler_count", [0, 40])
def test_select_types_preserves_string_subclass_equality(custom_child, filler_count):
    class Label(str):
        __hash__ = str.__hash__

        def __eq__(self, other):
            # Custom equality need not agree with ordinary string hash membership.
            return str(self).casefold() == str(other).casefold()

    name = Label("ALPHA") if custom_child else "alpha"
    filler = [f"extra_{i}" for i in range(filler_count)]
    prior = (["alpha"] if custom_child else [Label("ALPHA")]) + filler
    target = bt.Strategy("parent", children=[bt.Security(child) for child in [name] + filler])
    target.temp["selected"] = prior

    assert algos.SelectTypes()(target)

    assert target.temp["selected"] == [name] + filler
    assert prior == (["alpha"] if custom_child else [Label("ALPHA")]) + filler


@pytest.mark.parametrize("children", [[], [bt.Strategy("sleeve")]], ids=["no-children", "no-type-matches"])
def test_select_types_without_eligible_children_does_not_read_prior(children):
    target = bt.Strategy("parent", children=children)
    target.temp["selected"] = None

    assert algos.SelectTypes(include_types=(bt.Security,))(target)

    assert target.temp["selected"] == []


def test_weight_equally():
    algo = algos.WeighEqually()

    s = bt.Strategy("s")

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100)

    s.setup(data)
    s.update(dts[0])
    s.temp["selected"] = ["c1", "c2"]

    assert algo(s)
    weights = s.temp["weights"]
    assert len(weights) == 2
    assert "c1" in weights
    assert weights["c1"] == pytest.approx(0.5)
    assert "c2" in weights
    assert weights["c2"] == pytest.approx(0.5)


def test_weigh_equally_counts_distinct_tickers():
    dates = pd.date_range("2024-01-01", periods=2)
    strategy = bt.Strategy("s")
    strategy.setup(pd.DataFrame({"a": 100.0, "b": 100.0}, index=dates))
    strategy.update(dates[0])
    selected = ["b", "a", "b"]

    assert algos.SelectThese(selected)(strategy)
    assert algos.WeighEqually()(strategy)

    assert strategy.temp["selected"] == ["b", "a", "b"]
    assert list(strategy.temp["weights"].items()) == [("b", 0.5), ("a", 0.5)]


def test_weight_specified():
    algo = algos.WeighSpecified(c1=0.6, c2=0.4)

    s = bt.Strategy("s")

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100)
    data.loc[dts[1], "c1"] = 105
    data.loc[dts[1], "c2"] = 95

    s.setup(data)
    s.update(dts[0])

    assert algo(s)
    weights = s.temp["weights"]
    assert len(weights) == 2
    assert "c1" in weights
    assert weights["c1"] == pytest.approx(0.6)
    assert "c2" in weights
    assert weights["c2"] == pytest.approx(0.4)


def test_scale_weights():
    s = bt.Strategy("s")
    algo = algos.ScaleWeights(-0.5)

    s.temp["weights"] = {"c1": 0.5, "c2": -0.4, "c3": 0}
    assert algo(s)
    assert s.temp["weights"] == pytest.approx({"c1": -0.25, "c2": 0.2, "c3": 0})


@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_scale_weights_preserves_python_and_numpy_products(dtype):
    strategy = bt.Strategy("s")
    factor = dtype(1)
    weights = {"a": 1 / 3, "b": np.float16(1 / 3)}
    strategy.temp["weights"] = weights
    assert algos.ScaleWeights(factor)(strategy)

    # Compare in Python precision so equality cannot round the expected third.
    # The NumPy pair must still use its native product dtype.
    scaled = strategy.temp["weights"]
    assert float(scaled["a"]) == 1 / 3
    assert type(scaled["b"]) is dtype
    assert scaled["b"] == weights["b"]
    assert scaled is not weights


@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_scale_weights_preserves_equal_allocations(dtype):
    dates = pd.date_range("2024-01-01", periods=2)
    names = ["a", "b", "c"]
    prices = pd.DataFrame([[10.0] * 3, [11.0] * 3], index=dates, columns=names)
    strategy = bt.Strategy(
        "s",
        [algos.RunOnce(), algos.SelectAll(), algos.WeighEqually(), algos.ScaleWeights(dtype(1)), algos.Rebalance()],
    )
    backtest = bt.Backtest(strategy, prices, initial_capital=30000, progress_bar=False)
    backtest.run()

    # A neutral factor must preserve each third of the account, including the last share.
    assert backtest.strategy.positions.loc[dates[0], names].tolist() == [1000] * 3
    assert backtest.strategy.capital == 0
    assert backtest.strategy.value == 33000


@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_scale_weights_preserves_short_notional(dtype):
    dates = pd.date_range("2024-01-01", periods=2)
    names = ["a", "b", "c"]
    prices = pd.DataFrame([[0.90] * 3, [0.91] * 3], index=dates, columns=names)
    strategy = bt.FixedIncomeStrategy(
        "s",
        [
            algos.RunOnce(),
            algos.SelectAll(),
            algos.WeighEqually(),
            algos.ScaleWeights(dtype(-1)),
            algos.SetNotional("notionals"),
            algos.Rebalance(),
        ],
        children=[bt.FixedIncomeSecurity(name) for name in names],
    )
    notionals = pd.Series(300000.0, index=dates)
    backtest = bt.Backtest(
        strategy,
        prices,
        initial_capital=0,
        integer_positions=False,
        additional_data={"notionals": notionals},
        progress_bar=False,
    )
    backtest.run()

    # Negating equal weights reverses each position. A one-cent rise costs 3000.
    assert backtest.strategy.positions.loc[dates[0], names].tolist() == [-100000] * 3
    assert backtest.strategy.notional_value == 300000
    assert backtest.strategy.value == pytest.approx(-3000, abs=1e-8, rel=0)


def test_select_has_data():
    algo = algos.SelectHasData(min_count=3, lookback=pd.DateOffset(days=3))

    s = bt.Strategy("s")

    dts = pd.date_range("2010-01-01", periods=10)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100.0)
    data.loc[dts[0], "c1"] = np.nan
    data.loc[dts[1], "c1"] = np.nan

    s.setup(data)
    s.update(dts[2])

    assert algo(s)
    selected = s.temp["selected"]
    assert len(selected) == 1
    assert "c2" in selected


def test_select_has_data_preselected():
    algo = algos.SelectHasData(min_count=3, lookback=pd.DateOffset(days=3))

    s = bt.Strategy("s")

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100.0)
    data.loc[dts[0], "c1"] = np.nan
    data.loc[dts[1], "c1"] = np.nan

    s.setup(data)
    s.update(dts[2])
    s.temp["selected"] = ["c1"]

    assert algo(s)
    selected = s.temp["selected"]
    assert len(selected) == 0


def _selector_with_independent_price_flags(selector_name, columns):
    if selector_name == "SelectAll":
        return algos.SelectAll(include_no_data=True, include_negative=False)
    if selector_name == "SelectThese":
        return algos.SelectThese(
            columns, include_no_data=True, include_negative=False
        )
    if selector_name == "SelectHasData":
        return algos.SelectHasData(
            lookback=pd.DateOffset(days=1),
            min_count=1,
            include_no_data=True,
            include_negative=False,
        )
    if selector_name == "SelectWhere":
        return algos.SelectWhere(
            "signal", include_no_data=True, include_negative=False
        )
    if selector_name == "SelectRandomly":
        return algos.SelectRandomly(
            n=None, include_no_data=True, include_negative=False
        )
    if selector_name == "ResolveOnTheRun":
        return algos.ResolveOnTheRun(
            "on_the_run", include_no_data=True, include_negative=False
        )
    raise ValueError(f"Unknown selector: {selector_name}")


@pytest.mark.parametrize(
    "selector_name",
    [
        "SelectAll",
        "SelectThese",
        "SelectHasData",
        "SelectWhere",
        "SelectRandomly",
        "ResolveOnTheRun",
    ],
)
def test_selector_filters_treat_include_no_data_and_include_negative_independently(
    selector_name,
):
    # Give every selector enough history while crossing missing and non-positive prices.
    dts = pd.date_range("2010-01-01", periods=2)
    columns = ["missing", "negative", "zero", "live"]
    data = pd.DataFrame(1.0, index=dts, columns=columns)
    data.loc[dts[-1]] = [np.nan, -1.0, 0.0, 1.0]
    signal = pd.DataFrame(True, index=dts, columns=columns)
    aliases = [f"alias_{column}" for column in columns]
    on_the_run = pd.DataFrame([columns, columns], index=dts, columns=aliases)

    strategy = bt.Strategy("strategy")
    strategy.setup(data, signal=signal, on_the_run=on_the_run)
    strategy.update(dts[-1])
    if selector_name == "ResolveOnTheRun":
        strategy.temp["selected"] = aliases

    selector = _selector_with_independent_price_flags(selector_name, columns)
    assert selector(strategy)
    assert list(strategy.temp["selected"]) == ["missing", "live"]


@pytest.mark.parametrize(
    "include_no_data, include_negative, expected",
    [
        (False, False, ["live"]),
        (False, True, ["negative", "zero", "live"]),
        (True, False, ["missing", "live"]),
        (True, True, ["missing", "negative", "zero", "live"]),
    ],
)
def test_select_all_include_no_data_and_include_negative_matrix(
    include_no_data, include_negative, expected
):
    # The expected labels are the independent truth table for the two public flags.
    dt = pd.Timestamp("2010-01-01")
    data = pd.DataFrame(
        [[np.nan, -1.0, 0.0, 1.0]],
        index=[dt],
        columns=["missing", "negative", "zero", "live"],
    )
    strategy = bt.Strategy("strategy")
    strategy.setup(data)
    strategy.update(dt)

    selector = algos.SelectAll(
        include_no_data=include_no_data, include_negative=include_negative
    )
    assert selector(strategy)
    assert list(strategy.temp["selected"]) == expected


@pytest.mark.parametrize("adverse_price", [-1.0, 0.0])
def test_selector_price_flags_protect_rebalance(adverse_price):
    # A non-positive candidate must be removed before equal weighting and allocation.
    data = pd.DataFrame(
        [[adverse_price, 1.0]],
        index=[pd.Timestamp("2010-01-01")],
        columns=["adverse", "live"],
    )
    strategy = bt.Strategy(
        "strategy",
        [
            algos.SelectThese(
                ["adverse", "live"],
                include_no_data=True,
                include_negative=False,
            ),
            algos.WeighEqually(),
            algos.Rebalance(),
        ],
    )
    backtest = bt.Backtest(strategy, data, initial_capital=10000.0)

    bt.run(backtest)

    assert "adverse" not in backtest.strategy.children
    assert backtest.strategy["live"].position == pytest.approx(10000.0)


def test_selector_price_flags_preserve_on_the_run_aliases():
    # The documented fixed-income stack selects an absent alias before resolving it.
    dt = pd.Timestamp("2010-01-01")
    data = pd.DataFrame([[1.0]], index=[dt], columns=["bond"])
    on_the_run = pd.DataFrame([["bond"]], index=[dt], columns=["alias"])
    strategy = bt.Strategy("strategy")
    strategy.setup(data, on_the_run=on_the_run)
    strategy.update(dt)

    stack = bt.AlgoStack(
        algos.SelectThese(["alias"], include_no_data=True),
        algos.ResolveOnTheRun("on_the_run"),
    )

    assert stack(strategy)
    assert strategy.temp["selected"] == ["bond"]


@mock.patch("ffn.calc_erc_weights")
def test_weigh_erc(mock_erc):
    algo = algos.WeighERC(lookback=pd.DateOffset(days=5))

    mock_erc.return_value = pd.Series({"c1": 0.3, "c2": 0.7})

    s = bt.Strategy("s")

    dts = pd.date_range("2010-01-01", periods=5)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100.0)

    s.setup(data)
    s.update(dts[4])
    s.temp["selected"] = ["c1", "c2"]

    assert algo(s)
    assert mock_erc.called
    rets = mock_erc.call_args[0][0]
    assert len(rets) == 4
    assert "c1" in rets
    assert "c2" in rets

    weights = s.temp["weights"]
    assert len(weights) == 2
    assert weights["c1"] == pytest.approx(0.3)
    assert weights["c2"] == pytest.approx(0.7)


def _weigh_by_stat(stat, selected=None, **kwargs):
    strategy = bt.Strategy("s")
    strategy.temp["stat"] = stat = pd.Series(stat) if isinstance(stat, dict) else stat
    strategy.temp["selected"] = list(stat.index) if selected is None else selected
    assert algos.WeighByStat(**kwargs)(strategy)
    return strategy.temp["weights"]


def test_weigh_by_stat_is_proportional_to_positive_stats():
    assert _weigh_by_stat({"a": 0.3, "b": 0.1, "c": -0.2, "d": 0.0}) == pytest.approx({"a": 0.75, "b": 0.25})


def test_weigh_by_stat_rank_includes_negative_stats():
    assert _weigh_by_stat({"a": 0.3, "b": 0.1, "c": -0.2}, by_rank=True) == pytest.approx({"a": 3 / 6, "b": 2 / 6, "c": 1 / 6})
    # Equal stats share ranks 2 and 3.
    assert _weigh_by_stat({"a": 0.1, "b": 0.1, "c": -0.2}, by_rank=True) == pytest.approx({"a": 2.5 / 6, "b": 2.5 / 6, "c": 1 / 6})


@pytest.mark.parametrize("by_rank", [False, True])
def test_weigh_by_stat_uses_selected_items_with_a_stat(by_rank):
    stat = {"a": 0.2, "b": np.nan, "c": 0.2, "d": 0.9}

    assert _weigh_by_stat(stat, ["a", "b", "c", "e"], by_rank=by_rank) == {"a": 0.5, "c": 0.5}


@pytest.mark.parametrize("stat, by_rank", [({"a": -0.1, "b": 0.0}, False), ({"a": np.nan}, False), ({"a": np.nan}, True), ({"b": 0.1}, False)])
def test_weigh_by_stat_without_a_usable_stat(stat, by_rank):
    strategy = bt.Strategy("s")
    strategy.temp.update(stat=pd.Series(stat), selected=["a"])

    assert not algos.WeighByStat(by_rank=by_rank)(strategy)
    assert "weights" not in strategy.temp
    assert algos.WeighByStat(by_rank=by_rank, close_if_none=True)(strategy)
    assert strategy.temp["weights"] == {}


@pytest.mark.parametrize("by_rank", [False, True])
def test_weigh_by_stat_with_an_empty_selection(by_rank):
    assert _weigh_by_stat({"a": 0.1}, [], by_rank=by_rank) == {}


@pytest.mark.parametrize("dtype", ["int64", "uint64", "Int64", object])
def test_weigh_by_stat_ranks_large_integers_exactly(dtype):
    stat = pd.Series([2**53 + 1, 2**53, 2**53 + 1], index=["a", "b", "c"], dtype=dtype)

    assert _weigh_by_stat(stat, by_rank=True) == pytest.approx({"a": 2.5 / 6, "b": 1 / 6, "c": 2.5 / 6})


def test_weigh_by_stat_ranks_mixed_numbers_exactly():
    stat = pd.Series([np.int64(2**53 + 1), np.float64(2**53), None, 0.5], index=["a", "b", "c", "d"], dtype=object)

    assert _weigh_by_stat(stat, by_rank=True) == pytest.approx({"a": 3 / 6, "b": 2 / 6, "d": 1 / 6})


@pytest.mark.parametrize("by_rank", [False, True])
def test_weigh_by_stat_rejects_duplicate_selected_labels(by_rank):
    stat = pd.Series([0.1, 0.2, np.nan], index=["a", "b", "b"])

    with pytest.raises(ValueError, match="more than one value for \\['b'\\]"):
        _weigh_by_stat(stat, ["a", "b"], by_rank=by_rank)
    assert _weigh_by_stat(stat, ["a", "a"], by_rank=by_rank) == {"a": 1.0}


@pytest.mark.parametrize("dtype", ["float16", "float32", "Float64", object, "int64"])
@pytest.mark.parametrize("by_rank", [False, True])
def test_weigh_by_stat_dtypes(dtype, by_rank):
    weights = _weigh_by_stat(pd.Series([3, 1, 2], index=["a", "b", "c"]).astype(dtype), by_rank=by_rank)

    assert weights == pytest.approx({"a": 3 / 6, "b": 1 / 6, "c": 2 / 6}, rel=1e-15)
    assert all(type(weight) is float for weight in weights.values())


@pytest.mark.parametrize("scale", [1e308, 1e-320])
def test_weigh_by_stat_extreme_stats(scale):
    assert _weigh_by_stat({"a": scale, "b": scale}) == {"a": 0.5, "b": 0.5}


@pytest.mark.parametrize("by_rank", [False, True])
def test_weigh_by_stat_rejects_infinite_stats(by_rank):
    with pytest.raises(ValueError, match="infinite for \\['b'\\]"):
        _weigh_by_stat({"a": 0.1, "b": np.inf}, by_rank=by_rank)
    # Only selected items matter.
    assert _weigh_by_stat({"a": 0.1, "b": np.inf}, ["a"], by_rank=by_rank) == {"a": 1.0}


@pytest.mark.parametrize("by_rank", [False, True])
@pytest.mark.parametrize("invalid", ["2", "NaN", "inf", 2 + 1j])
def test_weigh_by_stat_rejects_non_real_stat_rows(by_rank, invalid):
    date = pd.Timestamp("2024-01-01")
    prices = pd.DataFrame({"a": [100.0], "b": [100.0]}, index=[date])
    stats = pd.DataFrame([[10, invalid]], columns=prices.columns, index=prices.index, dtype=object)
    stack = [algos.SelectAll(), algos.SetStat(stats), algos.WeighByStat(by_rank=by_rank), algos.Rebalance()]
    backtest = bt.Backtest(bt.Strategy("s", stack), prices)

    with pytest.raises(TypeError, match="stat must be a real number for 'b'"):
        backtest.run()


@pytest.mark.parametrize("close_if_none", [False, True])
def test_weigh_by_stat_allocates_to_child_strategies_by_performance(close_if_none):
    dates = pd.date_range("2024-01-01", periods=5)
    # Over the last two days x gains 30%, then loses everything it gained; y gains 10%.
    data = pd.DataFrame({"x": [100.0, 115.0, 130.0, 100.0, 90.0], "y": [100.0, 105.0, 110.0, 110.0, 100.0]}, index=dates)

    def child(name, security):
        return bt.Strategy(name, [algos.RunOnce(), algos.SelectAll(), algos.WeighEqually(), algos.Rebalance()], [security])

    stack = [algos.SelectAll(), algos.StatTotalReturn(pd.DateOffset(days=2), lag=pd.DateOffset(days=0)), algos.WeighByStat(close_if_none=close_if_none), algos.Rebalance()]
    parent = bt.Strategy("p", stack, [child("a", "x"), child("b", "y")])
    test = bt.Backtest(parent, data, integer_positions=False)
    test.run()

    weights = test.weights.loc[dates]
    np.testing.assert_allclose(weights["p>a"].iloc[2], 0.75)
    np.testing.assert_allclose(weights["p>b"].iloc[2], 0.25)
    # Neither gained over the last window.
    invested = weights[["p>a", "p>b"]].iloc[4].sum()
    assert invested == pytest.approx(0.0 if close_if_none else 1.0, abs=1e-12)


def test_weigh_target():
    algo = algos.WeighTarget("target")

    s = bt.Strategy("s")

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100.0)
    target = pd.DataFrame(index=dts[:2], columns=["c1", "c2"], data=0.5)
    target.loc[dts[1], "c1"] = 1.0
    target.loc[dts[1], "c2"] = 0.0

    s.setup(data, target=target)

    s.update(dts[0])
    assert algo(s)
    weights = s.temp["weights"]
    assert len(weights) == 2
    assert weights["c1"] == pytest.approx(0.5)
    assert weights["c2"] == pytest.approx(0.5)

    s.update(dts[1])
    assert algo(s)
    weights = s.temp["weights"]
    assert len(weights) == 2
    assert weights["c1"] == pytest.approx(1.0)
    assert weights["c2"] == pytest.approx(0.0)

    s.update(dts[2])
    previous = s.temp["weights"]
    assert not algo(s)
    assert s.temp["weights"] is previous


@pytest.mark.parametrize("dtype", ["int64", "uint64", "Int64"])
@pytest.mark.parametrize("named", [False, True])
@pytest.mark.parametrize("modifier", ["target-vol", "limit-deltas"])
def test_weigh_target_integer_weights_reach_fractional_rebalance(dtype, named, modifier):
    dates = pd.date_range("2024-01-01", periods=7)
    returns = [0.1, -0.1, 0.2, -0.2, 0.15, -0.05]
    prices = pd.DataFrame({"a": 100 * np.cumprod([1.0] + [1 + r for r in returns]), "b": 100.0}, index=dates)
    targets = pd.DataFrame([[1, 0]], index=dates[-1:], columns=prices.columns, dtype=dtype)
    original = pickle.loads(pickle.dumps(targets))
    adjustment = algos.TargetVol(0.1) if modifier == "target-vol" else algos.LimitDeltas(0.1)
    strategy = bt.Strategy("s", [algos.RunOnDate(dates[-1]), algos.WeighTarget("targets" if named else targets), adjustment, algos.Rebalance()])
    backtest = bt.Backtest(
        strategy, prices, initial_capital=1000.0, integer_positions=False,
        additional_data={"targets": targets} if named else None, progress_bar=False,
    )

    backtest.run()

    # The six literal returns have sample variance 37/1500. With one unit
    # target, annual risk is sqrt(252 * 37/1500); the delta limit instead
    # permits 10% of a previously uninvested portfolio.
    weight = 0.1 / np.sqrt(252 * 37 / 1500) if modifier == "target-vol" else 0.1
    expected_position = weight * 1000.0 / prices.at[dates[-1], "a"]
    assert backtest.strategy["a"].position == pytest.approx(expected_position, rel=1e-12)
    assert backtest.strategy.capital == pytest.approx(1000.0 * (1 - weight))
    assert backtest.strategy.value == pytest.approx(1000.0)
    pd.testing.assert_frame_equal(targets, original)


@pytest.mark.parametrize(
    "dtype, values, expected_dtype",
    [
        ("int64", [-(2**53), 2**53], "float64"),
        ("uint64", [0, 2**53], "float64"),
        ("Int64", [pd.NA, 1], "float64"),
        ("int64", [1, 2**53 + 1], "int64"),
        ("int64", [-(2**53) - 1, 1], "int64"),
        ("uint64", [1, 2**53 + 1], "uint64"),
        ("uint64", [1, 2**64 - 1], "uint64"),
        ("Int64", [pd.NA, 2**53 + 1], "Int64"),
        ("Int64", [pd.NA, pd.NA], "Int64"),
        ("float32", [0.25, np.nan], "float32"),
        ("float64", [0.25, np.nan], "float64"),
        ("boolean", [True, pd.NA], "boolean"),
        ("object", [1, 0], "object"),
    ],
)
def test_weigh_target_preserves_precision_and_row_metadata(dtype, values, expected_dtype):
    date = pd.Timestamp("2024-01-01")
    targets = pd.DataFrame([values], index=[date], columns=pd.Index(["b", "a"], name="Security"), dtype=dtype)
    targets.attrs = {"purpose": "allocation"}
    original = pickle.loads(pickle.dumps(targets))
    strategy = bt.Strategy("s")
    strategy.now = date

    assert algos.WeighTarget(targets)(strategy)

    # Expected dtypes are explicit: adjacent out-of-range integers must keep
    # their exact values, rather than passing a rounded float comparison.
    expected = original.loc[date].dropna().astype(expected_dtype)
    expected.attrs = {"purpose": "allocation"}
    weights = strategy.temp["weights"]
    pd.testing.assert_series_equal(weights, expected)
    assert weights.attrs == expected.attrs
    if expected_dtype == "float64" and len(weights):
        weights.iloc[0] = 0.125
    pd.testing.assert_frame_equal(targets, original)


@pytest.mark.parametrize(
    "target, expected",
    [
        (0.1, 0.1),
        ({"a": np.float16(0.1), "b": np.float32(0.1)}, 0.10000000149011612),
    ],
)
def test_target_vol_reads_replacement_weights_during_scaling(target, expected):
    dates = pd.date_range("2024-01-01", periods=4)
    prices = pd.DataFrame({"a": [100.0, 110.0, 110.0, 121.0], "b": [100.0, 110.0, 110.0, 121.0]}, index=dates)
    strategy = bt.Strategy("s")
    strategy.setup(prices)
    strategy.update(dates[-1])

    class ReplacingWeights(dict):
        def __setitem__(self, key, value):
            strategy.temp["weights"] = {key: value, "b": 0.75}

    strategy.temp["weights"] = ReplacingWeights(a=0.5, b=0.5)
    assert algos.TargetVol(target, lookback=pd.DateOffset(days=3))(strategy)
    # The first write replaces b's weight. Use the represented target with that new weight.
    assert strategy.temp["weights"]["b"] == pytest.approx(0.75 * expected / np.sqrt(0.84), rel=1e-12)


@pytest.mark.parametrize("dtype", ["bool", "boolean"])
@pytest.mark.parametrize("named", [False, True], ids=["direct", "named"])
@pytest.mark.parametrize(
    ("modifier", "fraction"),
    [
        pytest.param(algos.LimitDeltas(0.25), 0.25, id="delta"),
        # Returns of 0.1, 0 and 0.1 have sample variance 1/300.
        pytest.param(algos.TargetVol(0.1, lookback=pd.DateOffset(days=3)), 0.1 / np.sqrt(0.84), id="volatility"),
    ],
)
def test_fractional_modifiers_accept_boolean_targets(dtype, named, modifier, fraction):
    dates = pd.date_range("2024-01-01", periods=5)
    prices = pd.DataFrame({"a": [100.0, 110.0, 110.0, 121.0, 133.1], "b": 100.0}, index=dates)
    targets = pd.DataFrame({"a": [True], "b": [False]}, index=dates[3:4], dtype=dtype)
    original = targets.copy(deep=True)
    strategy = bt.Strategy("s", [algos.WeighTarget("targets" if named else targets), modifier, algos.Rebalance()])
    backtest = bt.Backtest(
        strategy,
        prices,
        initial_capital=1000.0,
        integer_positions=False,
        additional_data={"targets": targets} if named else None,
    )
    backtest.run()

    assert backtest.strategy["a"].position == pytest.approx(1000.0 * fraction / 121.0)
    assert backtest.strategy.capital == pytest.approx(1000.0 * (1 - fraction))
    assert backtest.strategy.value == pytest.approx(1000.0 * (1 + 0.1 * fraction))
    pd.testing.assert_frame_equal(targets, original)


@pytest.mark.parametrize(
    ("price_tz", "weights_tz"),
    [(None, None), ("America/New_York", None), ("America/New_York", "America/New_York")],
    ids=["naive", "naive-weights", "aware-weights"],
)
def test_weigh_target_reads_naive_dates_in_backtest_timezone(price_tz, weights_tz):
    dates = pd.date_range("2024-06-03", periods=3)
    data = pd.DataFrame({"a": [100.0, 101.0, 102.0], "b": [50.0, 51.0, 52.0]}, index=dates.tz_localize(price_tz))
    weights = pd.DataFrame({"a": [0.5], "b": [0.5]}, index=dates[:1].tz_localize(weights_tz))
    strategy = bt.Strategy("s", [algos.WeighTarget(weights), algos.Rebalance()], children=["a", "b"])
    backtest = bt.Backtest(strategy, data, initial_capital=10000.0, progress_bar=False)
    backtest.run()

    assert backtest.strategy.positions.to_dict("list") == {"a": [0.0, 50.0, 50.0, 50.0], "b": [0.0, 100.0, 100.0, 100.0]}


def test_weigh_target_rejects_ambiguous_naive_date():
    dates = pd.date_range("2024-11-03 04:30", periods=3, freq="h", tz="UTC").tz_convert("America/New_York")
    # The second and third bars both read 01:30 in New York.
    weights = pd.DataFrame({"a": [1.0]}, index=[dates[2].tz_localize(None)])
    algo = algos.WeighTarget(weights)
    s = bt.Strategy("s", children=["a"])
    s.setup(pd.DataFrame({"a": 100.0}, index=dates))
    s.update(dates[1])

    with pytest.raises(Exception, match="(?i)ambiguous"):
        algo(s)
    assert "weights" not in s.temp

    # An aware date identifies exactly which of the two bars to use.
    weights.index = dates[2:]
    assert not algo(s)
    s.update(dates[2])
    assert algo(s)
    assert s.temp["weights"].tolist() == [1.0]


def test_weigh_inv_vol():
    algo = algos.WeighInvVol(lookback=pd.DateOffset(days=5))

    s = bt.Strategy("s")

    dts = pd.date_range("2010-01-01", periods=5)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100.0)

    # high vol c1
    data.loc[dts[1], "c1"] = 105
    data.loc[dts[2], "c1"] = 95
    data.loc[dts[3], "c1"] = 105
    data.loc[dts[4], "c1"] = 95

    # low vol c2
    data.loc[dts[1], "c2"] = 100.1
    data.loc[dts[2], "c2"] = 99.9
    data.loc[dts[3], "c2"] = 100.1
    data.loc[dts[4], "c2"] = 99.9

    s.setup(data)
    s.update(dts[4])
    s.temp["selected"] = ["c1", "c2"]

    assert algo(s)
    weights = s.temp["weights"]
    assert len(weights) == 2
    assert weights["c2"] > weights["c1"]
    assert weights["c1"] == pytest.approx(0.020, 3)
    assert weights["c2"] == pytest.approx(0.980, 3)


def _make_inv_vol_bar_prices() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "A": [50, 100, 110, 99, 108.9, 98.01, 999, 9999],
            "B": [500, 100, 140, 98, 99.96, 97.9608, 777, 888],
        },
        index=pd.to_datetime(
            [
                "2023-12-22",
                "2023-12-25",
                "2023-12-26",
                "2023-12-27",
                "2023-12-28",
                "2023-12-29",
                "2024-01-02",
                "2024-01-03",
            ]
        ),
    )


@pytest.mark.parametrize(
    "lookback, return_samples",
    [
        (5, [[0.1, -0.1, 0.1, -0.1], [0.4, -0.3, 0.02, -0.02]]),
        (np.int64(5), [[0.1, -0.1, 0.1, -0.1], [0.4, -0.3, 0.02, -0.02]]),
        (np.uint64(5), [[0.1, -0.1, 0.1, -0.1], [0.4, -0.3, 0.02, -0.02]]),
        (pd.DateOffset(days=5), [[0.1, -0.1], [0.02, -0.02]]),
    ],
)
def test_weigh_inv_vol_lagged_lookback_reaches_rebalance(lookback, return_samples):
    prices = _make_inv_vol_bar_prices()
    date = pd.Timestamp("2024-01-02")
    strategy = bt.Strategy(
        "s",
        [
            algos.RunOnDate(date),
            algos.SelectAll(),
            algos.WeighInvVol(lookback=lookback, lag=pd.DateOffset(days=1)),
            algos.Rebalance(),
        ],
    )
    backtest = bt.Backtest(
        strategy,
        prices,
        initial_capital=1_000_000,
        integer_positions=False,
        progress_bar=False,
    )
    backtest.run()

    # The Jan 1 cutoff is a holiday: five rows use Dec 25-29, five days Dec 27-29.
    expected = 1.0 / np.array([np.std(sample, ddof=1) for sample in return_samples])
    expected /= expected.sum()
    np.testing.assert_allclose(backtest.security_weights.loc[date, ["A", "B"]], expected)
    np.testing.assert_allclose(
        [backtest.strategy[name].positions.loc[date] for name in ("A", "B")],
        expected * 1_000_000 / prices.loc[date, ["A", "B"]].to_numpy(),
    )


def test_weigh_inv_vol_bar_lookback_uses_short_available_history():
    prices = _make_inv_vol_bar_prices().iloc[2:]
    strategy = bt.Strategy("s")
    strategy.setup(prices)
    strategy.update(pd.Timestamp("2024-01-02"))
    strategy.temp["selected"] = ["A", "B"]

    assert algos.WeighInvVol(lookback=10, lag=pd.DateOffset(days=1))(strategy)

    # Only Dec 26-29 are available before the cutoff.
    samples = [[-0.1, 0.1, -0.1], [-0.3, 0.02, -0.02]]
    expected = 1.0 / np.array([np.std(sample, ddof=1) for sample in samples])
    expected /= expected.sum()
    np.testing.assert_allclose(strategy.temp["weights"].loc[["A", "B"]], expected)


@pytest.mark.parametrize("selected, expected", [([], {}), (["A"], {"A": 1.0}), (["A", "B"], {})])
def test_weigh_inv_vol_one_bar_and_selection_shortcuts(selected, expected):
    prices = _make_inv_vol_bar_prices()
    strategy = bt.Strategy("s")
    strategy.setup(prices)
    strategy.update(prices.index[-1])
    strategy.temp["selected"] = selected

    assert algos.WeighInvVol(lookback=1)(strategy)
    assert dict(strategy.temp["weights"]) == expected


@pytest.mark.parametrize("lookback", [True, False, np.bool_(True), np.bool_(False), 0, -1, np.int64(0), np.int64(-2)])
def test_weigh_inv_vol_rejects_invalid_bar_counts(lookback):
    with pytest.raises(ValueError, match="positive integer"):
        algos.WeighInvVol(lookback=lookback)


def _make_inv_vol_missing_data() -> pd.DataFrame:
    dates = pd.date_range("2020-01-01", periods=9)
    returns = pd.DataFrame(
        {
            "A": [0, 0.08, -0.04, 0.01, 0.06, -0.03, 0.02, -0.01, 0.03],
            "B": [0, 0.01, 0.015, -0.005, 0.012, 0.008, -0.004, 0.009, 0.006],
            "C": [0, 0.03, -0.02, 0.01, 0.04, -0.01, 0.02, -0.015, 0.025],
        },
        index=dates,
    )
    prices = 100 * (1 + returns).cumprod()

    # Combine complete, gappy, all-missing, and zero-volatility columns.
    prices["D"] = np.nan
    prices["E"] = 100.0
    prices.loc[dates[4], ["C", "E"]] = np.nan
    return prices


@pytest.mark.parametrize("dtype", ["float64", "Float64"])
@pytest.mark.parametrize("lookback", [pd.DateOffset(days=20), 9])
def test_weigh_inv_vol_missing_data_is_column_local(dtype: str, lookback):
    prices = _make_inv_vol_missing_data().astype(dtype)
    strategy = bt.Strategy("s")
    strategy.setup(prices)
    strategy.update(prices.index[-1])
    strategy.temp["selected"] = list(prices.columns)

    algo = algos.WeighInvVol(lookback=lookback, lag=pd.DateOffset(days=0))
    assert algo(strategy)

    # Calculate the sample volatility from each asset's explicit valid returns.
    return_samples = [
        [0.08, -0.04, 0.01, 0.06, -0.03, 0.02, -0.01, 0.03],
        [0.01, 0.015, -0.005, 0.012, 0.008, -0.004, 0.009, 0.006],
        [0.03, -0.02, 0.01, 0.02, -0.015, 0.025],
    ]
    expected = 1.0 / np.array([np.std(sample, ddof=1) for sample in return_samples])
    expected /= expected.sum()

    # Missing-only and zero-volatility assets remain excluded from the weights.
    weights = strategy.temp["weights"]
    assert isinstance(weights, pd.Series)
    assert weights.index.tolist() == ["A", "B", "C"]
    np.testing.assert_allclose(weights.to_numpy(dtype=float), expected)


def test_weigh_inv_vol_missing_data_reaches_rebalance():
    prices = _make_inv_vol_missing_data()
    final_weights = {}

    # Compare equivalent public stacks with and without the unrelated gappy asset.
    for columns in (["A", "B"], ["A", "B", "C"]):
        strategy = bt.Strategy(
            "s",
            [
                algos.RunOnDate(prices.index[-1]),
                algos.SelectAll(),
                algos.WeighInvVol(lookback=pd.DateOffset(days=20), lag=pd.DateOffset(days=0)),
                algos.Rebalance(),
            ],
        )
        backtest = bt.Backtest(
            strategy,
            prices.reindex(columns=columns),
            initial_capital=1_000_000,
            integer_positions=False,
            progress_bar=False,
        )
        backtest.run()
        final_weights[tuple(columns)] = {name: backtest.strategy.children[name].weight for name in columns}

    # Adding C may change normalization, but not A's share of unchanged A and B.
    weights_ab = final_weights[("A", "B")]
    weights_abc = final_weights[("A", "B", "C")]
    share_ab = weights_ab["A"] / (weights_ab["A"] + weights_ab["B"])
    share_abc = weights_abc["A"] / (weights_abc["A"] + weights_abc["B"])
    assert share_abc == pytest.approx(share_ab)


@mock.patch("ffn.calc_mean_var_weights")
def test_weigh_mean_var(mock_mv):
    algo = algos.WeighMeanVar(lookback=pd.DateOffset(days=5))

    mock_mv.return_value = pd.Series({"c1": 0.3, "c2": 0.7})

    s = bt.Strategy("s")

    dts = pd.date_range("2010-01-01", periods=5)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100.0)

    s.setup(data)
    s.update(dts[4])
    s.temp["selected"] = ["c1", "c2"]

    assert algo(s)
    assert mock_mv.called
    rets = mock_mv.call_args[0][0]
    assert len(rets) == 4
    assert "c1" in rets
    assert "c2" in rets

    weights = s.temp["weights"]
    assert len(weights) == 2
    assert weights["c1"] == pytest.approx(0.3)
    assert weights["c2"] == pytest.approx(0.7)


@pytest.mark.parametrize("bounds", [(0.0, 0.6), (1.2, 2.0), (None, 0.6), (1.2, None)])
def test_weigh_mean_var_rejects_infeasible_single_asset_bounds(bounds):
    strategy = bt.Strategy("s")
    strategy.temp["selected"] = ["a"]
    original_weights = {"old": 0.5}
    strategy.temp["weights"] = original_weights

    # Full investment fixes the only weight at one; neither bound may exclude it.
    with pytest.raises(ValueError, match="include 1"):
        algos.WeighMeanVar(bounds=bounds)(strategy)

    assert strategy.temp["weights"] is original_weights
    assert original_weights == {"old": 0.5}


@pytest.mark.parametrize(
    "bounds",
    [(0.0, 1.0), (1.0, 1.0), (-1.0, 2.0), (None, 1.0), (1.0, None), (None, None), None, ("0", "1"), (np.array([0.0]), np.array([1.0]))],
)
def test_weigh_mean_var_preserves_feasible_single_asset_without_history(bounds):
    strategy = bt.Strategy("s")
    strategy.temp["selected"] = ["a"]

    # Feasibility needs no estimator or price history, including native scalar coercions.
    assert algos.WeighMeanVar(bounds=bounds)(strategy)
    assert strategy.temp["weights"] == {"a": 1.0}


def test_weigh_mean_var_preserves_empty_selection_with_infeasible_bounds():
    strategy = bt.Strategy("s")
    strategy.temp["selected"] = []

    assert algos.WeighMeanVar(bounds=(0.0, 0.6))(strategy)
    assert strategy.temp["weights"] == {}


def test_weigh_mean_var_rejection_prevents_single_asset_rebalance():
    dates = pd.date_range("2024-01-01", periods=7)
    prices = pd.DataFrame(
        {"a": [100.0, 101.0, 100.5, 102.0, 101.5, 103.0, 102.5], "b": [100.0, 99.5, 100.5, 99.0, 100.0, 99.5, 100.5]},
        index=dates,
    )
    signal = pd.DataFrame(True, index=dates, columns=prices.columns)
    signal.loc[dates[-1], "b"] = False
    strategy = bt.Strategy("s", children=["a", "b"])
    strategy.use_integer_positions(False)
    strategy.setup(prices)
    strategy.update(dates[3])
    strategy.adjust(1000.0)
    stack = bt.AlgoStack(algos.SelectWhere(signal), algos.WeighMeanVar(bounds=(0.0, 0.6), covar_method="standard"), algos.Rebalance())

    assert stack(strategy)
    assert sum(strategy.temp["weights"].values) == pytest.approx(1.0)
    for name in prices:
        assert 0.4 - 1e-8 <= strategy[name].position * prices.loc[dates[3], name] / strategy.value <= 0.6 + 1e-8

    # A later signal leaves one asset. Rejection must precede selling the other holding.
    strategy.update(dates[-1])
    original_weights = strategy.temp["weights"]
    positions = {name: strategy[name].position for name in prices}
    cash = strategy.capital
    with pytest.raises(ValueError, match="include 1"):
        stack(strategy)

    assert strategy.temp["selected"] == ["a"]
    assert strategy.temp["weights"] is original_weights
    assert {name: strategy[name].position for name in prices} == positions
    assert strategy.capital == cash


def test_weigh_randomly():
    s = bt.Strategy("s")
    s.temp["selected"] = ["c1", "c2", "c3"]

    algo = algos.WeighRandomly()
    assert algo(s)
    weights = s.temp["weights"]
    assert len(weights) == 3
    assert sum(weights.values()) == pytest.approx(1.0)

    algo = algos.WeighRandomly((0.3, 0.5), 0.95)
    assert algo(s)
    weights = s.temp["weights"]
    assert len(weights) == 3
    assert sum(weights.values()) == pytest.approx(0.95)
    for c in s.temp["selected"]:
        assert weights[c] <= 0.5
        assert weights[c] >= 0.3


def test_weigh_randomly_counts_distinct_tickers():
    dates = pd.date_range("2024-01-01", periods=2)
    strategy = bt.Strategy("s")
    strategy.setup(pd.DataFrame({"a": 100.0, "b": 100.0}, index=dates))
    strategy.update(dates[0])

    assert algos.SelectThese(["b", "a", "b"])(strategy)
    # Two tickers must each get the upper bound to reach the requested total.
    assert algos.WeighRandomly((0.25, 0.375), weight_sum=0.75)(strategy)
    assert list(strategy.temp["weights"].items()) == [("b", 0.375), ("a", 0.375)]
    assert strategy.temp["selected"] == ["b", "a", "b"]


@pytest.mark.parametrize("bounds", [(0.6, 1.0), (0.0, 0.4), (0.8, 0.2)])
@pytest.mark.parametrize("selected", [["c1", "c2"], ["c1", "c2", "c1"]])
def test_weigh_randomly_rejects_infeasible_bounds_without_changing_weights(bounds, selected):
    strategy = bt.Strategy("s")
    strategy.temp["selected"] = selected
    original_weights = {"c1": 0.5, "c2": 0.5}
    strategy.temp["weights"] = original_weights

    # Rejection at the weight owner must precede replacement of valid targets.
    with pytest.raises(ValueError):
        algos.WeighRandomly(bounds)(strategy)

    assert strategy.temp["weights"] is original_weights


def test_weigh_randomly_rejection_prevents_rebalance_liquidation():
    dates = pd.date_range("2026-01-01", periods=1)
    prices = pd.DataFrame({"c1": [100.0], "c2": [100.0]}, index=dates)
    strategy = bt.Strategy("s", children=["c1", "c2"])
    strategy.setup(prices)
    strategy.update(dates[0])
    strategy.adjust(1000.0)
    strategy.allocate(500.0, "c1")
    strategy.allocate(500.0, "c2")
    strategy.temp["selected"] = ["c1", "c2"]
    original_weights = {"c1": 0.5, "c2": 0.5}
    strategy.temp["weights"] = original_weights

    # The real weighting-to-rebalance chain must stop before selling either holding.
    stack = bt.AlgoStack(algos.WeighRandomly((0.6, 1.0)), algos.Rebalance())
    with pytest.raises(ValueError, match="solution not possible"):
        stack(strategy)

    assert strategy.temp["weights"] is original_weights
    assert strategy["c1"].position == 5.0
    assert strategy["c2"].position == 5.0
    assert strategy.capital == 0.0
    assert strategy.value == 1000.0


def test_weigh_randomly_accepts_empty_selection():
    strategy = bt.Strategy("s")
    strategy.temp["selected"] = []

    assert algos.WeighRandomly()(strategy)
    assert strategy.temp["weights"] == {}


@pytest.mark.parametrize("bounds", [(0.5, 1.0), (0.0, 0.5)])
def test_weigh_randomly_accepts_exact_feasibility_boundary(bounds):
    strategy = bt.Strategy("s")
    strategy.temp["selected"] = ["c1", "c2"]

    assert algos.WeighRandomly(bounds)(strategy)
    assert strategy.temp["weights"] == pytest.approx({"c1": 0.5, "c2": 0.5})


def test_set_stat():
    s = bt.Strategy("s")

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100.0)
    data.loc[dts[1], "c1"] = 105
    data.loc[dts[1], "c2"] = 95

    stat = pd.DataFrame(index=dts, columns=["c1", "c2"], data=4.0)
    stat.loc[dts[1], "c1"] = 5.0
    stat.loc[dts[1], "c2"] = 6.0

    algo = algos.SetStat("test_stat")
    assert algo.name == "SetStat"

    s.setup(data, test_stat=stat)
    s.update(dts[0])
    print()
    print(s.get_data("test_stat"))
    assert algo(s)
    stat = s.temp["stat"]
    assert stat["c1"] == pytest.approx(4.0)
    assert stat["c2"] == pytest.approx(4.0)

    s.update(dts[1])
    assert algo(s)
    stat = s.temp["stat"]
    assert stat["c1"] == pytest.approx(5.0)
    assert stat["c2"] == pytest.approx(6.0)


def test_set_stat_legacy():
    s = bt.Strategy("s")

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100.0)
    data.loc[dts[1], "c1"] = 105
    data.loc[dts[1], "c2"] = 95

    stat = pd.DataFrame(index=dts, columns=["c1", "c2"], data=4.0)
    stat.loc[dts[1], "c1"] = 5.0
    stat.loc[dts[1], "c2"] = 6.0

    algo = algos.SetStat(stat)
    assert algo.name == "SetStat"

    s.setup(data)
    s.update(dts[0])
    assert algo(s)
    stat = s.temp["stat"]
    assert stat["c1"] == pytest.approx(4.0)
    assert stat["c2"] == pytest.approx(4.0)

    s.update(dts[1])
    assert algo(s)
    stat = s.temp["stat"]
    assert stat["c1"] == pytest.approx(5.0)
    assert stat["c2"] == pytest.approx(6.0)


@pytest.mark.parametrize(
    ("price_tz", "stat_tz"),
    [(None, None), ("America/New_York", None), ("America/New_York", "America/New_York")],
    ids=["naive", "naive-stat", "aware-stat"],
)
def test_set_stat_reads_naive_dates_in_backtest_timezone(price_tz, stat_tz):
    dates = pd.date_range("2024-06-03", periods=3)
    data = pd.DataFrame(100.0, index=dates.tz_localize(price_tz), columns=["c1", "c2"])
    stat = pd.DataFrame({"c1": [1.0, 2.0, 3.0], "c2": [4.0, 5.0, 6.0]}, index=dates.tz_localize(stat_tz))
    s = bt.Strategy("s")
    s.setup(data, stat=stat)
    s.update(data.index[2])

    # The third date uses the stat calculated a day earlier.
    assert algos.SetStat("stat", lag=pd.DateOffset(days=1))(s)
    assert s.temp["stat"].tolist() == [2.0, 5.0]


@pytest.mark.parametrize("tz", [None, "America/New_York"])
@pytest.mark.parametrize("lag", [1, 2, 3])
def test_set_stat_lag_on_a_weekend_uses_the_last_bar_before_it(lag, tz):
    dates = pd.bdate_range("2024-05-30", "2024-06-04", tz=tz)  # Thursday to Tuesday
    data = pd.DataFrame(100.0, index=dates, columns=["c1", "c2"])
    stat = pd.DataFrame({"c1": [1.0, 2.0, 3.0, 4.0], "c2": [5.0, 6.0, 7.0, 8.0]}, index=dates)
    s = bt.Strategy("s")
    s.setup(data, stat=stat)
    s.update(dates[2])

    # Monday less one, two or three days is Sunday, Saturday or Friday.
    assert algos.SetStat("stat", lag=pd.DateOffset(days=lag))(s)
    assert s.temp["stat"].tolist() == [2.0, 6.0]


def test_set_stat_lag_keeps_stopping_without_a_stat():
    dates = pd.bdate_range("2024-05-30", "2024-06-04")
    data = pd.DataFrame(100.0, index=dates, columns=["c1", "c2"])
    stat = pd.DataFrame({"c1": [1.0, 3.0], "c2": [5.0, 7.0]}, index=dates[[0, 2]])
    s = bt.Strategy("s")
    s.setup(data, stat=stat)

    # No bar on or before Wednesday.
    s.update(dates[0])
    assert not algos.SetStat("stat", lag=pd.DateOffset(days=1))(s)
    # Friday is the last bar before the weekend, and the table has no stat for it.
    s.update(dates[2])
    assert not algos.SetStat("stat", lag=pd.DateOffset(days=1))(s)
    assert "stat" not in s.temp


def test_set_stat_lag_prefers_the_stat_of_a_day_without_a_bar():
    dates = pd.bdate_range("2024-05-30", "2024-06-04")
    data = pd.DataFrame(100.0, index=dates, columns=["c1"])
    calendar_days = pd.date_range("2024-05-30", "2024-06-04")
    stat = pd.DataFrame({"c1": np.arange(6.0)}, index=calendar_days)
    s = bt.Strategy("s")
    s.setup(data, stat=stat)
    s.update(dates[2])

    assert algos.SetStat("stat", lag=pd.DateOffset(days=1))(s)
    assert s.temp["stat"].tolist() == [3.0]


def test_set_stat_forward_offset_keeps_stopping_without_a_stat():
    dates = pd.bdate_range("2024-05-30", "2024-06-04")
    data = pd.DataFrame({"c1": 100.0}, index=dates)
    stat = pd.DataFrame({"c1": [1.0]}, index=dates[1:2])
    strategy = bt.Strategy("s")
    strategy.setup(data, stat=stat)
    strategy.update(dates[1])

    assert not algos.SetStat("stat", lag=pd.DateOffset(days=-1))(strategy)
    assert "stat" not in strategy.temp


def test_set_stat_lag_rebalances_in_months_that_start_on_a_monday():
    dates = pd.bdate_range("2024-05-01", "2024-07-31")
    data = pd.DataFrame(100.0, index=dates, columns=["c1", "c2"])
    # c1 ranks first until May 30, c2 from May 31.
    stat = pd.DataFrame({"c1": 1.0, "c2": 0.0}, index=dates)
    stat.loc["2024-05-31":, "c2"] = 2.0
    s = bt.Strategy(
        "s",
        [
            algos.RunMonthly(),
            algos.SetStat("stat", lag=pd.DateOffset(days=1)),
            algos.SelectN(1),
            algos.WeighEqually(),
            algos.Rebalance(),
        ],
    )
    backtest = bt.Backtest(s, data, initial_capital=1000.0, additional_data={"stat": stat})
    backtest.run()

    # June 3 is a Monday, so the lagged date is a Sunday. July 1 keeps the same holding.
    trades = backtest.strategy.get_transactions()["quantity"]
    assert trades.to_dict() == {(pd.Timestamp("2024-06-03"), "c2"): 10.0}


def test_stat_total_return():
    algo = algos.StatTotalReturn(lookback=pd.DateOffset(days=3))

    s = bt.Strategy("s")

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100.0)
    data.loc[dts[2], "c1"] = 105
    data.loc[dts[2], "c2"] = 95

    s.setup(data)
    s.update(dts[2])
    s.temp["selected"] = ["c1", "c2"]

    assert algo(s)
    stat = s.temp["stat"]
    assert len(stat) == 2
    assert stat["c1"] == pytest.approx(105.0 / 100 - 1)
    assert stat["c2"] == pytest.approx(95.0 / 100 - 1)


def test_stat_total_return_empty_lookback_window_returns_false():
    dates = pd.bdate_range("2024-01-02", "2024-01-12")
    data = pd.DataFrame(
        {"c1": np.linspace(100.0, 110.0, len(dates)), "c2": np.linspace(100.0, 105.0, len(dates))},
        index=dates,
    )
    strategy = bt.Strategy("s")
    strategy.setup(data)
    # On Monday 2024-01-08, lag=1d & lookback=1d spans [Sat Jan 6, Sun Jan 7] (no trading bars).
    strategy.update(pd.Timestamp("2024-01-08"))
    strategy.temp["selected"] = ["c1", "c2"]

    algo = algos.StatTotalReturn(lookback=pd.DateOffset(days=1), lag=pd.DateOffset(days=1))
    assert algo(strategy) is False
    assert "stat" not in strategy.temp

    # Empty selection on a non-empty date window must still return True with empty stat.
    strategy.update(pd.Timestamp("2024-01-09"))
    strategy.temp["selected"] = []
    assert algo(strategy) is True
    assert strategy.temp["stat"].empty


def test_stat_multi_period_return_empty_lookback_window_returns_false():
    dates = pd.bdate_range("2024-01-02", "2024-01-12")
    data = pd.DataFrame(
        {"c1": np.linspace(100.0, 110.0, len(dates)), "c2": np.linspace(100.0, 105.0, len(dates))},
        index=dates,
    )
    strategy = bt.Strategy("s")
    strategy.setup(data)
    strategy.update(pd.Timestamp("2024-01-08"))
    strategy.temp["selected"] = ["c1", "c2"]

    algo = algos.StatMultiPeriodReturn(
        lookbacks=[pd.DateOffset(days=5), pd.DateOffset(days=1)],
        lag=pd.DateOffset(days=1),
    )
    assert algo(strategy) is False
    assert "stat" not in strategy.temp

    # End-to-end backtest skips the Monday gap without crashing or liquidating holdings.
    strat = bt.Strategy(
        "mom",
        [
            algos.SelectAll(),
            algos.SelectMomentum(1, lookback=pd.DateOffset(days=1), lag=pd.DateOffset(days=1)),
            algos.WeighEqually(),
            algos.Rebalance(),
        ],
    )
    res = bt.run(bt.Backtest(strat, data, progress_bar=False))
    assert res.backtests["mom"].strategy.positions.loc[pd.Timestamp("2024-01-08")].sum() > 0


@pytest.mark.parametrize(
    "make_stat",
    [
        algos.StatTotalReturn,
        lambda lookback: algos.StatMultiPeriodReturn([lookback]),
    ],
    ids=["total", "multi_period"],
)
@pytest.mark.parametrize("rows", ["within_window", "before_window", "empty"])
def test_return_stats_accept_string_slice_bounds(make_stat, rows):
    date = pd.Timestamp("2024-01-08")
    prices = pd.DataFrame({"a": [100.0, 110.0]}, index=pd.date_range("2024-01-07", periods=2))
    if rows == "before_window":
        prices.index -= pd.DateOffset(days=7)
    elif rows == "empty":
        prices = prices.iloc[:0]

    calls = []

    class TextOffset:
        def __rsub__(self, end):
            calls.append("offset")
            return (end - pd.DateOffset(days=1)).isoformat()

    class Target:
        now = date
        temp = {"selected": ["a"]}

        @property
        def universe(self):
            calls.append("universe")
            return prices

    target = Target()
    result = make_stat(TextOffset())(target)
    assert calls == (["universe"] if rows == "empty" else ["universe", "universe", "offset"])
    if rows == "within_window":
        assert result is True
        assert target.temp["stat"]["a"] == pytest.approx(0.1)
    else:
        assert result is False
        assert "stat" not in target.temp


def test_stat_multi_period_return():
    dts = pd.date_range("2010-01-01", periods=5)
    data = pd.DataFrame(
        {
            "c1": [100.0, 100.0, 100.0, 100.0, 130.0],
            "c2": [50.0, 100.0, 100.0, 100.0, 110.0],
        },
        index=dts,
    )
    strategy = bt.Strategy("s")
    strategy.setup(data)
    strategy.update(dts[-1])
    strategy.temp["selected"] = ["c1", "c2"]
    algo = algos.StatMultiPeriodReturn(lookbacks=[pd.DateOffset(days=1), pd.DateOffset(days=4)])

    assert algo(strategy)
    assert strategy.temp["stat"]["c1"] == pytest.approx(0.3)
    assert strategy.temp["stat"]["c2"] == pytest.approx(0.65)


@pytest.mark.parametrize("strategy_type", [bt.Strategy, bt.FixedIncomeStrategy])
@pytest.mark.parametrize("dtype", ["float64", "Float64"])
def test_stat_multi_period_return_weighted_lagged_endpoints(strategy_type, dtype):
    dates = pd.date_range("2020-01-01", periods=6)
    data = pd.DataFrame({"a": [100.0, 110.0, 120.0, 130.0, 150.0, 999.0], "b": [50.0, 60.0, 70.0, np.nan, 90.0, 999.0]}, index=dates, dtype=dtype)
    original = data.copy(deep=True)
    strategy = strategy_type("s")
    strategy.setup(data)
    strategy.update(dates[-1])
    strategy.temp["selected"] = ["b", "a"]
    algo = algos.StatMultiPeriodReturn([pd.DateOffset(days=1), pd.DateOffset(days=4)], weights=[1, 3], lag=pd.DateOffset(days=1))

    assert algo(strategy)
    # The lag excludes 999; missing endpoints stay missing, without filling or reordering.
    expected = pd.Series([pd.NA if dtype == "Float64" else np.nan, (150 / 130 - 1) / 4 + 3 * (150 / 100 - 1) / 4], index=["b", "a"], dtype=object if dtype == "Float64" else float)
    pd.testing.assert_series_equal(strategy.temp["stat"], expected)
    pd.testing.assert_frame_equal(data, original)


@pytest.mark.parametrize("selection", ["callable", "boolean"])
def test_stat_multi_period_return_nonstandard_selection(selection):
    dates = pd.date_range("2020-01-01", periods=4)
    data = pd.DataFrame(np.arange(16).reshape(4, 4) + 100.0, index=dates, columns=list("abcd"))
    strategy = bt.Strategy("s")
    strategy.setup(data)
    strategy.update(dates[-1])
    calls = []

    def alternating(frame):
        calls.append(None)
        return ["a"] if len(calls) % 2 else ["b"]

    strategy.temp["selected"] = alternating if selection == "callable" else [True, False, True, False]
    algo = algos.StatMultiPeriodReturn([pd.DateOffset(days=1), pd.DateOffset(days=3)])
    assert algo(strategy)
    # [] and .loc interpret boolean masks differently; callables run for every lookup.
    if selection == "callable":
        assert len(calls) == 3
        assert list(strategy.temp["stat"].index) == ["b", "a"]
        assert strategy.temp["stat"].isna().all()
    else:
        expected = pd.Series([(112 / 108 - 1 + 112 / 100 - 1) / 2, (114 / 110 - 1 + 114 / 102 - 1) / 2], index=["a", "c"])
        pd.testing.assert_series_equal(strategy.temp["stat"], expected)


@pytest.mark.parametrize("column_kind", ["hierarchical", "categorical"])
def test_stat_multi_period_return_column_metadata(column_kind):
    dates = pd.date_range("2020-01-01", periods=4)
    columns = pd.MultiIndex.from_tuples([("a", "x"), ("a", "y"), ("b", "x")]) if column_kind == "hierarchical" else pd.CategoricalIndex(["a", "b", "c"])
    data = pd.DataFrame(np.arange(12).reshape(4, 3) + 100.0, index=dates, columns=columns)
    original = data.copy(deep=True)
    selected = ["b", "a"]
    strategy = bt.Strategy("s")
    strategy.setup(data)
    strategy.update(dates[-1])
    strategy.temp["selected"] = selected

    # Native categorical selections warn per lookup on older pandas; preserve that
    # behavior without requiring a warning that newer supported versions removed.
    with warnings.catch_warnings(record=True) as expected_warnings:
        warnings.simplefilter("always")
        data[selected]
        data.loc[dates[-2] : dates[-1], selected]
        data.loc[dates[0] : dates[-1], selected]
    with warnings.catch_warnings(record=True) as actual_warnings:
        warnings.simplefilter("always")
        assert algos.StatMultiPeriodReturn([pd.DateOffset(days=1), pd.DateOffset(days=3)])(strategy)

    assert [(w.category, str(w.message)) for w in actual_warnings] == [(w.category, str(w.message)) for w in expected_warnings]
    if column_kind == "hierarchical":
        expected = pd.Series([(111 / 108 - 1 + 111 / 102 - 1) / 2, (109 / 106 - 1 + 109 / 100 - 1) / 2, (110 / 107 - 1 + 110 / 101 - 1) / 2], index=columns.take([2, 0, 1]))
    else:
        expected = pd.Series([(110 / 107 - 1 + 110 / 101 - 1) / 2, (109 / 106 - 1 + 109 / 100 - 1) / 2], index=columns.take([1, 0]))
    pd.testing.assert_series_equal(strategy.temp["stat"], expected)
    pd.testing.assert_frame_equal(data, original)


def test_stat_multi_period_return_observable_universe():
    dates = pd.date_range("2020-01-01", periods=3)

    class ChangingUniverse:
        now = dates[-1]

        def __init__(self):
            self.temp = {"selected": ["a"]}
            self.reads = 0

        @property
        def universe(self):
            self.reads += 1
            return pd.DataFrame({"a": [100.0, 100.0, 100.0 + self.reads]}, index=dates)

    target = ChangingUniverse()
    assert algos.StatMultiPeriodReturn([pd.DateOffset(days=1), pd.DateOffset(days=2)])(target)
    # A caller-owned universe may publish new prices on each read.
    assert target.reads == 3
    assert target.temp["stat"]["a"] == pytest.approx((0.02 + 0.03) / 2)


def test_stat_multi_period_return_offset_publication():
    dates = pd.date_range("2020-01-01", periods=3)
    strategy = bt.Strategy("s")
    strategy.setup(pd.DataFrame({"a": [100.0, 100.0, 100.0]}, index=dates))
    strategy.update(dates[-1])
    strategy.temp["selected"] = ["a"]

    class PublishingOffset:
        def __rsub__(self, stamp):
            strategy.universe.loc[dates[-1], "a"] = 120.0
            return stamp - pd.DateOffset(days=2)

    algo = algos.StatMultiPeriodReturn([pd.DateOffset(days=1), PublishingOffset()])
    assert algo(strategy)
    # The second offset publishes after the first reduction, before its own price read.
    assert strategy.temp["stat"]["a"] == pytest.approx(0.1)


def test_stat_multi_period_return_preserves_first_failure():
    dates = pd.date_range("2020-01-01", periods=3)
    strategy = bt.Strategy("s")
    strategy.setup(pd.DataFrame({"a": 100.0}, index=dates))
    strategy.update(dates[-1])
    strategy.temp.update(selected=["a"], stat="previous")
    algo = algos.StatMultiPeriodReturn([pd.DateOffset(days=-1), pd.DateOffset(years=10000)])

    # The empty first window fails before evaluating the invalid later offset.
    with pytest.raises(IndexError):
        algo(strategy)
    assert strategy.temp["stat"] == "previous"


def test_stat_multi_period_return_validation():
    lookbacks = [pd.DateOffset(days=1), pd.DateOffset(days=2)]

    with pytest.raises(ValueError, match="lookbacks cannot be empty"):
        algos.StatMultiPeriodReturn([])
    with pytest.raises(ValueError, match="same length"):
        algos.StatMultiPeriodReturn(lookbacks, weights=[1])
    with pytest.raises(ValueError, match="non-negative"):
        algos.StatMultiPeriodReturn(lookbacks, weights=[-1, 2])
    with pytest.raises(ValueError, match="sum to zero"):
        algos.StatMultiPeriodReturn(lookbacks, weights=[0, 0])

    algo = algos.StatMultiPeriodReturn(lookbacks, weights=[1e-9, 1e-9])
    assert algo.weights == pytest.approx([0.5, 0.5])


@pytest.mark.parametrize(
    "weights",
    [
        pytest.param([1.0, np.nan], id="nan"),
        pytest.param([1.0, np.inf], id="positive-infinity"),
        pytest.param([1.0, -np.inf], id="negative-infinity"),
        pytest.param([np.inf, -np.inf], id="opposite-infinities"),
        pytest.param([np.finfo(float).max, np.finfo(float).max], id="non-finite-sum"),
    ],
)
def test_stat_multi_period_return_rejects_non_finite_weights(weights: list[float]):
    lookbacks = [pd.DateOffset(days=1), pd.DateOffset(days=2)]

    # Validate both caller values and their derived sum before normalization.
    with np.errstate(over="raise", invalid="raise"), pytest.raises(ValueError, match="weights and their sum must be finite"):
        algos.StatMultiPeriodReturn(lookbacks, weights=weights)


def test_select_momentum_rejects_non_finite_weights_before_rebalancing():
    dates = pd.date_range("2020-01-01", periods=5)
    prices = pd.DataFrame(
        {
            "c1": [50.0, 100.0, 100.0, 100.0, 100.0],
            "c2": [100.0, 100.0, 100.0, 50.0, 100.0],
        },
        index=dates,
    )
    strategy = bt.Strategy("s")
    strategy.setup(prices)
    strategy.update(dates[-1])
    strategy.adjust(2000.0)
    strategy.allocate(1000.0, "c1")
    strategy.allocate(1000.0, "c2")
    strategy.temp["selected"] = ["c1", "c2"]

    # Rejection must precede the empty-selection path that would liquidate both holdings.
    with pytest.raises(ValueError, match="weights and their sum must be finite"):
        algos.SelectMomentum(
            n=1,
            lookback=[pd.DateOffset(days=1), pd.DateOffset(days=4)],
            weights=[1.0, np.nan],
        )(strategy)
        algos.WeighEqually()(strategy)
        algos.Rebalance()(strategy)

    assert strategy.temp["selected"] == ["c1", "c2"]
    assert "stat" not in strategy.temp
    assert "weights" not in strategy.temp
    assert strategy["c1"].position == 10.0
    assert strategy["c2"].position == 10.0
    assert strategy.capital == 0.0
    assert strategy.value == 2000.0


def test_stat_multi_period_return_lag_and_history():
    dts = pd.date_range("2010-01-01", periods=5)
    data = pd.DataFrame({"c1": [100.0, 110.0, 120.0, 130.0, 200.0]}, index=dts)
    strategy = bt.Strategy("s")
    strategy.setup(data)
    strategy.update(dts[-1])
    strategy.temp["selected"] = ["c1"]

    algo = algos.StatMultiPeriodReturn(
        [pd.DateOffset(days=1)],
        lag=pd.DateOffset(days=1),
    )
    assert algo(strategy)
    assert strategy.temp["stat"]["c1"] == pytest.approx(130.0 / 120.0 - 1)

    algo = algos.StatMultiPeriodReturn(
        [pd.DateOffset(days=1)],
        lag=pd.DateOffset(days=5),
    )
    assert not algo(strategy)


def test_select_n():
    algo = algos.SelectN(n=1, sort_descending=True)

    s = bt.Strategy("s")

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100.0)
    data.loc[dts[2], "c1"] = 105
    data.loc[dts[2], "c2"] = 95

    s.setup(data)
    s.update(dts[2])
    s.temp["stat"] = data.calc_total_return()

    assert algo(s)
    selected = s.temp["selected"]
    assert len(selected) == 1
    assert "c1" in selected

    algo = algos.SelectN(n=1, sort_descending=False)
    assert algo(s)
    selected = s.temp["selected"]
    assert len(selected) == 1
    assert "c2" in selected

    # return 2 we have if all_or_none false
    algo = algos.SelectN(n=3, sort_descending=False)
    assert algo(s)
    selected = s.temp["selected"]
    assert len(selected) == 2
    assert "c1" in selected
    assert "c2" in selected

    # return 0 we have if all_or_none true
    algo = algos.SelectN(n=3, sort_descending=False, all_or_none=True)
    assert algo(s)
    selected = s.temp["selected"]
    assert len(selected) == 0


@pytest.mark.parametrize(("descending", "ticker", "value"), [(True, 110.0, 3600.0), (False, 90.0, 1500.0)])
def test_select_n_ranks_float_labels_by_position(descending, ticker, value):
    dates = pd.date_range("2024-01-02", periods=2)
    prices = pd.DataFrame({90.0: [100.0, 50.0], 100.0: 100.0, 110.0: [100.0, 120.0]}, index=dates)
    scores = pd.DataFrame([[1, 2, 3]], index=dates[:1], columns=prices.columns)
    stack = [algos.SetStat(scores), algos.SelectN(1, sort_descending=descending), algos.WeighEqually(), algos.Rebalance()]
    backtest = bt.Backtest(bt.Strategy("s", stack), prices, initial_capital=3000.0)
    backtest.run()

    assert backtest.strategy.value == value
    assert backtest.strategy.positions.loc[dates[0]].to_dict() == {ticker: 30.0}


def test_select_n_sorts_without_inplace():
    # pandas 3.1 deprecates sort_values(inplace=True), and pandas 4 removes the keyword
    algo = algos.SelectN(n=1, sort_descending=True)

    s = bt.Strategy("s")

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100.0)
    data.loc[dts[2], "c1"] = 105
    data.loc[dts[2], "c2"] = 95

    s.setup(data)
    s.update(dts[2])
    s.temp["stat"] = data.calc_total_return()

    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        assert algo(s)
    assert s.temp["selected"] == ["c1"]


@pytest.mark.parametrize("n", [2.0, np.float64(2)])
def test_select_n_accepts_whole_number_float(n):
    algo = algos.SelectN(n=n, sort_descending=True)

    s = bt.Strategy("s")

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2", "c3"], data=100.0)
    data.loc[dts[2], "c1"] = 105
    data.loc[dts[2], "c2"] = 95
    data.loc[dts[2], "c3"] = 110

    s.setup(data)
    s.update(dts[2])
    s.temp["stat"] = data.calc_total_return()

    assert algo(s)
    assert s.temp["selected"] == ["c3", "c1"]


def test_select_n_perc():
    algo = algos.SelectN(n=0.5, sort_descending=True)

    s = bt.Strategy("s")

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100.0)
    data.loc[dts[2], "c1"] = 105
    data.loc[dts[2], "c2"] = 95

    s.setup(data)
    s.update(dts[2])
    s.temp["stat"] = data.calc_total_return()

    assert algo(s)
    selected = s.temp["selected"]
    assert len(selected) == 1
    assert "c1" in selected


@pytest.mark.parametrize("sort_descending", [True, False])
@pytest.mark.parametrize(
    "n, count, expected",
    [
        # These products are whole numbers, but come out just below them in floating point.
        (0.7, 90, 63),
        (0.29, 100, 29),
        (0.57, 200, 114),
        (0.58, 50, 29),
        (np.float32(0.29), 100, 29),
        # Everything else is still rounded down.
        (np.float16(0.5), 2051, 1025),  # Half an odd count must round down.
        (np.array(0.5, dtype=np.float16), 2051, 1025),
        (np.array(0.29, dtype=np.float32), 100, 29),
        (0.5, 3, 1),
        (0.7, 91, 63),
        (0.999, 100, 99),
        (0.999999999999, 100, 99),
        (0.1, 9, 0),
        (1 / 3, 3, 1),
    ],
)
def test_select_n_perc_keeps_whole_counts(n, count, expected, sort_descending):
    names = [f"c{i}" for i in range(count)]
    s = bt.Strategy("s")
    s.temp["stat"] = pd.Series(np.arange(count, dtype=float), index=names)

    assert algos.SelectN(n=n, sort_descending=sort_descending)(s)

    ranked = names[::-1] if sort_descending else names
    assert s.temp["selected"] == ranked[:expected]


@pytest.mark.parametrize("descending", [True, False])
def test_select_n_preserves_fractional_count_after_filtering(descending):
    dates = pd.date_range("2026-01-05", periods=3)
    names = [f"s{i:03d}" for i in range(103)]
    columns = names + ["excluded"]
    prices = pd.DataFrame(100.0, index=dates, columns=columns)
    scores = pd.DataFrame([range(len(columns))] * len(dates), index=dates, columns=columns)
    # The stored fraction is 0.330078125. Its product with 103 is
    # 33.998046875, so the 34th-ranked name must miss the allocation.
    ranked = names[::-1] if descending else names
    prices.loc[dates[1]:, ranked[33]] = 50.0
    strategy = bt.Strategy(
        "s",
        [
            algos.RunOnce(),
            algos.SelectThese(names),
            algos.SetStat(scores),
            algos.SelectN(np.float16(0.33), sort_descending=descending, filter_selected=True),
            algos.WeighEqually(),
            algos.Rebalance(),
        ],
    )
    test = bt.Backtest(strategy, prices, initial_capital=112200, progress_bar=False)
    test.run()
    positions = test.strategy.positions.reindex(columns=columns, fill_value=0.0).loc[dates[0]]
    assert set(positions[positions != 0].index) == set(ranked[:33])
    assert (positions.loc[ranked[:33]] == 34).all()
    assert test.strategy.value == 112200


def test_select_momentum():
    algo = algos.SelectMomentum(n=1, lookback=pd.DateOffset(days=3))

    s = bt.Strategy("s")

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100.0)
    data.loc[dts[2], "c1"] = 105
    data.loc[dts[2], "c2"] = 95

    s.setup(data)
    s.update(dts[2])
    s.temp["selected"] = ["c1", "c2"]

    assert algo(s)
    actual = s.temp["selected"]
    assert len(actual) == 1
    assert "c1" in actual


def test_select_momentum_multiple_lookbacks():
    dts = pd.date_range("2010-01-01", periods=5)
    data = pd.DataFrame(
        {
            "c1": [100.0, 100.0, 100.0, 100.0, 130.0],
            "c2": [50.0, 100.0, 100.0, 100.0, 110.0],
        },
        index=dts,
    )
    strategy = bt.Strategy("s")
    strategy.setup(data)
    strategy.update(dts[-1])
    strategy.temp["selected"] = ["c1", "c2"]
    lookbacks = [pd.DateOffset(days=1), pd.DateOffset(days=4)]

    assert algos.SelectMomentum(n=1, lookback=lookbacks)(strategy)
    assert strategy.temp["selected"] == ["c2"]

    strategy.temp["selected"] = ["c1", "c2"]
    assert algos.SelectMomentum(n=1, lookback=lookbacks, weights=[10, 1])(strategy)
    assert strategy.temp["selected"] == ["c1"]

    strategy.temp["selected"] = ["c1", "c2"]
    lookbacks = np.array([pd.DateOffset(days=4)])
    assert algos.SelectMomentum(n=1, lookback=lookbacks)(strategy)
    assert strategy.temp["selected"] == ["c2"]

    with pytest.raises(ValueError, match="weights require multiple"):
        algos.SelectMomentum(n=1, weights=[1])


def test_limit_weights():

    s = bt.Strategy("s")
    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100.0)

    s.setup(data)
    s.temp["weights"] = {"c1": 0.6, "c2": 0.2, "c3": 0.2}

    algo = algos.LimitWeights(0.5)
    assert algo(s)
    w = s.temp["weights"]
    assert w["c1"] == pytest.approx(0.5)
    assert w["c2"] == pytest.approx(0.25)
    assert w["c3"] == pytest.approx(0.25)

    algo = algos.LimitWeights(0.3)
    assert algo(s)
    w = s.temp["weights"]
    assert w == {}

    s.temp["weights"] = {"c1": 0.4, "c2": 0.3, "c3": 0.3}
    algo = algos.LimitWeights(0.5)
    assert algo(s)
    w = s.temp["weights"]
    assert w["c1"] == pytest.approx(0.4)
    assert w["c2"] == pytest.approx(0.3)
    assert w["c3"] == pytest.approx(0.3)


@pytest.mark.parametrize("named", [False, True])
def test_limit_deltas_by_date_preserves_halted_position(named):
    dates = pd.date_range("2025-01-06", periods=4)
    prices = pd.DataFrame({"A": [10, 12, 12, 12], "B": [10, 10, 10, 10]}, index=dates)
    weights = pd.DataFrame({"A": [0.5, 0, 0, 0], "B": [0, 0.25, 0.5, 0.5]}, index=dates)
    # No limits row on the third date: leave both positions alone.
    limits = pd.DataFrame({"A": [np.inf, 0, np.inf]}, index=dates[[0, 1, 3]])
    strategy = bt.Strategy("dated limits", [
        algos.WeighTarget(weights),
        algos.LimitDeltas("limits" if named else limits),
        algos.Rebalance(),
    ])
    test = bt.Backtest(strategy, prices, initial_capital=1000, integer_positions=False, additional_data={"limits": limits})
    test.run()
    positions = test.strategy.positions.loc[dates]
    np.testing.assert_array_equal(positions["A"], [50, 50, 50, 0])
    np.testing.assert_allclose(positions["B"], [0, 27.5, 27.5, 55])


@pytest.mark.parametrize("initial, target", [(0.5, 0.0), (-0.5, np.nan), (0.5, 0.5)])
def test_limit_deltas_zero_weight_holding(initial, target):
    dates = pd.date_range("2024-01-01", periods=3)
    prices = pd.DataFrame({"A": [100.0, 0.0, 125.0]}, index=dates)
    weights = pd.DataFrame({"A": [initial, target, 0.0]}, index=dates)
    limits = pd.DataFrame({"A": [1.0, 0.0, 1.0]}, index=dates)
    strategy = bt.Strategy("s", [algos.WeighTarget(weights), algos.LimitDeltas("limits"), algos.Rebalance()])
    test = bt.Backtest(strategy, prices, initial_capital=1000, additional_data={"limits": limits})
    test.run()

    # The position is worth zero on the second bar, but it can only close on the third.
    shares = initial * 10
    assert test.positions.loc[dates, "A"].tolist() == [shares, shares, 0.0]
    assert test.strategy.value == 1000 + 25 * shares


@pytest.mark.parametrize("limit, cash, expected", [(0.0, 1.0, 0), (0.1, 0.0, 0), (0.0, 0.3, 5)])
def test_limit_deltas_zero_weight_cash_and_positive_limits(limit, cash, expected):
    dates = pd.date_range("2024-01-01", periods=2)
    strategy = bt.Strategy("s")
    strategy.setup(pd.DataFrame({"A": [100.0, 0.0]}, index=dates))
    strategy.adjust(1000)
    strategy.update(dates[0])
    strategy.transact(5, "A")
    strategy.update(dates[1])
    strategy.temp = {"cash": cash, "weights": {"A": 0.0}}

    assert algos.LimitDeltas(limit)(strategy)
    assert algos.Rebalance()(strategy)
    assert strategy["A"].position == expected


def test_limit_deltas_zero_weight_hedge():
    date = pd.Timestamp("2024-01-01")
    strategy = bt.FixedIncomeStrategy("s", children=[bt.HedgeSecurity("hedge")])
    strategy.setup(pd.DataFrame({"hedge": [100.0]}, index=[date]))
    strategy.update(date)
    strategy["hedge"].transact(-2)
    strategy.update(date)
    strategy.temp = {"cash": 1.0, "weights": {"hedge": 0.0}}

    # Fixed income ignores the cash reserve. The hedge has zero notional at any price.
    assert algos.LimitDeltas({"hedge": 0.0})(strategy)
    assert algos.Rebalance()(strategy)
    assert strategy["hedge"].position == -2


@pytest.mark.parametrize("cash_before, cash_at_rebalance, expected", [(0.0, 1.0, 0), (1.0, 0.0, 5)])
def test_limit_deltas_zero_weight_uses_cash_at_rebalance(cash_before, cash_at_rebalance, expected):
    dates = pd.date_range("2024-01-01", periods=2)
    strategy = bt.Strategy("s")
    strategy.setup(pd.DataFrame({"A": [100.0, 0.0]}, index=dates))
    strategy.adjust(1000)
    strategy.update(dates[0])
    strategy.transact(5, "A")
    strategy.update(dates[1])
    strategy.temp = {"cash": cash_before, "weights": {"A": 0.0}}

    assert algos.LimitDeltas(0.0)(strategy)
    strategy.temp["cash"] = cash_at_rebalance
    assert algos.Rebalance()(strategy)
    assert strategy["A"].position == expected


@pytest.mark.parametrize(
    "route, dtype, initial, limit, expected",
    [
        ("specified", np.float16, 5001, 0.0, 5001),
        ("specified", np.float16, 5051, 0.005, 5001),
        ("table", np.float16, 5001, 0.0, 5001),
        ("named", np.float32, 5401, 0.0, 5401),
        ("table", "Float32", 5401, 0.0, 5401),
    ],
)
def test_limit_deltas_preserves_narrow_target_caps(route, dtype, initial, limit, expected):
    dates = pd.date_range("2026-01-05", periods=3)
    prices = pd.DataFrame({"A": [1.0, 1.0, 2.0]}, index=dates)
    weights = pd.DataFrame({"A": [0.5]}, index=dates[1:2], dtype=dtype)
    original = weights.copy()
    if route == "specified":
        target = algos.WeighSpecified(A=dtype(0.5))
    else:
        target = algos.WeighTarget("weights" if route == "named" else weights)

    def open_position(strategy):
        if strategy.now == dates[0]:
            strategy.transact(initial, "A")
        return strategy.now == dates[1]

    # The 10,000 portfolio can sell at most 50 units under the positive cap.
    # A zero cap must retain the original holding even when 0.5 is nearby.
    strategy = bt.Strategy("s", [open_position, target, algos.LimitDeltas(limit), algos.Rebalance()])
    test = bt.Backtest(
        strategy, prices, initial_capital=10000, integer_positions=limit == 0,
        additional_data={"weights": weights} if route == "named" else None, progress_bar=False,
    )
    test.run()
    assert test.strategy["A"].positions.loc[dates[1]] == pytest.approx(expected, abs=1e-10, rel=0)
    assert test.strategy.capital == pytest.approx(10000 - expected, abs=1e-10, rel=0)
    assert test.strategy.value == pytest.approx(10000 + expected, abs=1e-10, rel=0)
    pd.testing.assert_frame_equal(weights, original)


@pytest.mark.parametrize(
    "capital, shares, cash, target",
    [
        (100000, 25000, np.float16(0.5), np.float32(0.5001)),
        (10000, 2501, np.float16(0.5), np.float16(0.5)),
        (2**27, 2**25 + 1, np.float32(0.5), np.float32(0.5)),
        (8192, 2867, np.float16(0.3), np.float32(0.51)),
        (8192, 2867, np.float16(0.3), np.float16(0.5)),
    ],
)
def test_limit_deltas_preserves_holdings_with_narrow_cash(capital, shares, cash, target):
    dates = pd.date_range("2026-01-05", periods=3)
    prices = pd.DataFrame({"A": [1.0, 1.0, 2.0]}, index=dates)

    def reserve_cash(strategy):
        if strategy.now == dates[0]:
            strategy.transact(shares, "A")
        if strategy.now == dates[1]:
            strategy.temp["cash"] = cash
            return True
        return False

    # The mixed widths can hide a five-share purchase. With 8192 capital,
    # the stored 0.3 leaves 5734 to invest. Both a clipped target and an
    # already matched half weight must keep 2867 shares through Rebalance.
    strategy = bt.Strategy("s", [reserve_cash, algos.WeighSpecified(A=target), algos.LimitDeltas(0.0), algos.Rebalance()])
    test = bt.Backtest(strategy, prices, initial_capital=capital, progress_bar=False)
    test.run()
    assert test.strategy["A"].positions.loc[dates[1]] == shares
    assert test.strategy.capital == capital - shares
    assert test.strategy.value == capital + shares


def test_limit_deltas_keeps_unconstrained_narrow_targets():
    # A is exactly at its limit and B is unrestricted. Neither needs a write.
    strategy = bt.Strategy("s")
    weights = pd.Series({"A": 0.25, "B": 0.5}, dtype=np.float32)
    strategy.temp["weights"] = weights
    limits = pd.Series({"A": 0.25, "B": pd.NA}, dtype="Float64")
    assert algos.LimitDeltas(limits)(strategy)
    assert strategy.temp["weights"] is weights
    pd.testing.assert_series_equal(weights, pd.Series({"A": 0.25, "B": 0.5}, dtype=np.float32))


@pytest.mark.parametrize(
    ("price_tz", "limit_tz"),
    [(None, None), ("America/New_York", None), ("America/New_York", "America/New_York")],
    ids=["naive", "naive-limits", "aware-limits"],
)
def test_limit_deltas_reads_naive_dates_in_backtest_timezone(price_tz, limit_tz):
    dates = pd.date_range("2024-06-03", periods=3)
    data = pd.DataFrame(100.0, index=dates.tz_localize(price_tz), columns=["c1"])
    limits = pd.DataFrame({"c1": [0.1]}, index=dates[1:2].tz_localize(limit_tz))
    s = bt.Strategy("s", children=["c1"])
    s.setup(data, limits=limits)
    s.update(data.index[1])
    s.temp["weights"] = {"c1": 1.0}

    assert algos.LimitDeltas("limits")(s)
    assert s.temp["weights"]["c1"] == pytest.approx(0.1)


@pytest.mark.parametrize("route", ["scalar", "dict", "series", "table", "named"])
def test_limit_deltas_rejects_negative_limit_before_rebalancing(route):
    dates = pd.date_range("2025-01-01", periods=3)
    prices = pd.DataFrame({"A": [10.0, 10.0, 12.0]}, index=dates)
    limits = pd.DataFrame({"A": [-0.1]}, index=dates[:1])
    limit = {"scalar": -0.1, "dict": {"A": -0.1}, "series": limits.iloc[0], "table": limits, "named": "limits"}[route]
    # A negative cap previously turned a 50% long target into a 10% short.
    with pytest.raises(ValueError, match="limit"):
        strategy = bt.Strategy("s", [algos.RunOnce(), algos.WeighSpecified(A=0.5), algos.LimitDeltas(limit), algos.Rebalance()])
        bt.Backtest(strategy, prices, initial_capital=1000, additional_data={"limits": limits}).run()


@pytest.mark.parametrize("invalid", ["A", "B"])
def test_limit_deltas_invalid_limit_leaves_weights_unchanged(invalid):
    strategy = bt.Strategy("s")
    weights = {"A": 0.5, "B": 0.5}
    strategy.temp["weights"] = weights
    limits = {"A": 0.1, "B": 0.1}
    limits[invalid] = -0.1
    with pytest.raises(ValueError, match="limit"):
        algos.LimitDeltas(limits)(strategy)
    assert weights == {"A": 0.5, "B": 0.5}


def test_limit_deltas_only_checks_applicable_limits():
    dates = pd.date_range("2025-01-01", periods=2)
    limits = pd.DataFrame({"A": [0.1, -0.2], "B": [-0.1, 0.2]}, index=dates)
    strategy = bt.Strategy("s")
    strategy.setup(pd.DataFrame({"A": 10.0}, index=dates))
    strategy.update(dates[0])
    strategy.temp["weights"] = {"A": -0.5}
    assert algos.LimitDeltas(limits)(strategy)
    assert strategy.temp["weights"]["A"] == pytest.approx(-0.1)


def test_limit_deltas_series_limit():
    s = bt.Strategy("s")
    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100.0)

    s.setup(data)
    s.temp["weights"] = {"c1": 0.5, "c2": -0.5}

    algo = algos.LimitDeltas(pd.Series({"c1": 0.1}))
    assert algo(s)
    w = s.temp["weights"]
    assert w["c1"] == pytest.approx(0.1)
    assert w["c2"] == pytest.approx(-0.5)


@pytest.mark.parametrize("route", ["table", "named", "series"])
def test_limit_deltas_treats_nullable_missing_limit_as_unbounded(route):
    dates = pd.date_range("2026-01-01", periods=3)
    prices = pd.DataFrame({"A": [100.0, 100.0, 110.0], "B": 100.0, "C": 100.0}, index=dates)
    weights = pd.DataFrame({"A": 0.5, "B": 0.3, "C": 0.2}, index=dates[1:2])
    limits = pd.DataFrame({"A": pd.NA, "B": 0.2, "C": 0.0}, index=dates[1:2], dtype="Float64")
    limit = {"table": limits, "named": "limits", "series": limits.iloc[0]}[route]
    strategy = bt.Strategy("nullable limits", [algos.WeighTarget(weights), algos.LimitDeltas(limit), algos.Rebalance()])
    test = bt.Backtest(strategy, prices, initial_capital=1000, integer_positions=False, additional_data={"limits": limits})
    test.run()

    positions = test.strategy.positions.reindex(columns=prices.columns, fill_value=0.0)
    # Unbounded A gets $500, capped B gets $200, and zero keeps C flat.
    np.testing.assert_allclose(positions.loc[dates[1]], [5.0, 2.0, 0.0])
    assert test.strategy.cash.loc[dates[1]] == pytest.approx(300.0)
    assert test.strategy.values.loc[dates[-1]] == pytest.approx(1050.0)


def test_limit_deltas():
    s = bt.Strategy("s")
    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100.0)

    s.setup(data)
    s.temp["weights"] = {"c1": 1}

    algo = algos.LimitDeltas(0.1)
    assert algo(s)
    w = s.temp["weights"]
    assert w["c1"] == pytest.approx(0.1)

    s.temp["weights"] = {"c1": 0.05}
    algo = algos.LimitDeltas(0.1)
    assert algo(s)
    w = s.temp["weights"]
    assert w["c1"] == pytest.approx(0.05)

    s.temp["weights"] = {"c1": 0.5, "c2": 0.5}
    algo = algos.LimitDeltas(0.1)
    assert algo(s)
    w = s.temp["weights"]
    assert len(w) == 2
    assert w["c1"] == pytest.approx(0.1)
    assert w["c2"] == pytest.approx(0.1)

    s.temp["weights"] = {"c1": 0.5, "c2": -0.5}
    algo = algos.LimitDeltas(0.1)
    assert algo(s)
    w = s.temp["weights"]
    assert len(w) == 2
    assert w["c1"] == pytest.approx(0.1)
    assert w["c2"] == pytest.approx(-0.1)

    s.temp["weights"] = {"c1": 0.5, "c2": -0.5}
    algo = algos.LimitDeltas({"c1": 0.1})
    assert algo(s)
    w = s.temp["weights"]
    assert len(w) == 2
    assert w["c1"] == pytest.approx(0.1)
    assert w["c2"] == pytest.approx(-0.5)

    s.temp["weights"] = {"c1": 0.5, "c2": -0.5}
    algo = algos.LimitDeltas({"c1": 0.1, "c2": 0.3})
    assert algo(s)
    w = s.temp["weights"]
    assert len(w) == 2
    assert w["c1"] == pytest.approx(0.1)
    assert w["c2"] == pytest.approx(-0.3)

    # set exisitng weight
    s.children["c1"] = bt.core.SecurityBase("c1")
    s.children["c1"]._weight = 0.3
    s.children["c2"] = bt.core.SecurityBase("c2")
    s.children["c2"]._weight = -0.7

    s.temp["weights"] = {"c1": 0.5, "c2": -0.5}
    algo = algos.LimitDeltas(0.1)
    assert algo(s)
    w = s.temp["weights"]
    assert len(w) == 2
    assert w["c1"] == pytest.approx(0.4)
    assert w["c2"] == pytest.approx(-0.6)


@pytest.mark.parametrize("limit", [0.1, {"a": 0.1}, 0.0, {"a": 0.0}])
def test_limit_deltas_preserves_matched_cash_target(limit):
    dates = pd.date_range("2024-01-01", periods=3)
    data = pd.DataFrame({"a": [100.0] * 3}, index=dates)
    strategy = bt.Strategy("s")
    strategy.use_integer_positions(False)
    strategy.setup(data)
    strategy.adjust(1000.0)
    strategy.update(dates[0])
    strategy.temp["cash"] = 0.5
    strategy.temp["weights"] = {"a": 1.0}
    assert algos.Rebalance()(strategy)

    for date in dates[1:]:
        strategy.update(date)
        strategy.temp["cash"] = 0.5
        strategy.temp["weights"] = {"a": 1.0}
        assert algos.LimitDeltas(limit)(strategy)
        assert algos.Rebalance()(strategy)
        assert strategy["a"].position == pytest.approx(5.0)
        assert strategy.capital == pytest.approx(500.0)
        assert strategy.value == pytest.approx(1000.0)


@pytest.mark.parametrize("direction", [1, -1])
def test_limit_deltas_zero_limit_keeps_whole_shares_with_cash(direction):
    # Dividing a weight by the invested fraction and multiplying it back can miss the
    # original by one unit in the last place, on either side.
    dates = pd.date_range("2024-01-01", periods=60)
    rng = np.random.default_rng(0)
    data = pd.DataFrame(100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, (60, 3)), axis=0)), index=dates, columns=["a", "b", "c"])

    class Targets(bt.Algo):
        def __call__(self, target):
            target.temp["cash"] = 0.3
            target.temp["weights"] = {"a": 0.5 * direction, "b": 0.3 * direction, "c": 0.2 * direction}
            return target.now == dates[0] or algos.LimitDeltas(0.0)(target)

    test = bt.Backtest(bt.Strategy("s", [Targets(), algos.Rebalance()]), data, commissions=lambda q, p: 1.0)
    test.run()

    positions = test.strategy.positions.loc[dates]
    assert (positions.iloc[0] != 0).all()
    assert (positions == positions.iloc[0]).all(axis=None)
    # Holding still costs nothing either.
    assert test.strategy.fees.loc[dates[1] :].sum() == 0.0


@pytest.mark.parametrize("limit, constrained", [(0.1, True), ({"a": 0.1}, True), ({"b": 0.1}, False)])
@pytest.mark.parametrize(
    "cash, initial_weight, weights, expected",
    [
        pytest.param(None, 0.5, {"a": 1.0}, {"a": 0.6}, id="absent-cash"),
        pytest.param(0.0, 0.5, {"a": 1.0}, {"a": 0.6}, id="zero-cash"),
        pytest.param(0.5, 0.2, {"a": 1.0}, {"a": 0.5}, id="increase"),
        pytest.param(0.5, 0.5, {"a": 0.4}, {"a": 0.9}, id="decrease"),
        pytest.param(0.5, 0.0, {"a": 1.0}, {"a": 0.1}, id="new-holding"),
        pytest.param(0.5, 0.5, {"a": 0.0}, {"a": 0.9}, id="zero-target"),
        pytest.param(0.5, 0.5, {}, {"a": 0.9}, id="omitted-holding"),
        pytest.param(0.5, 0.025, {}, {}, id="omitted-within-limit"),
        pytest.param(1.0, 0.5, {"a": 1.0}, {"a": 0.6}, id="full-cash"),
        pytest.param(0.5, -0.2, {"a": -1.0}, {"a": -0.5}, id="short-holding"),
        pytest.param(0.25, 0.3, {"a": 0.7}, {"a": 0.5}, id="quarter-cash"),
    ],
)
def test_limit_deltas_cash_reserve(limit, constrained, cash, initial_weight, weights, expected):
    dates = pd.date_range("2024-01-01", periods=2)
    data = pd.DataFrame({"a": [100.0, 100.0]}, index=dates)
    strategy = bt.Strategy("s")
    strategy.use_integer_positions(False)
    strategy.setup(data)
    strategy.adjust(1000.0)
    strategy.update(dates[0])
    if initial_weight:
        strategy.temp["weights"] = {"a": initial_weight}
        assert algos.Rebalance()(strategy)
        assert strategy["a"].weight == pytest.approx(initial_weight)

    strategy.update(dates[1])
    if cash is not None:
        strategy.temp["cash"] = cash
    strategy.temp["weights"] = weights.copy()
    assert algos.LimitDeltas(limit)(strategy)
    expected_weights = expected if constrained else weights
    assert strategy.temp["weights"] == pytest.approx(expected_weights)
    assert algos.Rebalance()(strategy)
    scale = 1.0 if cash is None else 1.0 - cash
    expected_position = expected_weights.get("a", 0.0) * scale * 1000.0 / 100.0
    assert strategy["a"].position == pytest.approx(expected_position)
    assert strategy.capital == pytest.approx(1000.0 - expected_position * 100.0)
    assert strategy.value == pytest.approx(1000.0)


@pytest.mark.parametrize("limit", [0.1, {"a": 0.1}])
@pytest.mark.parametrize("cash", [None, 0.5, 1.0])
def test_limit_deltas_fixed_income_ignores_cash(limit, cash):
    dates = pd.date_range("2024-01-01", periods=2)
    data = pd.DataFrame({"a": [1.0, 1.0], "b": [1.0, 1.0]}, index=dates)
    strategy = bt.FixedIncomeStrategy("s", children=[bt.FixedIncomeSecurity("a"), bt.FixedIncomeSecurity("b")])
    strategy.use_integer_positions(False)
    strategy.setup(data)
    strategy.adjust(1000.0)
    strategy.update(dates[0])
    strategy.temp["notional_value"] = 1000.0
    strategy.temp["weights"] = {"a": 0.3, "b": 0.7}
    assert algos.Rebalance()(strategy)
    assert strategy["a"].weight == pytest.approx(0.3)

    strategy.update(dates[1])
    if cash is not None:
        strategy.temp["cash"] = cash
    strategy.temp["weights"] = {"a": 0.5, "b": 0.7}
    assert algos.LimitDeltas(limit)(strategy)
    assert strategy.temp["weights"] == pytest.approx({"a": 0.4, "b": 0.7})
    assert algos.Rebalance()(strategy)
    assert strategy["a"].position == pytest.approx(400.0)
    assert strategy["b"].position == pytest.approx(700.0)


@pytest.mark.parametrize("limit", [0.1, {"a": 0.1, "b": 0.1}])
@pytest.mark.parametrize("security_type", [bt.FixedIncomeSecurity, bt.Security])
@pytest.mark.parametrize(("initial_notional", "base", "expected"), [(50.0, 200.0, 70.0), (50.0, 50.0, 45.0), (-50.0, 200.0, -70.0)])
def test_limit_deltas_fixed_income_explicit_notional(limit, security_type, initial_notional, base, expected):
    dates = pd.date_range("2024-01-01", periods=2)
    strategy = bt.FixedIncomeStrategy("s", children=[security_type("a", multiplier=5), security_type("b", multiplier=5)])
    strategy.use_integer_positions(False)
    strategy.setup(pd.DataFrame(2.0, index=dates, columns=["a", "b"]))
    strategy.adjust(20000.0)
    strategy.update(dates[0])
    # FI notionals count units; ordinary security notionals include price and multiplier.
    notional_per_unit = 1.0 if security_type is bt.FixedIncomeSecurity else 10.0
    strategy["a"].transact(initial_notional / notional_per_unit)
    strategy["b"].transact(initial_notional / notional_per_unit)
    strategy.update(dates[0])

    # The holdings are at their target mix, but not at the requested notional.
    strategy.update(dates[1])
    weight = 0.5 if initial_notional > 0 else -0.5
    strategy.temp["notional_value"] = base
    strategy.temp["weights"] = {"a": weight, "b": weight}
    assert algos.LimitDeltas(limit)(strategy)
    assert algos.Rebalance()(strategy)
    assert strategy["a"].position == pytest.approx(expected / notional_per_unit)
    assert strategy["b"].position == pytest.approx(expected / notional_per_unit)


def test_limit_deltas_fixed_income_explicit_notional_backtest():
    dates = pd.date_range("2024-01-01", periods=4)
    strategy = bt.FixedIncomeStrategy(
        "s",
        [algos.SetNotional("notionals"), algos.WeighSpecified(a=0.5, b=0.5), algos.LimitDeltas(0.1), algos.Rebalance()],
        children=[bt.FixedIncomeSecurity("a"), bt.FixedIncomeSecurity("b")],
    )
    prices = pd.DataFrame(100.0, index=dates, columns=["a", "b"])
    notionals = pd.Series(100.0, index=dates)
    backtest = bt.Backtest(strategy, prices, additional_data={"notionals": notionals}, integer_positions=False, progress_bar=False)
    backtest.run()

    # Each day moves both weights of the requested base by at most the limit.
    expected = pd.DataFrame({"a": [10.0, 20.0, 30.0, 40.0], "b": [10.0, 20.0, 30.0, 40.0]}, index=dates)
    pd.testing.assert_frame_equal(backtest.strategy.positions.loc[dates], expected, check_freq=False, check_names=False)


@pytest.mark.parametrize("weight", [np.float32(2.0), np.float32(0.5001)])
def test_rebalance_preserves_narrow_explicit_notional(weight):
    date = pd.Timestamp("2024-01-01")
    notionals = pd.Series([40000.0], index=[date], dtype=np.float16)
    strategy = bt.FixedIncomeStrategy("s", children=[bt.FixedIncomeSecurity("a")])
    strategy.use_integer_positions(False)
    strategy.setup(pd.DataFrame({"a": [1.0]}, index=[date]), notionals=notionals)
    strategy.adjust(100000.0)
    strategy.update(date)
    assert algos.SetNotional("notionals")(strategy)
    base = strategy.temp["notional_value"]
    strategy.temp["weights"] = {"a": weight}

    # Multiplying in float16 overflows for 2.0 and loses four units for 0.5001.
    expected = 40000.0 * float(weight)
    with np.errstate(over="raise"):
        assert algos.Rebalance()(strategy)
    assert strategy["a"].position == expected
    assert strategy.capital == 100000.0 - expected
    assert strategy.temp["notional_value"] is base


@pytest.mark.parametrize(("limit", "expected"), [(None, (10000, 10000)), (0.1, (6002, 9001))])
def test_rebalance_preserves_fixed_income_notional_after_split(limit, expected):
    dates = pd.date_range("2024-01-01", periods=2)
    prices = pd.DataFrame({"a": [2.0, 1.0], "b": [1.0, 1.0]}, index=dates)
    splits = pd.DataFrame({"a": [2.0]}, index=dates[1:], dtype=np.float16)
    strategy = bt.FixedIncomeStrategy("s", children=[bt.FixedIncomeSecurity("a"), bt.FixedIncomeSecurity("b")])
    strategy.use_integer_positions(False)
    strategy.setup(prices)
    strategy.adjust(100000.0)
    strategy.update(dates[0])
    strategy.transact(1001, "a")
    strategy.transact(5001, "b")
    strategy.update(dates[1])
    assert algos.CorporateActions(pd.DataFrame(), splits)(strategy)

    # The split gives 2002 units exactly, but float16 rounds the gross 7003 to 7000.
    # Each quarter of 40000 targets 10000 units. A 10% cap allows only 4000 more.
    strategy.temp["notional_value"] = 40000.0
    strategy.temp["weights"] = {"a": np.float32(0.25), "b": np.float32(0.25)}
    if limit is not None:
        assert algos.LimitDeltas(limit)(strategy)
    assert algos.Rebalance()(strategy)
    assert (strategy["a"].position, strategy["b"].position) == pytest.approx(expected, rel=0, abs=1e-8)
    assert strategy.capital == pytest.approx(100000.0 - sum(expected), rel=0, abs=1e-8)


def _run_limit_volume(targets, volume, limit=0.1, cash=None, algo=None, children=None, additional_data=None, **kwargs):
    targets = pd.DataFrame(targets)
    dates = targets.index = pd.date_range("2024-01-01", periods=len(targets))
    data = pd.DataFrame(100.0, index=dates, columns=targets.columns)
    if isinstance(volume, dict):
        volume = pd.DataFrame(volume, index=dates)

    def reserve(target):
        if cash is not None:
            target.temp["cash"] = cash
        return True

    stack = [algos.WeighTarget(targets), reserve, algo or algos.LimitVolume(volume, limit), algos.Rebalance()]
    kwargs.setdefault("commissions", lambda q, p: 0.0)
    test = bt.Backtest(bt.Strategy("s", stack, children), data, initial_capital=100_000.0, additional_data=additional_data, **kwargs)
    test.run()
    return test.strategy.positions.reindex(columns=targets.columns, fill_value=0.0).loc[dates]


@pytest.mark.parametrize("integer_positions", [True, False])
@pytest.mark.parametrize("direction", [1.0, -1.0])
def test_limit_volume_fills_over_several_dates(integer_positions, direction):
    # A full position is 1000 shares. Each date trades 10% of its volume until it is
    # reached, and closing it is limited in the same way.
    targets = {"a": [direction] * 4 + [0.0] * 3}
    volume = {"a": [2000.0, 1000.0, 2000.0, 9000.0, 4000.0, 0.0, 9000.0]}

    positions = _run_limit_volume(targets, volume, integer_positions=integer_positions)

    np.testing.assert_allclose(positions["a"], direction * np.array([200.0, 300.0, 500.0, 1000.0, 600.0, 600.0, 0.0]))


@pytest.mark.parametrize("commission", [lambda q, p: 50.0, lambda q, p: 0.01 * abs(q) * p])
@pytest.mark.parametrize("direction", [1.0, -1.0])
def test_limit_volume_counts_units_without_costs(commission, direction):
    # A sale normally sells more to cover its commission; the limit still holds.
    targets = {"a": [direction * 0.9] * 2 + [direction * 0.1] * 2}

    positions = _run_limit_volume(targets, {"a": [3000.0] * 4}, commissions=commission)

    np.testing.assert_allclose(positions["a"], direction * np.array([300.0, 600.0, 300.0, 100.0]), atol=10.0)
    assert positions["a"].iloc[:3].abs().tolist() == [300.0, 600.0, 300.0]


def test_limit_volume_ignores_a_sale_that_costs_more_than_it_raises():
    targets = {"a": [0.5, 0.1]}

    # Selling 1 share raises 100 and costs 150.
    positions = _run_limit_volume(targets, {"a": [10_000.0, 10.0]}, commissions=lambda q, p: 150.0)

    assert positions["a"].iloc[0] > 0
    assert positions["a"].iloc[1] == positions["a"].iloc[0]


def test_limit_volume_limits_each_security():
    # "a" is limited, "b" has no volume, "c" is within its limit and "d" has no column.
    targets = {"a": [0.25], "b": [0.25], "c": [0.25], "d": [0.25]}

    positions = _run_limit_volume(targets, {"a": [1000.0], "b": [np.nan], "c": [1e6]})

    assert positions.iloc[0].tolist() == [100.0, 0.0, 250.0, 250.0]


def test_limit_volume_limits_closing_a_position_without_a_target():
    targets = {"a": [1.0, np.nan], "b": [np.nan, 0.5]}

    positions = _run_limit_volume(targets, {"a": [1e6, 1000.0], "b": [1e6, 1e6]})

    assert positions["a"].tolist() == [1000.0, 900.0]
    assert positions["b"].tolist() == [0.0, 500.0]


@pytest.mark.parametrize("cash", [0.3, 1.0 / 3.0])
def test_limit_volume_with_a_cash_reserve(cash):
    targets = {"a": [1.0] * 5}

    positions = _run_limit_volume(targets, {"a": [3000.0, 0.0, 3000.0, 0.0, 3000.0]}, cash=cash)

    assert positions["a"].iloc[:4].tolist() == [300.0, 300.0, 600.0, 600.0]
    # The last trade is within its limit, so Rebalance alone decides how it rounds.
    assert positions["a"].iloc[4] == pytest.approx(1000 * (1 - cash), abs=1.0)


def test_limit_volume_uses_the_multiplier():
    # One contract is worth 1000, so 50 contracts are half of the capital.
    positions = _run_limit_volume({"a": [0.5, 0.5]}, {"a": [300.0, 300.0]}, children=[bt.Security("a", multiplier=10)])

    assert positions["a"].tolist() == [30.0, 50.0]


@pytest.mark.parametrize("limit, volume, expected", [(0.07, 100.0, 7.0), (0.29, 100.0, 29.0), (0.1, 57.0, 5.0), (0.1, 99.99999999995, 9.0)])
def test_limit_volume_rounds_down_to_whole_units(limit, volume, expected):
    positions = _run_limit_volume({"a": [1.0]}, {"a": [volume]}, limit=limit)

    assert positions["a"].tolist() == [expected]


@pytest.mark.parametrize(
    "limit, volume, expected",
    [
        (np.float16(0.1), 100.0, 10.0),
        (np.float32(0.29), 100.0, 29.0),
        (np.array(0.29, dtype=np.float32), 100.0, 29.0),
        (np.float32(0.29), 99.99999999995, 28.0),
        (np.float32(0.29), True, 0.0),
    ],
)
def test_limit_volume_preserves_narrow_decimal_fractions(limit, volume, expected):
    positions = _run_limit_volume({"YOGURT": [1.0]}, {"YOGURT": [volume]}, limit=limit, children=[bt.Security("YOGURT")])

    assert positions["YOGURT"].tolist() == [expected]


@pytest.mark.parametrize("mixed_dtypes", [False, True])
def test_limit_volume_does_not_round_up_a_narrow_decimal_cap(mixed_dtypes):
    volume = {"a": np.array([23.076923], dtype=np.float32)}
    if mixed_dtypes:
        volume["b"] = [100.0]

    # The decimal product is 2.99999999, even though widening the volume first makes it exceed 3.
    positions = _run_limit_volume({"a": [1.0]}, volume, limit=np.float32(0.13))

    assert positions["a"].tolist() == [2.0]


def test_limit_volume_does_not_exceed_fractional_cap():
    positions = _run_limit_volume({"a": [1.0]}, {"a": [1000.0]}, integer_positions=False)
    assert positions["a"].tolist() == [100.0]


@pytest.mark.parametrize("close_weight", [0.0, np.nan])
def test_limit_volume_applies_when_price_is_zero(close_weight):
    dates = pd.date_range("2024-01-01", periods=3)
    data = pd.DataFrame({"a": [100.0, 0.0, 0.0]}, index=dates)
    targets = pd.DataFrame({"a": [0.5, close_weight, close_weight]}, index=dates)
    volume = pd.DataFrame({"a": [10000.0, 0.0, 1000.0]}, index=dates)
    strategy = bt.Strategy("s", [algos.WeighTarget(targets), algos.LimitVolume(volume), algos.Rebalance()])
    test = bt.Backtest(strategy, data, initial_capital=100000.0)
    test.run()

    assert test.strategy["a"].positions.loc[dates].tolist() == [500.0, 500.0, 400.0]


def test_limit_volume_reads_additional_data():
    dates = pd.date_range("2024-01-01", periods=2)
    volume = pd.DataFrame({"a": [1000.0, 2000.0]}, index=dates)

    positions = _run_limit_volume({"a": [1.0, 1.0]}, None, algo=algos.LimitVolume("volume"), additional_data={"volume": volume})

    assert positions["a"].tolist() == [100.0, 300.0]


def test_limit_volume_skips_a_missing_date():
    volume = pd.DataFrame({"a": [1000.0]}, index=[pd.Timestamp("2024-01-02")])

    positions = _run_limit_volume({"a": [1.0, 1.0]}, volume)

    assert positions["a"].tolist() == [0.0, 100.0]


def test_limit_volume_leaves_child_strategies_unlimited():
    dates = pd.date_range("2024-01-01", periods=1)
    child = bt.Strategy("a", [algos.WeighSpecified(b=1.0), algos.Rebalance()], ["b"])
    volume = pd.DataFrame({"a": [10.0], "b": [10.0]}, index=dates)
    parent = bt.Strategy("s", [algos.WeighSpecified(a=0.5), algos.LimitVolume(volume), algos.Rebalance()], [child])
    test = bt.Backtest(parent, pd.DataFrame({"b": [100.0]}, index=dates), initial_capital=100_000.0)
    test.run()

    assert test.strategy["a"].value == pytest.approx(50_000.0)


def test_limit_volume_with_fixed_income_notional():
    dates = pd.date_range("2024-01-01", periods=3)
    data = pd.DataFrame(1.0, index=dates, columns=["a", "b"])
    volume = pd.DataFrame({"a": [1000.0, 1000.0, 9000.0], "b": [9000.0] * 3}, index=dates)
    notionals = pd.Series([1000.0, 1000.0, 200.0], index=dates)
    strategy = bt.FixedIncomeStrategy(
        "s",
        [algos.SetNotional("notionals"), algos.WeighSpecified(a=0.5, b=0.5), algos.LimitVolume(volume), algos.Rebalance()],
        [bt.FixedIncomeSecurity("a"), bt.FixedIncomeSecurity("b")],
    )
    test = bt.Backtest(strategy, data, additional_data={"notionals": notionals})
    test.run()

    positions = test.strategy.positions.loc[dates]
    np.testing.assert_allclose(positions["a"], [100.0, 200.0, 100.0])
    np.testing.assert_allclose(positions["b"], [500.0, 500.0, 100.0])


@pytest.mark.parametrize("limit", [0.0, -0.1, np.nan, np.inf])
def test_limit_volume_rejects_an_invalid_limit(limit):
    with pytest.raises(ValueError, match="limit"):
        algos.LimitVolume("volume", limit)


def test_limit_volume_rejects_negative_volume():
    with pytest.raises(ValueError, match="volume of a is negative"):
        _run_limit_volume({"a": [1.0]}, {"a": [-1.0]})


def test_limit_volume_can_replace_an_earlier_zero_limit():
    dates = pd.date_range("2024-01-01", periods=2)
    prices = pd.DataFrame({"a": 100.0}, index=dates)
    first = algos.LimitVolume(pd.DataFrame({"a": 0.0}, index=dates))
    last = algos.LimitVolume(pd.DataFrame({"a": 20_000.0}, index=dates))
    stack = [algos.WeighSpecified(a=1.0), first, last, algos.Rebalance()]
    test = bt.Backtest(bt.Strategy("s", stack), prices, initial_capital=100_000.0, progress_bar=False)
    test.run()

    assert test.strategy["a"].position == 1000.0


def _run_hold_untradable(targets, tradable, prices=None, cash=None, **kwargs):
    targets = pd.DataFrame(targets)
    dates = targets.index = pd.date_range("2024-01-01", periods=len(targets))
    data = pd.DataFrame(100.0 if prices is None else prices, index=dates, columns=targets.columns)
    tradable = pd.DataFrame(tradable, index=dates)

    def reserve(target):
        if cash is not None:
            target.temp["cash"] = cash
        return True

    stack = [algos.WeighTarget(targets), reserve, algos.HoldUntradable(tradable), algos.Rebalance()]
    kwargs.setdefault("commissions", lambda q, p: 0.0)
    test = bt.Backtest(bt.Strategy("s", stack), data, initial_capital=100_000.0, **kwargs)
    test.run()
    return test.strategy, test.strategy.positions.reindex(columns=targets.columns, fill_value=0.0).loc[dates]


@pytest.mark.parametrize("integer_positions", [True, False])
def test_hold_untradable_fits_the_other_targets_around_a_suspended_holding(integer_positions):
    targets = {"a": [0.5, 0.2, 0.2], "b": [0.5, 0.5, 0.5], "c": [0.0, 0.3, 0.3]}
    tradable = {"a": [True, False, True]}
    prices = {"a": [100.0, 150.0, 150.0], "b": 100.0, "c": 100.0}

    strategy, positions = _run_hold_untradable(targets, tradable, prices, integer_positions=integer_positions)

    # On the second date a is worth 75000 of 125000. The other 50000 is split 5 to 3.
    np.testing.assert_allclose(positions.iloc[1], [500.0, *((312.0, 187.0) if integer_positions else (312.5, 187.5))])
    np.testing.assert_allclose(positions.iloc[2], [166.0 if integer_positions else 25_000 / 150, 625.0, 375.0])
    assert strategy.capital >= -1e-9


def test_hold_untradable_keeps_a_holding_without_a_target():
    targets = {"a": [1.0, np.nan, np.nan], "b": [np.nan, 1.0, 1.0]}

    _, positions = _run_hold_untradable(targets, {"a": [True, False, True]})

    assert positions["a"].tolist() == [1000.0, 1000.0, 0.0]
    assert positions["b"].tolist() == [0.0, 0.0, 1000.0]


def test_hold_untradable_gives_an_unheld_security_no_weight():
    _, positions = _run_hold_untradable({"a": [0.4, 0.4], "b": [0.4, 0.4]}, {"a": [False, True]})

    assert positions["a"].tolist() == [0.0, 400.0]
    assert positions["b"].tolist() == [800.0, 400.0]


def test_hold_untradable_keeps_the_gross_exposure_of_long_short_targets():
    targets = {"a": [0.5, 0.2], "b": [-0.5, -0.2], "c": [np.nan, -0.6]}

    _, positions = _run_hold_untradable(targets, {"b": [True, False]})

    # b stays at -0.5 of a gross target of 1, so a and c share 0.5 in the ratio 2 to 6.
    assert positions.iloc[1].tolist() == [125.0, -500.0, -375.0]


def test_hold_untradable_drops_the_other_targets_when_holdings_use_the_total():
    targets = {"a": [0.9, 0.1], "b": [0.1, 0.4]}

    _, positions = _run_hold_untradable(targets, {"a": [True, False]})

    assert positions.iloc[1].tolist() == [900.0, 0.0]


@pytest.mark.parametrize("cash", [0.3, 1.0 / 3.0])
def test_hold_untradable_with_a_cash_reserve(cash):
    targets = {"a": [0.5, 0.1], "b": [0.5, 0.9]}

    strategy, positions = _run_hold_untradable(targets, {"a": [True, False]}, cash=cash, integer_positions=False)

    np.testing.assert_allclose(positions, [[500 * (1 - cash)] * 2] * 2)
    assert strategy.capital == pytest.approx(100_000 * cash)


def test_hold_untradable_keeps_a_holding_with_a_full_cash_reserve():
    dates = pd.date_range("2024-01-01", periods=2)
    data = pd.DataFrame(100.0, index=dates, columns=["a", "b"])
    tradable = pd.DataFrame({"a": [True, False]}, index=dates)

    def reserve(target):
        target.temp["cash"] = float(target.now == dates[1])
        return True

    stack = [algos.WeighSpecified(a=0.5, b=0.5), reserve, algos.HoldUntradable(tradable), algos.Rebalance()]
    test = bt.Backtest(bt.Strategy("s", stack), data, initial_capital=100_000.0, commissions=lambda q, p: 0.0)
    test.run()

    assert test.strategy.positions.loc[dates[1]].tolist() == [500.0, 0.0]


def test_hold_untradable_does_not_trade_despite_costs():
    targets = {"a": [1 / 3, 0.0, 0.1], "b": [1 / 3, 0.7, 0.2], "c": [1 / 3, 0.1, 0.6]}
    prices = {"a": [101.3, 97.1, 88.7], "b": [55.1, 61.7, 58.3], "c": [17.9, 21.3, 23.1]}

    _, positions = _run_hold_untradable(
        targets, {"a": [True, False, False]}, prices, commissions=lambda q, p: 5 + 0.002 * abs(q) * p, integer_positions=False
    )

    assert positions["a"].nunique() == 1
    assert (positions[["b", "c"]] > 0).all(axis=None)


@pytest.mark.parametrize("hold_first", [True, False])
def test_hold_untradable_works_with_limit_volume(hold_first):
    dates = pd.date_range("2024-01-01", periods=2)
    data = pd.DataFrame(100.0, index=dates, columns=["a", "b"])
    tradable = pd.DataFrame({"a": [True, False]}, index=dates)
    volume = pd.DataFrame({"a": [9000.0] * 2, "b": [2000.0] * 2}, index=dates)
    limits = [algos.HoldUntradable(tradable), algos.LimitVolume(volume)]
    stack = [algos.WeighSpecified(a=0.5, b=0.5), *(limits if hold_first else limits[::-1]), algos.Rebalance()]
    test = bt.Backtest(bt.Strategy("s", stack), data, initial_capital=100_000.0, commissions=lambda q, p: 0.0)
    test.run()

    assert test.strategy.positions.loc[dates].to_numpy().tolist() == [[500.0, 200.0], [500.0, 400.0]]


@pytest.mark.parametrize("first_notional, second_notional, held, remaining", [(1000.0, 800.0, 500.0, 300.0), (10242.0, np.float16(8192), 5121.0, 3071.0)])
def test_hold_untradable_with_fixed_income_notional(first_notional, second_notional, held, remaining):
    dates = pd.date_range("2024-01-01", periods=2)
    data = pd.DataFrame(1.0, index=dates, columns=["a", "b"])
    tradable = pd.DataFrame({"a": [True, False]}, index=dates)
    notionals = pd.Series([first_notional, second_notional], index=dates, dtype=object)
    strategy = bt.FixedIncomeStrategy(
        "s",
        [algos.SetNotional("notionals"), algos.WeighSpecified(a=0.5, b=0.5), algos.HoldUntradable(tradable), algos.Rebalance()],
        [bt.FixedIncomeSecurity("a"), bt.FixedIncomeSecurity("b")],
    )
    test = bt.Backtest(strategy, data, additional_data={"notionals": notionals})
    test.run()

    np.testing.assert_allclose(test.strategy.positions.loc[dates], [[held, held], [held, remaining]])


@pytest.mark.parametrize("dtype", ["boolean", object, float])
def test_hold_untradable_reads_additional_data_and_treats_missing_as_untradable(dtype):
    dates = pd.date_range("2024-01-01", periods=2, tz="Europe/London")
    data = pd.DataFrame(100.0, index=dates, columns=["a", "b"])
    tradable = pd.DataFrame({"a": [True, None]}, index=dates.tz_localize(None), dtype=object).astype(dtype)
    stack = [algos.WeighTarget("targets"), algos.HoldUntradable("tradable"), algos.Rebalance()]
    targets = pd.DataFrame({"a": [0.5, 0.0], "b": [0.5, 1.0]}, index=dates)
    test = bt.Backtest(bt.Strategy("s", stack), data, additional_data={"tradable": tradable, "targets": targets}, integer_positions=False)
    test.run()

    np.testing.assert_allclose(test.strategy.positions.loc[dates, ["a", "b"]], 5000.0)


def test_hold_untradable_skips_a_missing_date():
    dates = pd.date_range("2024-01-01", periods=2)
    strategy = bt.Strategy("s", children=["a"])
    strategy.setup(pd.DataFrame({"a": [100.0, 100.0]}, index=dates))
    strategy.update(dates[1])
    strategy.temp["weights"] = {"a": 1.0}

    assert not algos.HoldUntradable(pd.DataFrame({"a": [True]}, index=dates[:1]))(strategy)


@pytest.mark.parametrize("container", [dict, pd.Series, lambda weights: pd.Series(weights, dtype="float32")])
def test_hold_untradable_keeps_the_container_of_the_weights(container):
    dates = pd.date_range("2024-01-01", periods=1)
    strategy = bt.Strategy("s", children=["a", "b", "c"])
    strategy.setup(pd.DataFrame(100.0, index=dates, columns=["a", "b", "c"]))
    strategy.update(dates[0])
    algo = algos.HoldUntradable(pd.DataFrame({"a": [True], "b": [False]}, index=dates))
    weights = container({"a": 0.5, "c": 0.5})
    strategy.temp["weights"] = weights

    assert algo(strategy)
    assert dict(strategy.temp["weights"]) == {"a": 0.5, "c": 0.5}
    strategy.temp["weights"] = weights = container({"a": 0.25, "b": 0.5, "c": 0.25})
    assert algo(strategy)
    assert isinstance(strategy.temp["weights"], type(weights))
    assert dict(strategy.temp["weights"]) == {"a": 0.5, "c": 0.5}
    # The original targets are not changed in place.
    assert weights["b"] == 0.5


def test_hold_untradable_leaves_child_strategies_tradable():
    dates = pd.date_range("2024-01-01", periods=1)
    child = bt.Strategy("a", [algos.WeighSpecified(b=1.0), algos.Rebalance()], ["b"])
    tradable = pd.DataFrame({"a": [False]}, index=dates)
    parent = bt.Strategy("s", [algos.WeighSpecified(a=0.5), algos.HoldUntradable(tradable), algos.Rebalance()], [child])
    test = bt.Backtest(parent, pd.DataFrame({"b": [100.0]}, index=dates), initial_capital=100_000.0)
    test.run()

    assert test.strategy["a"].value == pytest.approx(50_000.0)


def test_rebalance_over_time():
    target = mock.MagicMock()
    rb = mock.MagicMock()

    algo = algos.RebalanceOverTime(n=2)
    # patch in rb function
    algo._rb = rb

    target.temp = {}
    target.temp["weights"] = {"a": 1, "b": 0}

    a = mock.MagicMock()
    a.weight = 0.0
    b = mock.MagicMock()
    b.weight = 1.0
    target.children = {"a": a, "b": b}

    assert algo(target)
    w = target.temp["weights"]
    assert len(w) == 2
    assert w["a"] == pytest.approx(0.5)
    assert w["b"] == pytest.approx(0.5)

    assert rb.called
    called_tgt = rb.call_args[0][0]
    called_tgt_w = called_tgt.temp["weights"]
    assert len(called_tgt_w) == 2
    assert called_tgt_w["a"] == pytest.approx(0.5)
    assert called_tgt_w["b"] == pytest.approx(0.5)

    # update weights for next call
    a.weight = 0.5
    b.weight = 0.5

    # clear out temp - same as would Strategy
    target.temp = {}

    assert algo(target)
    w = target.temp["weights"]
    assert len(w) == 2
    assert w["a"] == pytest.approx(1.0)
    assert w["b"] == pytest.approx(0.0)

    assert rb.call_count == 2

    # update weights for next call
    # should do nothing now
    a.weight = 1
    b.weight = 0

    # clear out temp - same as would Strategy
    target.temp = {}

    assert algo(target)
    # no diff in call_count since last time
    assert rb.call_count == 2


def test_rebalance_over_time_phases_out_omitted_target():
    target = mock.MagicMock()
    rb = mock.MagicMock()

    algo = algos.RebalanceOverTime(n=2)
    algo._rb = rb

    target.temp = {"weights": {"a": 1.0}}
    a = mock.MagicMock()
    a.weight = 0.5
    b = mock.MagicMock()
    b.weight = 0.5
    target.children = {"a": a, "b": b}

    assert algo(target)

    # Sparse and explicit-zero targets must follow the same interpolation path.
    assert list(target.temp["weights"]) == ["a", "b"]
    assert target.temp["weights"] == pytest.approx({"a": 0.75, "b": 0.25})
    assert rb.call_args[0][0] is target


@pytest.mark.parametrize("hedge_type", [bt.HedgeSecurity, bt.CouponPayingHedgeSecurity])
@pytest.mark.parametrize("close_hedge", [False, True])
@pytest.mark.parametrize("notional_base", [None, 20.0])
def test_rebalance_over_time_preserves_omitted_hedges(hedge_type, close_hedge, notional_base):
    dates = pd.date_range("2020-01-01", periods=2)
    prices = pd.DataFrame(100.0, index=dates, columns=["a", "b", "hedge"])
    strategy = bt.FixedIncomeStrategy(
        "s", children=[bt.CouponPayingSecurity("a"), bt.CouponPayingSecurity("b"), hedge_type("hedge")]
    )
    strategy.use_integer_positions(False)
    strategy.setup(prices, coupons=prices * 0.0)
    strategy.adjust(10000.0)
    strategy.update(dates[0])
    strategy["a"].transact(5)
    strategy["b"].transact(5)
    strategy["hedge"].transact(-2)
    strategy.update(dates[0])
    assert strategy["hedge"].weight == 0.0

    algo = algos.RebalanceOverTime(n=2)
    strategy.temp["weights"] = {"a": 1.0}
    if notional_base is not None:
        strategy.temp["notional_value"] = notional_base
    if close_hedge:
        strategy.temp["weights"]["hedge"] = 0.0
    assert algo(strategy)
    base = 10.0 if notional_base is None else notional_base
    assert strategy["a"].position == pytest.approx((5.0 + base) / 2)
    assert strategy["b"].position == pytest.approx(2.5)
    assert strategy["hedge"].position == (0 if close_hedge else -2)

    strategy.temp = {}
    if notional_base is not None:
        strategy.temp["notional_value"] = notional_base
    strategy.update(dates[1])
    assert algo(strategy)
    assert strategy["a"].position == pytest.approx(base)
    assert strategy["b"].position == 0.0
    assert strategy["hedge"].position == (0 if close_hedge else -2)


@pytest.mark.parametrize("security_type", [bt.FixedIncomeSecurity, bt.Security])
@pytest.mark.parametrize(("initial_notional", "lazy"), [(0.0, False), (0.0, True), (50.0, False), (150.0, False), (-50.0, False)])
def test_rebalance_over_time_explicit_notional_coordinates(security_type, initial_notional, lazy):
    dates = pd.date_range("2020-01-01", periods=5)
    strategy = bt.FixedIncomeStrategy("s", children=[security_type("a", multiplier=5, lazy_add=lazy)])
    strategy.use_integer_positions(False)
    strategy.setup(pd.DataFrame(2.0, index=dates, columns=["a"]))
    strategy.adjust(20000.0)
    strategy.update(dates[0])
    # FI notionals count units; ordinary security notionals include price and multiplier.
    notional_per_unit = 1.0 if security_type is bt.FixedIncomeSecurity else 10.0
    if initial_notional:
        strategy["a"].transact(initial_notional / notional_per_unit)
        strategy.update(dates[0])
    target_weight = -1.0 if initial_notional < 0 else 1.0
    weights = {"a": target_weight}
    algo = algos.RebalanceOverTime(n=3)

    for phase in range(1, 4):
        strategy.temp = {"notional_value": 100.0}
        strategy.update(dates[phase])
        if phase == 1:
            strategy.temp["weights"] = weights
        assert algo(strategy)
        expected_notional = initial_notional + (100.0 * target_weight - initial_notional) * phase / 3
        expected_position = expected_notional / notional_per_unit
        assert strategy["a"].position == pytest.approx(expected_position, rel=0, abs=1e-10)
        assert strategy.capital == pytest.approx(20000.0 - expected_position * 10.0, rel=0, abs=1e-8)
        assert strategy.value == pytest.approx(20000.0, rel=0, abs=1e-8)
        assert strategy.fees.sum() == 0.0
        assert weights == {"a": target_weight}


@pytest.mark.parametrize("initial_position", [0.0, 50.0])
def test_rebalance_over_time_explicit_notional_backtest(initial_position):
    dates = pd.date_range("2020-01-01", periods=3)

    class Seed(bt.Algo):
        def __call__(self, target):
            if target.now == dates[0] and initial_position:
                target.transact(initial_position, "a")
            return True

    strategy = bt.FixedIncomeStrategy(
        "s",
        [Seed(), algos.SetNotional("notionals"), algos.RunOnce(), algos.WeighSpecified(a=1.0), algos.run_always(algos.RebalanceOverTime(n=3))],
        children=[bt.FixedIncomeSecurity("a")],
    )
    prices = pd.DataFrame({"a": [100.0, 100.03, 99.99]}, index=dates)
    backtest = bt.Backtest(strategy, prices, initial_capital=20000.0, additional_data={"notionals": pd.Series(100.0, index=dates)}, integer_positions=False, progress_bar=False)
    backtest.run()

    # Price changes accrue on the previous phase's quantity, before the next trade.
    cash = 20000.0 - initial_position * 100.0
    previous = initial_position
    for phase, date in enumerate(dates, 1):
        quantity = initial_position + (100.0 - initial_position) * phase / 3
        cash -= (quantity - previous) * prices.at[date, "a"]
        assert backtest.strategy.positions.at[date, "a"] == pytest.approx(quantity, rel=0, abs=1e-10)
        assert backtest.strategy.cash.at[date] == pytest.approx(cash, rel=0, abs=1e-8)
        assert backtest.strategy.values.at[date] == pytest.approx(cash + quantity * prices.at[date, "a"], rel=0, abs=1e-8)
        previous = quantity
    assert backtest.strategy.fees.sum() == 0.0


@pytest.mark.parametrize("notional_dtype", [np.float16, np.float32])
def test_rebalance_over_time_low_precision_notional(notional_dtype):
    dates = pd.date_range("2020-01-01", periods=2)

    class Seed(bt.Algo):
        def __call__(self, target):
            if target.now == dates[0]:
                target.transact(1000000.0, "a")
                target.transact(-20000.0, "b")
            return True

    strategy = bt.FixedIncomeStrategy(
        "s",
        [Seed(), algos.SetNotional("notionals"), algos.RunOnce(), algos.WeighSpecified(a=1.0), algos.run_always(algos.RebalanceOverTime(n=2))],
        children=[bt.FixedIncomeSecurity("a"), bt.FixedIncomeSecurity("b")],
    )
    notionals = pd.Series(10000.0, index=dates, dtype=notional_dtype)
    backtest = bt.Backtest(strategy, pd.DataFrame(1.0, index=dates, columns=["a", "b"]), initial_capital=2000000.0, additional_data={"notionals": notionals}, integer_positions=False, progress_bar=False)
    # A finite small base must not downcast the much larger current exposure.
    with np.errstate(all="raise"):
        backtest.run()

    # Halfway to the requested holding, while the omitted short phases to zero.
    np.testing.assert_allclose(backtest.strategy.positions.loc[dates, ["a", "b"]], [[505000.0, -10000.0], [10000.0, 0.0]], rtol=1e-12, atol=1e-8)
    np.testing.assert_allclose(backtest.strategy.cash.loc[dates], [1505000.0, 1990000.0], rtol=1e-12, atol=1e-8)
    np.testing.assert_allclose(backtest.strategy.values.loc[dates], 2000000.0, rtol=1e-12, atol=1e-8)
    assert backtest.strategy.fees.sum() == 0.0
    pd.testing.assert_series_equal(notionals, pd.Series(10000.0, index=dates, dtype=notional_dtype))


@pytest.mark.parametrize(
    ("weight", "capital", "shares"),
    [
        (np.float16(0.5), 600.0, 1),
        (np.float32(0.625), 480.0, 1),
        (np.float16(0.625), 479.99, 0),
        (np.array(0.5, dtype=np.float16), 600.0, 1),
        (np.array(0.625, dtype=np.float32), 480.0, 1),
    ],
)
def test_rebalance_over_time_first_order_with_numpy_weights(weight, capital, shares):
    dates = pd.date_range("2020-01-01", periods=3)
    prices = pd.DataFrame({"x": [100.0, 120.0, 120.0]}, index=dates)
    strategy = bt.Strategy(
        "s",
        [algos.RunOnce(), algos.WeighSpecified(x=weight), algos.run_always(algos.RebalanceOverTime(n=3))],
    )
    backtest = bt.Backtest(strategy, prices, initial_capital=capital, integer_positions=True, progress_bar=False)
    backtest.run()

    # Only the plan with less capital falls short of one share on day one.
    assert backtest.strategy["x"].positions.loc[dates[0]] == shares
    assert backtest.strategy.values.loc[dates[1]] == pytest.approx(capital + 20.0 * shares)


def test_rebalance_over_time_preserves_whole_shares_with_narrow_cash():
    date = pd.Timestamp("2020-01-01")
    strategy = bt.Strategy("s", children=[bt.Security("x")])
    strategy.setup(pd.DataFrame({"x": [1.0]}, index=[date]))
    strategy.adjust(8192.0)
    strategy.update(date)
    strategy.transact(2001.0, "x")
    strategy.update(date)
    strategy.temp = {"cash": np.float16(0.3), "weights": {"x": np.float16(0.5)}}

    # The stored cash reserve leaves 5734 to invest. The first phase moves halfway
    # from 2001 shares to 2867 shares.
    assert algos.RebalanceOverTime(n=2)(strategy)
    assert strategy["x"].position == 2434.0


def test_rebalance_over_time_supports_sparse_weigh_target():
    dates = pd.date_range("2020-01-01", periods=4)
    prices = pd.DataFrame(
        {"a": [100.0, 100.0, 100.0, 100.0], "b": [100.0, 100.0, 100.0, 200.0]},
        index=dates,
    )
    targets = pd.DataFrame({"a": [0.5, 1.0], "b": [0.5, np.nan]}, index=dates[[0, 2]])
    strategy = bt.Strategy(
        "s",
        [
            algos.WeighTarget("targets"),
            algos.run_always(algos.RebalanceOverTime(n=2)),
        ],
    )
    backtest = bt.Backtest(
        strategy,
        prices,
        initial_capital=1000.0,
        integer_positions=False,
        additional_data={"targets": targets},
    )

    bt.run(backtest)

    # The first plan reaches 50/50 before the sparse target starts phasing out b.
    a = backtest.strategy.children["a"]
    b = backtest.strategy.children["b"]
    assert [a.positions.loc[dates[1]], b.positions.loc[dates[1]]] == pytest.approx([5.0, 5.0])
    assert [a.positions.loc[dates[2]], b.positions.loc[dates[2]]] == pytest.approx([7.5, 2.5])
    assert backtest.strategy.cash.loc[dates[2]] == pytest.approx(0.0)

    # Holding 2.5 shares of b through its price change independently yields 1,250.
    assert backtest.strategy.value == pytest.approx(1250.0)
    assert backtest.strategy.price == pytest.approx(125.0)


@pytest.mark.parametrize(
    ("cash", "initial_position", "target_weight", "n"),
    [
        pytest.param(0.5, 5.0, 1.0, 2, id="matched"),
        pytest.param(0.5, 2.0, 1.0, 2, id="increase"),
        pytest.param(0.5, 5.0, 0.4, 2, id="decrease"),
        pytest.param(0.5, 5.0, None, 2, id="omitted"),
        pytest.param(0.5, 5.0, 0.0, 2, id="explicit-zero"),
        pytest.param(0.5, 5.0, 0.4, 1, id="one-period"),
        pytest.param(0.0, 5.0, 1.0, 2, id="no-reserve"),
        pytest.param(1.0, 5.0, 1.0, 2, id="full-cash-transition"),
    ],
)
def test_rebalance_over_time_cash_coordinates(cash, initial_position, target_weight, n):
    dates = pd.date_range("2020-01-01", periods=n + 2)
    strategy = bt.Strategy("s", children=[bt.Security("x")])
    strategy.use_integer_positions(False)
    strategy.setup(pd.DataFrame(100.0, index=dates, columns=["x"]))
    strategy.adjust(1000.0)
    strategy.update(dates[0])
    strategy["x"].transact(initial_position)
    strategy.update(dates[0])
    weights = {} if target_weight is None else {"x": target_weight}
    original_weights = weights.copy()
    algo = algos.RebalanceOverTime(n=n)

    # Current weights use total NAV; targets use the slice left after reserving cash.
    initial_weight = initial_position * 100.0 / 1000.0
    final_weight = (1.0 - cash) * (target_weight or 0.0)
    for phase in range(1, n + 1):
        strategy.temp = {"cash": cash}
        strategy.update(dates[phase])
        if phase == 1:
            strategy.temp["weights"] = weights
        assert algo(strategy)
        expected = initial_weight + (final_weight - initial_weight) * phase / n
        # Rebalance's established full-cash path closes immediately, not gradually.
        if cash == 1.0:
            expected = 0.0
        assert strategy["x"].weight == pytest.approx(expected)
        assert strategy["x"].position == pytest.approx(expected * 10.0)
        assert strategy.capital == pytest.approx(1000.0 * (1.0 - expected))
        assert strategy.value == pytest.approx(1000.0)
        assert weights == original_weights

    strategy.temp = {"cash": cash}
    strategy.update(dates[-1])
    assert algo(strategy)
    assert "weights" not in strategy.temp


@pytest.mark.parametrize(("later_price", "fee"), [(100.0, 1.0), (102.0, 0.0), (98.0, 0.0)])
def test_rebalance_over_time_matched_cash_target_backtest(later_price, fee):
    class CashPlan(bt.Algo):
        def __call__(self, target):
            target.temp["cash"] = 0.5
            if target.now == dates[0]:
                target.transact(500.0, "x")
            elif target.now == dates[1]:
                target.temp["weights"] = {"x": 1.0}
            return True

    dates = pd.date_range("2020-01-01", periods=4)
    prices = pd.DataFrame({"x": [100.0, 100.0, later_price, later_price]}, index=dates)
    strategy = bt.Strategy("s", [CashPlan(), algos.RebalanceOverTime(n=2)])
    # Keep the initial holding exactly at its cash-scaled target even with fees enabled.
    backtest = bt.Backtest(
        strategy,
        prices,
        initial_capital=100000.0 + fee,
        commissions=lambda q, p: fee,
        integer_positions=False,
        progress_bar=False,
    )
    backtest.run()
    s = backtest.strategy
    assert s["x"].positions.loc[dates[1]] == pytest.approx(500.0)
    assert s.cash.loc[dates[1]] == pytest.approx(50000.0)
    # This market move occurs before the second phase: 500 shares must stay exposed.
    assert s.values.loc[dates[2]] == pytest.approx(50000.0 + 500.0 * later_price)
    assert s.fees.loc[dates[1]] == pytest.approx(0.0)
    assert s.fees.loc[dates[2]] == pytest.approx(0.0)


def test_require():
    target = mock.MagicMock()
    target.temp = {}

    algo = algos.Require(lambda x: len(x) > 0, "selected")
    assert not algo(target)

    target.temp["selected"] = []
    assert not algo(target)

    target.temp["selected"] = ["a", "b"]
    assert algo(target)


def test_run_every_n_periods():
    target = mock.MagicMock()
    target.temp = {}

    algo = algos.RunEveryNPeriods(n=3, offset=0)

    target.now = pd.to_datetime("2010-01-01")
    assert algo(target)
    # run again w/ no date change should not trigger
    assert not algo(target)

    target.now = pd.to_datetime("2010-01-02")
    assert not algo(target)

    target.now = pd.to_datetime("2010-01-03")
    assert not algo(target)

    target.now = pd.to_datetime("2010-01-04")
    assert algo(target)

    target.now = pd.to_datetime("2010-01-05")
    assert not algo(target)


def test_run_every_n_periods_offset():
    target = mock.MagicMock()
    target.temp = {}

    algo = algos.RunEveryNPeriods(n=3, offset=1)

    target.now = pd.to_datetime("2010-01-01")
    assert not algo(target)
    # run again w/ no date change should not trigger
    assert not algo(target)

    target.now = pd.to_datetime("2010-01-02")
    assert algo(target)

    target.now = pd.to_datetime("2010-01-03")
    assert not algo(target)

    target.now = pd.to_datetime("2010-01-04")
    assert not algo(target)

    target.now = pd.to_datetime("2010-01-05")
    assert algo(target)


def test_not():
    target = mock.MagicMock()
    target.temp = {}

    # run except on the 1/2/18
    runOnDateAlgo = algos.RunOnDate(pd.to_datetime("2018-01-02"))
    notAlgo = algos.Not(runOnDateAlgo)

    target.now = pd.to_datetime("2018-01-01")
    assert notAlgo(target)

    target.now = pd.to_datetime("2018-01-02")
    assert not notAlgo(target)


def test_or():
    target = mock.MagicMock()
    target.temp = {}

    # run on the 1/2/18
    runOnDateAlgo = algos.RunOnDate(pd.to_datetime("2018-01-02"))
    runOnDateAlgo2 = algos.RunOnDate(pd.to_datetime("2018-01-03"))
    runOnDateAlgo3 = algos.RunOnDate(pd.to_datetime("2018-01-04"))
    runOnDateAlgo4 = algos.RunOnDate(pd.to_datetime("2018-01-04"))

    orAlgo = algos.Or([runOnDateAlgo, runOnDateAlgo2, runOnDateAlgo3, runOnDateAlgo4])

    # verify it returns false when neither is true
    target.now = pd.to_datetime("2018-01-01")
    assert not orAlgo(target)

    # verify it returns true when the first is true
    target.now = pd.to_datetime("2018-01-02")
    assert orAlgo(target)

    # verify it returns true when the second is true
    target.now = pd.to_datetime("2018-01-03")
    assert orAlgo(target)

    # verify it returns true when both algos return true
    target.now = pd.to_datetime("2018-01-04")
    assert orAlgo(target)


def test_or_reuses_signals_from_an_iterator():
    dates = pd.date_range("2025-01-01", periods=4)
    target = mock.MagicMock()
    gate = algos.Or(iter([algos.RunOnDate(dates[1]), algos.RunOnDate(dates[3])]))

    for date, expected in zip(dates, [False, True, False, True]):
        target.now = date
        assert gate(target) == expected


def test_or_reads_changes_to_the_signal_list():
    signals = []
    gate = algos.Or(signals)
    target = mock.MagicMock()

    assert not gate(target)
    signals.append(lambda target: True)
    assert gate(target)
    signals.clear()
    assert not gate(target)


def test_or_accepts_a_generator_in_a_backtest():
    dates = pd.date_range("2025-01-01", periods=4)
    prices = pd.DataFrame({"asset": 100.0}, index=dates)
    gate = algos.Or(algos.RunOnDate(date) for date in dates[1::2])
    strategy = bt.Strategy("scheduled", [gate, algos.CapitalFlow(100)])
    backtest = bt.Backtest(strategy, prices, initial_capital=1000.0, progress_bar=False)
    backtest.run()

    assert backtest.strategy.values.loc[dates].tolist() == [1000, 1100, 1100, 1200]


def _target_vol_label_prices():
    returns = np.array([[0.10, 0.02], [-0.10, -0.04], [0.20, 0.06], [-0.20, -0.02], [0.10, 0.04], [-0.10, -0.06]])
    return pd.DataFrame(
        100 * np.cumprod(np.vstack([np.ones(2), 1 + returns]), axis=0),
        index=pd.date_range("2024-01-01", periods=7),
        columns=["a", "b"],
    )


@pytest.mark.parametrize("use_series", [False, True])
@pytest.mark.parametrize(
    "target, targets_by_position",
    [(0.1, [0.1, 0.1]), ({"a": 0.1, "b": 0.1}, [0.1, 0.1]), ({"a": 0.05}, [0.05, None]), ({"absent": np.inf}, [None, None])],
)
def test_TargetVol_uses_weight_labels(use_series, target, targets_by_position):
    prices = _target_vol_label_prices()
    strategy = bt.Strategy("s")
    strategy.setup(prices)
    strategy.update(prices.index[-1])
    strategy.temp["selected"] = ["a", "b"]
    assert algos.WeighInvVol()(strategy)
    weights = strategy.temp["weights"]
    strategy.temp["weights"] = weights if use_series else weights.to_dict()
    owned_weights = strategy.temp["weights"]

    # The six return pairs have zero means. Their product sums divided by five
    # give this sample covariance, independently of the production estimator.
    covariance = [[0.024, 0.0064], [0.0064, 0.00224]]
    inverse_vols = [1 / np.sqrt(covariance[i][i]) for i in range(2)]
    initial = [value / sum(inverse_vols) for value in inverse_vols]
    volatility = np.sqrt(252 * sum(initial[i] * covariance[i][j] * initial[j] for i in range(2) for j in range(2)))
    expected = [initial[i] if value is None else initial[i] * value / volatility for i, value in enumerate(targets_by_position)]
    assert algos.TargetVol(target)(strategy)
    assert strategy.temp["weights"] is owned_weights
    np.testing.assert_allclose([owned_weights[key] for key in ["a", "b"]], expected, rtol=1e-12)


@pytest.mark.parametrize("dtype", [np.float16, np.float32, "Float32"])
@pytest.mark.parametrize("named", [False, True], ids=["direct", "named"])
def test_TargetVol_narrow_series_reaches_rebalance(dtype, named):
    dates = pd.date_range("2024-01-01", periods=5)
    prices = pd.DataFrame({"a": [100.0, 110.0, 99.0, 99.0, 108.9]}, index=dates)
    targets = pd.DataFrame({"a": [0.5]}, index=dates[3:4], dtype=dtype)
    original = targets.copy()
    strategy = bt.Strategy(
        "s",
        [algos.WeighTarget("targets" if named else targets), algos.TargetVol(0.08, annualization_factor=1), algos.Rebalance()],
    )
    backtest = bt.Backtest(
        strategy,
        prices,
        initial_capital=99000,
        integer_positions=False,
        additional_data={"targets": targets} if named else None,
        progress_bar=False,
    )
    backtest.run()

    # Returns of 0.1, -0.1 and 0 give the half allocation a volatility of 0.05.
    # Scaling to 0.08 requires a weight of 0.8, which neither narrow dtype stores exactly.
    assert backtest.strategy["a"].position == pytest.approx(800, rel=1e-12)
    assert backtest.strategy.capital == pytest.approx(19800, rel=1e-12)
    assert backtest.strategy.value == pytest.approx(106920, rel=1e-12)
    pd.testing.assert_frame_equal(targets, original)


@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_TargetVol_preserves_replacement_of_narrow_weights(dtype):
    dates = pd.date_range("2024-01-01", periods=4)
    strategy = bt.Strategy("s")
    strategy.setup(pd.DataFrame({"a": [100.0, 150.0, 75.0, 75.0], "b": 100.0}, index=dates))
    strategy.update(dates[-1])
    strategy.temp["weights"] = pd.Series({"a": 0.75, "b": 0.25}, dtype=dtype)
    replacement = {"a": 0.375, "b": 0.625}

    class ReplacingTargetVol(algos.TargetVol):
        def __getattribute__(self, name):
            if name == "covar_method":
                strategy.temp["weights"] = replacement
            return super().__getattribute__(name)

    # Estimate volatility from the original 0.75 exposure to a, then scale the
    # live 0.375 weight by 0.125 / 0.375. The omitted b must retain its new weight.
    assert ReplacingTargetVol({"a": 0.125}, annualization_factor=1)(strategy)
    assert strategy.temp["weights"] is replacement
    assert replacement == pytest.approx({"a": 0.125, "b": 0.625})


@pytest.mark.parametrize("target", [0.1, {"a": 0.1, "b": 0.1}])
def test_TargetVol_native_series_reaches_rebalance(target):
    prices = _target_vol_label_prices()
    strategy = bt.Strategy(
        "s",
        [
            algos.RunOnDate(prices.index[-1]),
            algos.SelectAll(),
            algos.WeighInvVol(),
            algos.TargetVol(target),
            algos.Rebalance(),
        ],
    )
    backtest = bt.Backtest(strategy, prices, initial_capital=1000.0, integer_positions=False, progress_bar=False)
    result = bt.run(backtest)
    # Independently derived from the six observed returns: inverse-vol weights
    # .23401291874675292/.7659870812532471 have annual risk 1.1138192514017269.
    expected = np.array([0.02100995457317251, 0.06877121941367619])
    np.testing.assert_allclose(result.get_security_weights().loc[prices.index[-1], ["a", "b"]], expected, rtol=1e-12)
    np.testing.assert_allclose(backtest.positions.loc[prices.index[-1], ["a", "b"]], expected * 1000 / prices.iloc[-1], rtol=1e-12)
    covariance = np.array([[0.024, 0.0064], [0.0064, 0.00224]])
    assert np.sqrt(252 * expected @ covariance @ expected) == pytest.approx(0.1)
    assert backtest.strategy.value == pytest.approx(1000.0)


@pytest.mark.parametrize("target", [np.float16(0.1), {"a": np.float16(0.1)}, pd.Series({"a": np.float16(0.1)})])
def test_TargetVol_mapped_precision_reaches_rebalance(target):
    dates = pd.date_range("2024-01-01", periods=5)
    prices = pd.DataFrame({"a": [100.0, 110.0, 99.0, 99.0, 108.9]}, index=dates)
    strategy = bt.Strategy(
        "s",
        [
            algos.RunOnDate(dates[3]),
            algos.WeighSpecified(a=0.7),
            algos.TargetVol(target, annualization_factor=1),
            algos.Rebalance(),
        ],
    )
    backtest = bt.Backtest(strategy, prices, initial_capital=1_000_000, progress_bar=False)
    backtest.run()

    # Sample volatility is 0.1. The represented target 0.0999755859375 gives
    # weight 0.999755859375, enough for 10,098 whole shares at 99 each.
    assert backtest.positions.loc[dates[3], "a"] == 10_098
    assert backtest.strategy.capital == 298
    assert backtest.strategy.value == pytest.approx(1_099_970.2)


@pytest.mark.parametrize("method, variance", [("standard", 0.01), ("ledoit-wolf", 0.02 / 3)])
@pytest.mark.parametrize("weight, target", [(0.7, np.float32(0.1)), (70_000, np.float16(0.1))])
def test_TargetVol_mapped_precision_before_division(method, variance, weight, target):
    dates = pd.date_range("2024-01-01", periods=4)
    strategy = bt.Strategy("s")
    strategy.setup(pd.DataFrame({"a": [100.0, 110.0, 99.0, 99.0]}, index=dates))
    strategy.update(dates[-1])
    weights = {"a": weight}
    strategy.temp["weights"] = weights
    algo = algos.TargetVol({"a": target}, annualization_factor=1, covar_method=method)

    # The returns +0.1, -0.1, 0 give sample and population variances above.
    # A narrow product can round the ordinary weight or overflow on the integer.
    with np.errstate(over="raise", invalid="raise"):
        assert algo(strategy)
    assert strategy.temp["weights"] is weights
    assert weights["a"] == pytest.approx(float(target) / np.sqrt(variance), rel=1e-12)


def test_TargetVol_preserves_mixed_numpy_precision():
    dates = pd.date_range("2024-01-01", periods=4)
    strategy = bt.Strategy("s")
    strategy.setup(pd.DataFrame({"a": [100.0, 110.0, 99.0, 99.0], "b": 100.0}, index=dates))
    strategy.update(dates[-1])
    weight = np.float16(0.7)
    weights = {"a": weight, "b": 0.0}
    strategy.temp["weights"] = weights
    target = np.float32(0.1)

    # Two NumPy operands already give a float32 product. Unboxing just the
    # target would narrow that product to float16 under NumPy 2.
    assert algos.TargetVol({"a": target}, annualization_factor=1)(strategy)
    expected = float(np.float32(float(weight) * float(target))) / (float(weight) * 0.1)
    assert weights["a"] == pytest.approx(expected, rel=1e-12)
    assert weights["b"] == 0.0


@pytest.mark.parametrize("dtype", [float, bool])
def test_TargetVol_zero_weight_with_short_history_reaches_rebalance(dtype):
    dates = pd.date_range("2024-01-01", periods=5)
    prices = pd.DataFrame({"a": [100., 110., 99., 99., 108.9], "b": [np.nan, np.nan, 5., 5., 5.]}, index=dates)
    weights = pd.DataFrame([[0, 1], [1, 0]], index=dates[2:4], columns=["a", "b"], dtype=dtype)
    scale = algos.TargetVol(0.1, annualization_factor=1)

    def scale_after_entry(target):
        if target.now == dates[3]:
            return scale(target)
        return True

    strategy = bt.Strategy("s", [algos.WeighTarget(weights), scale_after_entry, algos.Rebalance()])
    backtest = bt.Backtest(strategy, prices, initial_capital=990, integer_positions=False, progress_bar=False)
    backtest.run()

    # The first allocation holds 198 units of b. On the next date b has only
    # one return, but a's three returns (+.1, -.1, 0) have sample volatility .1.
    assert backtest.positions.loc[dates[2], "b"] == pytest.approx(198)
    assert backtest.positions.loc[dates[3], "b"] == 0
    assert backtest.positions.loc[dates[3], "a"] == pytest.approx(10)
    assert backtest.strategy.capital == pytest.approx(0, abs=1e-9)
    assert backtest.strategy.value == pytest.approx(1089)


@pytest.mark.parametrize(
    "weights, target, method, error",
    [
        ({"c": 0.6, "b": 0., "a": 0.4}, 0.05, "standard", None),
        ({"c": 0.6, "b": 0., "a": 0.4}, {"a": 0.05}, "standard", None),
        ({"c": 0.6, "b": 0.01, "a": 0.4}, 0.05, "standard", "non-finite portfolio volatility"),
        ({"c": 0., "b": 0., "a": 0.}, 0.05, "standard", "non-finite portfolio volatility"),
        ({"c": 0.6, "b": 0., "a": 0.4}, {"a": 0.05, "b": np.inf}, "standard", "non-finite target volatility"),
        ({"c": 0.6, "b": 0., "a": 0.4}, 0.05, "ledoit-wolf", "0 sample"),
    ],
)
def test_TargetVol_zero_weight_covariance_boundary(weights, target, method, error):
    dates = pd.date_range("2024-01-01", periods=5)
    prices = pd.DataFrame({"a": [100., 110., 99., 99., 150.], "b": [np.nan, np.nan, np.nan, 5., 50.], "c": [100., 100., 110., 99., 40.]}, index=dates)
    strategy = bt.Strategy("s")
    strategy.setup(prices)
    strategy.update(dates[-1])
    owned = weights.copy()
    strategy.temp["weights"] = owned
    algo = algos.TargetVol(target, annualization_factor=1, covar_method=method, lag=pd.DateOffset(days=1))

    if error:
        # Shrinkage still requires complete observations, so b leaves no usable row.
        with pytest.raises(ValueError, match=error):
            algo(strategy)
        assert owned == weights
    else:
        # The lag excludes the last bar. Active returns are .04, .02, -.06, with sample variance .0028.
        volatility = np.sqrt(0.0028)
        assert algo(strategy)
        assert owned["a"] == pytest.approx(0.4 * 0.05 / volatility)
        assert owned["c"] == pytest.approx(0.6 if isinstance(target, dict) else 0.6 * 0.05 / volatility)
        assert owned["b"] == 0.
        assert list(owned) == list(weights)
    assert strategy.temp["weights"] is owned


def test_TargetVol_respects_native_covariance_columns():
    dates = pd.date_range("2024-01-01", periods=4)
    prices = pd.DataFrame({"a": [100.0, 110.0, 99.0, 99.0], "b": [100.0, 120.0, 96.0, 96.0]}, index=dates)
    prices["b"] = prices["b"].astype(object)
    strategy = bt.Strategy("s")
    strategy.setup(prices)
    strategy.update(dates[-1])
    weights = {"a": 1.0, "b": 1.0}
    strategy.temp["weights"] = weights

    # pandas 1.x can omit the object column, while newer pandas includes it.
    # The sample volatility is .1 for a alone and .3 for a+b.
    returns = pd.DataFrame({"a": [0.1, -0.1, 0.0], "b": pd.Series([0.2, -0.2, 0.0], dtype=object)})
    expected = 1 / 6 if "b" in returns.cov().columns else 0.5
    assert algos.TargetVol(0.05, annualization_factor=1)(strategy)
    assert weights == pytest.approx({"a": expected, "b": expected})
    assert strategy.temp["weights"] is weights


@pytest.mark.parametrize(
    "method, short_history, expected",
    [
        ("standard", False, {"a": 1 / 6, "b": 1 / 6}),
        # Ledoit-Wolf shrinks the population covariance toward its diagonal
        # mean by 1/3, giving a portfolio variance of 23/450.
        ("ledoit-wolf", False, {"a": 0.05 / np.sqrt(23 / 450), "b": 0.05 / np.sqrt(23 / 450)}),
        ("standard", True, {"a": 0.5, "b": 0.0}),
    ],
)
def test_TargetVol_reads_weights_after_covariance_selector(method, short_history, expected):
    dates = pd.date_range("2024-01-01", periods=4)
    prices = pd.DataFrame({"a": [100.0, 110.0, 99.0, 99.0], "b": [100.0, 120.0, 96.0, 96.0]}, index=dates)
    if short_history:
        prices.loc[dates[:3], "b"] = np.nan
    strategy = bt.Strategy("s")
    strategy.setup(prices)
    strategy.update(dates[-1])
    weights = {"a": 1.0, "b": 1.0 if short_history else 0.0}
    strategy.temp["weights"] = weights
    reads = []

    class ObservedTargetVol(algos.TargetVol):
        def __getattribute__(self, name):
            if name == "covar_method":
                reads.append(name)
                weights["b"] = 0.0 if short_history else 1.0
            return super().__getattribute__(name)

    assert ObservedTargetVol(0.05, covar_method=method, annualization_factor=1)(strategy)
    assert weights == pytest.approx(expected)
    assert strategy.temp["weights"] is weights
    assert len(reads) == (1 if method == "ledoit-wolf" else 2)


@pytest.mark.parametrize("covar_method", ["standard", "ledoit-wolf"])
def test_TargetVol(covar_method):

    s = bt.Strategy("s")

    dts = pd.date_range("2010-01-01", periods=7)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100.0)

    # high vol c1
    data.loc[dts[0], "c1"] = 95
    data.loc[dts[1], "c1"] = 105
    data.loc[dts[2], "c1"] = 95
    data.loc[dts[3], "c1"] = 105
    data.loc[dts[4], "c1"] = 95
    data.loc[dts[5], "c1"] = 105
    data.loc[dts[6], "c1"] = 95

    # low vol c2
    data.loc[dts[0], "c2"] = 99
    data.loc[dts[1], "c2"] = 101
    data.loc[dts[2], "c2"] = 99
    data.loc[dts[3], "c2"] = 101
    data.loc[dts[4], "c2"] = 99
    data.loc[dts[5], "c2"] = 101
    data.loc[dts[6], "c2"] = 99
    data["c3"] = data["c2"]

    targetVolAlgo = algos.TargetVol(
        0.1,
        lookback=pd.DateOffset(days=5),
        lag=pd.DateOffset(days=1),
        covar_method=covar_method,
        annualization_factor=1,
    )

    s.setup(data)
    s.update(dts[6])
    s.temp["weights"] = {"c1": 0.5, "c2": 0.5}

    assert targetVolAlgo(s)
    weights = s.temp["weights"]
    assert len(weights) == 2
    assert np.isclose(weights["c2"], weights["c1"])

    unannualized_c2_weight = weights["c1"]

    s.temp["weights"] = {"c3": 1.0}
    assert targetVolAlgo(s)
    assert targetVolAlgo.target_volatility == 0.1
    assert not np.isclose(s.temp["weights"]["c3"], 1.0)

    targetVolAlgo = algos.TargetVol(
        0.1 * np.sqrt(252),
        lookback=pd.DateOffset(days=5),
        lag=pd.DateOffset(days=1),
        covar_method=covar_method,
        annualization_factor=252,
    )

    s.setup(data)
    s.update(dts[6])
    s.temp["weights"] = {"c1": 0.5, "c2": 0.5}

    assert targetVolAlgo(s)
    weights = s.temp["weights"]
    assert len(weights) == 2
    assert np.isclose(weights["c2"], weights["c1"])

    assert np.isclose(unannualized_c2_weight, weights["c2"])


@pytest.mark.parametrize("covar_method", ["standard", "ledoit-wolf"])
@pytest.mark.parametrize(
    ("target_volatility", "expected_error"),
    [
        (0.1, "zero-volatility"),
        ({"c1": 0.1}, "zero-volatility"),
        (0.0, None),
        ({"c1": 0.0}, None),
        ({"c2": 0.1}, None),
    ],
)
def test_TargetVol_zero_volatility(
    covar_method: str,
    target_volatility: "float | dict[str, float]",
    expected_error: "str | None",
):
    s = bt.Strategy("s")
    dts = pd.date_range("2010-01-01", periods=5)
    data = pd.DataFrame(index=dts, columns=["c1"], data=100.0)

    target_vol_algo = algos.TargetVol(
        target_volatility,
        lookback=pd.DateOffset(days=4),
        lag=pd.DateOffset(days=0),
        covar_method=covar_method,
        annualization_factor=1,
    )

    s.setup(data)
    s.update(dts[-1])
    initial_weights = {"c1": 1.0}
    s.temp["weights"] = initial_weights.copy()

    # Preserve satisfied or omitted targets, and reject infeasible targets before mutation.
    if expected_error is None:
        assert target_vol_algo(s)
    else:
        with pytest.raises(ValueError, match=expected_error):
            target_vol_algo(s)
    assert s.temp["weights"] == initial_weights


@pytest.mark.parametrize("covar_method", ["standard", "ledoit-wolf"])
@pytest.mark.parametrize("target_volatility", [{}, {"absent": np.inf}])
@pytest.mark.parametrize("use_series", [False, True])
def test_TargetVol_unused_targets_without_history(covar_method, target_volatility, use_series):
    dates = pd.date_range("2024-01-01", periods=1)
    data = pd.DataFrame({"a": [100.0]}, index=dates)
    strategy = bt.Strategy("s")
    strategy.setup(data)
    strategy.update(dates[0])
    weights = pd.Series({"a": 1.0}) if use_series else {"a": 1.0}
    strategy.temp["weights"] = weights
    algo = algos.TargetVol(target_volatility, covar_method=covar_method)

    # An omitted target needs no estimate, even when its unused value is invalid.
    assert algo(strategy)
    assert strategy.temp["weights"] is weights
    assert dict(weights) == {"a": 1.0}
    assert algo.target_volatility is target_volatility
    pd.testing.assert_frame_equal(data, pd.DataFrame({"a": [100.0]}, index=dates))


@pytest.mark.parametrize("covar_method", ["standard", "ledoit-wolf"])
@pytest.mark.parametrize("target_volatility", [{}, {"absent": 0.1}])
def test_TargetVol_unused_targets_reach_rebalance(covar_method, target_volatility):
    dates = pd.date_range("2024-01-01", periods=3)
    data = pd.DataFrame({"a": 100.0}, index=dates)
    strategy = bt.Strategy(
        "s",
        [
            algos.RunOnce(),
            algos.WeighSpecified(a=1.0),
            algos.TargetVol(target_volatility, covar_method=covar_method),
            algos.Rebalance(),
        ],
    )
    backtest = bt.Backtest(strategy, data, initial_capital=1000.0, progress_bar=False)
    backtest.run()

    # The untouched unit weight invests the full 1,000 at 100 on the first bar.
    np.testing.assert_array_equal(backtest.positions.loc[dates, "a"], [10.0, 10.0, 10.0])
    np.testing.assert_array_equal(backtest.strategy.values.loc[dates], [1000.0, 1000.0, 1000.0])
    assert backtest.strategy.capital == 0.0


@pytest.mark.parametrize("covar_method", ["standard", "ledoit-wolf"])
@pytest.mark.parametrize("target_volatility", [0.0, {"a": 0.0}])
def test_TargetVol_zero_target_still_requires_history(covar_method, target_volatility):
    dates = pd.date_range("2024-01-01", periods=1)
    strategy = bt.Strategy("s")
    strategy.setup(pd.DataFrame({"a": [100.0]}, index=dates))
    strategy.update(dates[0])
    weights = {"a": 1.0}
    strategy.temp["weights"] = weights
    algo = algos.TargetVol(target_volatility, covar_method=covar_method)

    # Zero is an applicable target, not an omitted target.
    with pytest.raises(ValueError):
        algo(strategy)
    assert strategy.temp["weights"] is weights
    assert weights == {"a": 1.0}


def test_TargetVol_rejects_non_finite_volatility():
    s = bt.Strategy("s")
    dts = pd.date_range("2010-01-01", periods=1)
    data = pd.DataFrame(index=dts, columns=["c1"], data=100.0)
    target_vol_algo = algos.TargetVol(
        0.1,
        lookback=pd.DateOffset(days=1),
        lag=pd.DateOffset(days=0),
        annualization_factor=1,
    )

    s.setup(data)
    s.update(dts[-1])
    s.temp["weights"] = {"c1": 1.0}

    with pytest.raises(ValueError, match="non-finite"):
        target_vol_algo(s)


@pytest.mark.parametrize("covar_method", ["standard", "ledoit-wolf"])
@pytest.mark.parametrize("target_volatility", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("use_mapping", [False, True])
def test_TargetVol_rejects_non_finite_target(covar_method, target_volatility, use_mapping):
    dts = pd.date_range("2010-01-01", periods=5)
    data = pd.DataFrame({"c1": [100.0, 102.0, 99.0, 103.0, 100.0]}, index=dts)
    data["c2"] = data["c1"]
    s = bt.Strategy("s")
    s.setup(data)
    s.update(dts[-1])
    initial_weights = {"c1": 0.5, "c2": 0.5}
    s.temp["weights"] = initial_weights.copy()
    if use_mapping:
        target_volatility = {"c1": 0.1, "c2": target_volatility}
    target_vol_algo = algos.TargetVol(
        target_volatility,
        lookback=pd.DateOffset(days=4),
        lag=pd.DateOffset(days=0),
        covar_method=covar_method,
    )

    with pytest.raises(ValueError, match="non-finite target volatility"):
        target_vol_algo(s)
    assert s.temp["weights"] == initial_weights


@pytest.mark.parametrize("covar_method", ["standard", "ledoit-wolf"])
@pytest.mark.parametrize("integer_positions", [False, True])
def test_TargetVol_zero_volatility_backtest(covar_method, integer_positions):
    dts = pd.date_range("2010-01-01", periods=5)
    data = pd.DataFrame({"c1": 100.0}, index=dts)
    s = bt.Strategy(
        "s",
        [
            algos.RunAfterDate(dts[-2]),
            algos.WeighSpecified(c1=1.0),
            algos.TargetVol(
                0.1,
                lookback=pd.DateOffset(days=4),
                lag=pd.DateOffset(days=0),
                covar_method=covar_method,
            ),
            algos.Rebalance(),
        ],
    )
    backtest = bt.Backtest(s, data, integer_positions=integer_positions, progress_bar=False)

    with pytest.raises(ValueError, match="zero-volatility"):
        backtest.run()


@pytest.mark.parametrize("covar_method", ["standard", "ledoit-wolf"])
def test_PTE_Rebalance(covar_method):

    s = bt.Strategy("s")

    dts = pd.date_range("2010-01-01", periods=30 * 4)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100.0)

    # high vol c1
    # low vol c2
    for i, dt in enumerate(dts[:-2]):
        if i % 2 == 0:
            data.loc[dt, "c1"] = 95
            data.loc[dt, "c2"] = 101
        else:
            data.loc[dt, "c1"] = 105
            data.loc[dt, "c2"] = 99

    dt = dts[-2]
    data.loc[dt, "c1"] = 115
    data.loc[dt, "c2"] = 97

    s.setup(data)
    s.update(dts[-2])
    s.adjust(1000000)
    s.rebalance(0.4, "c1")
    s.rebalance(0.6, "c2")

    wdf = pd.DataFrame(np.zeros(data.shape), columns=data.columns, index=data.index)

    wdf["c1"] = 0.5
    wdf["c2"] = 0.5

    PTE_rebalance_Algo = bt.algos.PTE_Rebalance(
        0.01,
        wdf,
        lookback=pd.DateOffset(months=3),
        lag=pd.DateOffset(days=1),
        covar_method=covar_method,
        annualization_factor=252,
    )

    assert PTE_rebalance_Algo(s)

    s.rebalance(0.5, "c1")
    s.rebalance(0.5, "c2")

    assert not PTE_rebalance_Algo(s)


@pytest.mark.parametrize(
    ("price_tz", "weights_tz"),
    [(None, None), ("America/New_York", None), ("America/New_York", "America/New_York")],
    ids=["naive", "naive-weights", "aware-weights"],
)
def test_PTE_Rebalance_reads_naive_dates_in_backtest_timezone(price_tz, weights_tz):
    dts = pd.date_range("2010-01-01", periods=30 * 4)
    data = pd.DataFrame(100.0, index=dts.tz_localize(price_tz), columns=["c1", "c2"])
    # High vol c1, low vol c2.
    data.iloc[:-2:2] = [95.0, 101.0]
    data.iloc[1:-2:2] = [105.0, 99.0]
    data.iloc[-2] = [115.0, 97.0]
    s = bt.Strategy("s")
    s.setup(data)
    s.update(data.index[-2])
    s.adjust(1000000)
    s.rebalance(0.4, "c1")
    s.rebalance(0.6, "c2")

    wdf = pd.DataFrame(0.5, index=dts.tz_localize(weights_tz), columns=["c1", "c2"])
    algo = algos.PTE_Rebalance(0.01, wdf, lookback=pd.DateOffset(months=3), lag=pd.DateOffset(days=1))
    assert algo(s)

    s.rebalance(0.5, "c1")
    s.rebalance(0.5, "c2")
    assert not algo(s)


@pytest.mark.parametrize("multiplier", [1, 10])
def test_PTE_Rebalance_security_multiplier(multiplier: int):
    dates = pd.date_range("2010-01-01", periods=8)
    data = pd.DataFrame(
        {
            "c1": [100, 105, 95, 110, 90, 115, 105, 120],
            "c2": [100, 99, 101, 98, 102, 97, 103, 100],
        },
        index=dates,
    )
    strategy = bt.Strategy(
        "s",
        children=[bt.Security("c1", multiplier=multiplier), bt.Security("c2")],
    )
    strategy.use_integer_positions(False)
    strategy.setup(data)
    strategy.update(dates[-1])
    strategy.adjust(1_000_000)
    strategy.rebalance(0.4, "c1")
    strategy.rebalance(0.6, "c2")
    target_weights = pd.DataFrame({"c1": 0.4, "c2": 0.6}, index=dates)
    algo = bt.algos.PTE_Rebalance(
        0.01,
        target_weights,
        lookback=pd.DateOffset(days=6),
        lag=pd.DateOffset(days=1),
    )

    # Independently reconstruct economic weights from quantities and contract sizes.
    c1_weight: float = strategy["c1"].position * 120 * multiplier / strategy.value
    c2_weight: float = strategy["c2"].position * 100 / strategy.value
    assert c1_weight == pytest.approx(0.4)
    assert c2_weight == pytest.approx(0.6)
    assert not algo(strategy)


@pytest.mark.parametrize("covar_method", ["standard", "ledoit-wolf"])
@pytest.mark.parametrize("lazy", [False, True], ids=["explicit", "lazy"])
@pytest.mark.parametrize(
    ("multiplier", "reverse", "large_weight", "quote_factor", "target_weight", "should_rebalance"),
    [
        (1, False, 1.0, 1.0, 1.0, False),
        (10, False, 1.0, 1.0, 1.0, False),
        (10, True, 1.0, 1.0, 1.0, False),
        (10, True, 1.0, 1.0, 0.55, True),
        (10, False, -10.0, 1.0, -4.5, False),
        (10, False, 1.0, 1.1, 1.1, False),
    ],
)
def test_PTE_Rebalance_nested_multipliers(covar_method, lazy, multiplier, reverse, large_weight, quote_factor, target_weight, should_rebalance):
    dates = pd.date_range("2020-01-01", periods=9)
    quotes = np.array([100, 104, 99, 108, 102, 112, 105, 118, 110], dtype=float)
    data = pd.DataFrame({"a": quotes}, index=dates)
    sleeves = [
        bt.Strategy("small", children=[bt.Security("a", multiplier=1, lazy_add=lazy)]),
        bt.Strategy("large", children=[bt.Security("a", multiplier=multiplier, lazy_add=lazy)]),
    ]
    if reverse:
        sleeves.reverse()
    # Retain the underlying quote in the parent's otherwise sleeve-only universe.
    strategy = bt.Strategy("root", children=sleeves + [bt.Security("a", lazy_add=True)])
    strategy.use_integer_positions(False)
    strategy.setup(data)
    strategy.update(dates[-1])
    strategy.adjust(100_000)
    for name in ["small", "large"]:
        strategy.allocate(50_000, name)
        strategy[name].rebalance(1.0 if name == "small" else large_weight, "a")

    # Each sleeve owns half the NAV; allocations, not summed contract counts, define exposure.
    # The short case cancels raw quantities while retaining nonzero economic exposure.
    assert strategy.value == pytest.approx(100_000)
    for name, contract_size, weight in [("small", 1, 1.0), ("large", multiplier, large_weight)]:
        assert strategy[name]["a"].position == pytest.approx(50_000 * weight / (110 * contract_size))
    quantities = strategy.positions.copy()
    if quote_factor != 1.0:
        # PTE reads the current universe quote, even when the leaf's cached value differs.
        strategy.universe.at[dates[-1], "a"] = 110 * quote_factor
    target_weights = pd.DataFrame({"a": target_weight}, index=dates)
    algo = bt.algos.PTE_Rebalance(
        0.01,
        target_weights,
        lookback=pd.DateOffset(days=8),
        covar_method=covar_method,
    )

    # One asset makes the covariance oracle elementary: sample variance for standard,
    # population variance for one-dimensional Ledoit-Wolf (shrinkage has no effect).
    returns = quotes[1:] / quotes[:-1] - 1
    variance = np.var(returns, ddof=1 if covar_method == "standard" else 0)
    expected_weight = 0.5 * (1.0 + large_weight) * quote_factor
    expected_pte = abs(expected_weight - target_weight) * np.sqrt(252 * variance)
    assert (expected_pte > 0.01) == should_rebalance
    with np.errstate(all="raise"):
        assert bool(algo(strategy)) == should_rebalance
    pd.testing.assert_frame_equal(strategy.positions, quantities)
    pd.testing.assert_frame_equal(target_weights, pd.DataFrame({"a": target_weight}, index=dates))
    assert strategy.value == pytest.approx(100_000)


@pytest.mark.parametrize("covar_method", ["standard", "ledoit-wolf"])
@pytest.mark.parametrize(("target_weight", "should_rebalance"), [(1.0, False), (0.5, True)])
def test_PTE_Rebalance_reads_sleeve_holdings_outside_own_universe(covar_method, target_weight, should_rebalance):
    dates = pd.date_range("2020-01-01", periods=9)
    quotes = np.array([100, 104, 99, 108, 102, 112, 105, 118, 110], dtype=float)
    data = pd.DataFrame({"a": quotes}, index=dates)
    strategy = bt.Strategy("root", children=[bt.Strategy("sleeve", children=[bt.Security("a")])])
    strategy.use_integer_positions(False)
    strategy.setup(data)
    strategy.update(dates[-1])
    strategy.adjust(100_000)
    strategy.allocate(100_000, "sleeve")
    strategy["sleeve"].rebalance(1.0, "a")
    # The root's universe has its sleeve's price, not the security the sleeve holds.
    assert "a" not in strategy.universe.columns
    algo = bt.algos.PTE_Rebalance(
        0.01,
        pd.DataFrame({"a": target_weight}, index=dates),
        lookback=pd.DateOffset(days=8),
        covar_method=covar_method,
    )

    returns = quotes[1:] / quotes[:-1] - 1
    variance = np.var(returns, ddof=1 if covar_method == "standard" else 0)
    expected_pte = abs(1.0 - target_weight) * np.sqrt(252 * variance)
    assert (expected_pte > 0.01) == should_rebalance
    assert bool(algo(strategy)) == should_rebalance


@pytest.mark.parametrize("covar_method", ["standard", "ledoit-wolf"])
def test_PTE_Rebalance_uses_sleeve_price_alongside_underlying_quote(covar_method):
    dates = pd.date_range("2020-01-01", periods=9)
    quotes = np.array([100, 104, 99, 108, 102, 112, 105, 118, 110], dtype=float)
    sleeve_prices = np.array([100, 101, 101, 103, 102, 104, 104, 107, 105], dtype=float)
    strategy = bt.Strategy("root", children=[bt.Strategy("sleeve", children=[bt.Security("a")])])
    strategy.use_integer_positions(False)
    strategy.setup(pd.DataFrame({"a": quotes}, index=dates))
    strategy.update(dates[-1])
    strategy.adjust(100_000)
    strategy.allocate(100_000, "sleeve")
    strategy["sleeve"].rebalance(1.0, "a")
    strategy.update(dates[-1])
    strategy.universe["sleeve"] = sleeve_prices
    weights = pd.DataFrame({"a": 0.4, "sleeve": 0.6, "inactive": 0.0}, index=dates)

    algo = bt.algos.PTE_Rebalance(0.01, weights, lookback=pd.DateOffset(days=8), covar_method=covar_method)
    assert algo(strategy)

    algo.PTE_volatility_cap = 10.0
    assert not algo(strategy)


@pytest.mark.parametrize("algo_type", [algos.TargetVol, algos.PTE_Rebalance])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    "method,volatility",
    [("standard", 0.6817351331395756), ("ledoit-wolf", 0.6384028967120595), ("unknown", None)],
)
def test_volatility_algos_preserve_covariance_policy(algo_type, reverse, method, volatility):
    dates = pd.date_range("2020-01-01", periods=9)
    data = pd.DataFrame(
        {"a": [100, 104, 99, 108, 102, 112, 105, 118, 110],
         "b": [90, 92, 94, np.nan, 97, 95, 99, 101, 103]},
        index=dates,
    )
    labels = ["b", "a"] if reverse else ["a", "b"]
    strategy = bt.Strategy("s", children=[bt.Security("a", multiplier=2), bt.Security("b")])
    strategy.use_integer_positions(False)
    strategy.setup(data[labels])
    strategy.adjust(1000.0)
    strategy.update(dates[-1])
    initial_weights = {label: {"a": 0.6, "b": 0.4}[label] for label in labels}
    for label, weight in initial_weights.items():
        strategy.rebalance(weight, label)
    strategy.update(dates[-1])
    strategy.temp["weights"] = initial_weights.copy()
    owned_weights = strategy.temp["weights"]
    positions = strategy.positions.copy()
    reads = []

    # Sharing estimation must preserve observable selector reads on subclasses.
    class ObservedAlgo(algo_type):
        def __getattribute__(self, name):
            if name == "covar_method":
                reads.append(name)
            return super().__getattribute__(name)

    kwargs = {"lookback": pd.DateOffset(days=8), "lag": pd.DateOffset(days=1), "covar_method": method}
    algo = ObservedAlgo(0.1, **kwargs) if algo_type is algos.TargetVol else ObservedAlgo(
        (volatility or 1.0) * 0.99, pd.DataFrame(0.0, index=dates, columns=labels), **kwargs
    )
    calls = 1
    if volatility is None:
        with pytest.raises(NotImplementedError, match="^covar_method not implemented$"):
            algo(strategy)
    else:
        # Independent centered moments over the first eight prices give the two
        # volatilities above: pairwise ddof=1 versus complete-case Ledoit-Wolf.
        assert algo(strategy)
        if algo_type is algos.TargetVol:
            for label, weight in initial_weights.items():
                assert owned_weights[label] == pytest.approx(weight * 0.1 / volatility)
        else:
            algo.PTE_volatility_cap = volatility * 1.01
            assert not algo(strategy)
            calls = 2

    assert len(reads) == calls * (1 if method == "ledoit-wolf" else 2)
    assert strategy.temp["weights"] is owned_weights
    if volatility is None or algo_type is algos.PTE_Rebalance:
        assert owned_weights == initial_weights
    pd.testing.assert_frame_equal(strategy.positions, positions)
    assert strategy.value == pytest.approx(1000.0)


def test_close_dead_closes_zero_price_position():
    dates = pd.date_range("2010-01-01", periods=2)
    data = pd.DataFrame({"asset": [100.0, 0.0]}, index=dates)
    strategy = bt.Strategy("strategy", children=["asset"])
    strategy.setup(data)
    strategy.update(dates[0])
    strategy.adjust(1000.0)
    strategy.allocate(1000.0, "asset")
    strategy.update(dates[0])
    strategy.update(dates[1])
    strategy.temp["weights"] = {"asset": 1.0}

    assert algos.CloseDead()(strategy)

    assert strategy["asset"].position == 0.0
    assert "asset" not in strategy.temp["weights"]


@pytest.mark.parametrize("weights", [{"live": 0.5, "dead": 0.5}, pd.Series({"live": 0.5, "dead": 0.5})], ids=["dict", "series"])
def test_close_dead_removes_zero_price_target_that_is_not_a_child(weights):
    dates = pd.date_range("2010-01-01", periods=2)
    data = pd.DataFrame({"live": [100.0, 100.0], "dead": [0.0, 0.0]}, index=dates)
    # String children are created lazily, so "dead" is not a child until traded.
    strategy = bt.Strategy("strategy", children=["live", "dead"])
    strategy.setup(data)
    strategy.update(dates[0])
    strategy.temp["weights"] = weights

    assert algos.CloseDead()(strategy)

    assert dict(strategy.temp["weights"]) == {"live": 0.5}
    assert "dead" not in strategy.children


@pytest.mark.parametrize("dtype", ["Int64", "Float64"])
@pytest.mark.parametrize("securities", [False, True], ids=["names", "securities"])
def test_close_dead_keeps_target_with_missing_nullable_price(dtype, securities):
    date = pd.Timestamp("2010-01-01")
    data = pd.DataFrame({name: pd.array([value], dtype=dtype) for name, value in [("live", 100), ("missing", None), ("dead", 0)]}, index=[date])
    names = ["live", "missing", "dead"]
    strategy = bt.Strategy("strategy", children=[bt.Security(n) for n in names] if securities else names)
    strategy.setup(data)
    strategy.update(date)
    strategy.temp["weights"] = {"live": 0.5, "missing": 0.25, "dead": 0.25}

    # A missing price is not a dead security, and pd.NA must not reach a truth test.
    assert algos.CloseDead()(strategy)

    assert strategy.temp["weights"] == {"live": 0.5, "missing": 0.25}


@pytest.mark.parametrize("children", [None, ["live", "dead"], [bt.Security("live"), bt.Security("dead")]], ids=["default", "names", "securities"])
def test_close_dead_lets_rebalance_skip_unheld_zero_price_security(children):
    dates = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame({"live": [10.0, 11.0, 12.0], "dead": [0.0, 0.0, 0.0]}, index=dates)
    strategy = bt.Strategy(
        "strategy",
        [
            algos.RunDaily(),
            algos.SelectThese(["live", "dead"], include_negative=True),
            algos.WeighEqually(),
            algos.CloseDead(),
            algos.Rebalance(),
        ],
        children=children,
    )
    backtest = bt.Backtest(strategy, data, initial_capital=1000.0, progress_bar=False)

    backtest.run()

    # Day 1: 0.5 * 1000 buys 50 shares at 10. Day 2: 0.5 * (50 * 11 + 500) = 525 -> 47 shares at 11.
    np.testing.assert_array_equal(backtest.strategy["live"].positions, [0.0, 50.0, 47.0, 47.0])
    np.testing.assert_allclose(backtest.strategy.values, [1000.0, 1000.0, 1050.0, 1097.0])
    assert "dead" not in backtest.strategy.children or backtest.strategy["dead"].position == 0.0


@pytest.mark.parametrize("dtype", ["Int64", "Float64", "boolean"])
def test_close_dead_preserves_missing_prices_in_mixed_dtype_universe(dtype):
    date = pd.Timestamp("2010-01-01")
    data = pd.DataFrame(
        {"missing": [np.nan], "dead": pd.array([0], dtype=dtype), "live": pd.array([1], dtype=dtype)},
        index=[date],
    )
    strategy = bt.Strategy("strategy", children=[bt.Security(name) for name in data.columns])
    strategy.setup(data)
    strategy.update(date)
    strategy.temp["weights"] = {"missing": 0.5, "dead": 0.25, "live": 0.25}

    # A mixed-dtype row can turn NumPy NaN into pd.NA, whose truth value raises.
    assert algos.CloseDead()(strategy)

    assert strategy.temp["weights"] == {"missing": 0.5, "live": 0.25}
    assert all(child.position == 0 for child in strategy.children.values())


def test_close_dead_observes_price_changes_from_earlier_close():
    target = mock.Mock()
    target.now = pd.Timestamp("2010-01-01")
    target.universe = pd.DataFrame({"first": pd.array([0], dtype="Int64"), "later": [100.0]}, index=[target.now])
    target.children = {"first": None, "later": None}
    target.temp = {"weights": {"first": 0.5, "later": 0.5}}

    # Closing one child may change the market data seen by the next child.
    def close(child):
        target.universe.at[target.now, "later"] = 0.0

    target.close.side_effect = close
    assert algos.CloseDead()(target)

    assert target.close.call_args_list == [mock.call("first"), mock.call("later")]
    assert target.temp["weights"] == {}


@pytest.mark.parametrize("temp", [{}, {"weights": {}}])
def test_close_dead_without_work_does_not_require_market_data(temp):
    target = mock.Mock(spec=["temp", "children"])
    target.temp = temp
    target.children = {}

    assert algos.CloseDead()(target)


def test_close_positions_after_date():
    c1 = bt.Security("c1")
    c2 = bt.Security("c2")
    c3 = bt.Security("c3")
    s = bt.Strategy("s", children=[c1, c2, c3])
    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2", "c3"], data=100)
    c1 = s["c1"]
    c2 = s["c2"]
    c3 = s["c3"]

    cutoffs = pd.DataFrame({"date": [dts[1], dts[2]]}, index=["c1", "c2"])

    algo = algos.ClosePositionsAfterDates("cutoffs")

    s.setup(data, cutoffs=cutoffs)

    s.update(dts[0])
    s.transact(100, "c1")
    s.transact(100, "c2")
    s.transact(100, "c3")
    algo(s)
    assert c1.position == 100
    assert c2.position == 100
    assert c3.position == 100

    # Don't run anything on dts[1], even though that's when c1 closes
    s.update(dts[2])
    algo(s)
    assert c1.position == 0
    assert c2.position == 0
    assert c3.position == 100
    assert s.perm["closed"] == set(["c1", "c2"])


def test_close_positions_after_date_does_not_close_twice_during_commission():
    dates = pd.date_range("2026-01-01", periods=3)
    data = pd.DataFrame({"a": [100.0, 100.0, 110.0], "b": [100.0, 100.0, 120.0]}, index=dates)
    cutoffs = pd.DataFrame({"date": dates[1]}, index=["a", "b"])
    strategy = bt.Strategy("s", children=["a", "b"])
    close = algos.ClosePositionsAfterDates("cutoffs")
    strategy.setup(data, cutoffs=cutoffs)
    strategy.adjust(1000.0)
    strategy.update(dates[0])
    strategy.transact(2.0, "a")
    strategy.transact(1.0, "b")
    strategy.update(dates[1])
    quantities = []

    def commission(quantity, price):
        quantities.append(quantity)
        if len(quantities) == 1:
            close(strategy)
        return 0.0

    strategy.set_commissions(commission)
    close(strategy)
    strategy.update(dates[2])
    assert quantities == [-2.0, -1.0]
    assert strategy["a"].position == strategy["b"].position == 0.0
    assert strategy.perm["closed"] == {"a", "b"}
    assert strategy.capital == strategy.value == 1000.0


@pytest.mark.parametrize("replace_closed", [False, True])
def test_close_positions_after_date_preserves_nested_close_after_rejection(replace_closed):
    dates = pd.date_range("2026-01-01", periods=2)
    data = pd.DataFrame(100.0, index=dates, columns=["a", "b"])
    cutoffs = pd.DataFrame({"date": dates[1]}, index=["a", "b"])
    strategy = bt.FixedIncomeStrategy("s", children=["a", "b"])
    close = algos.ClosePositionsAfterDates("cutoffs")
    strategy.setup(data, cutoffs=cutoffs)
    strategy.adjust(1000.0)
    strategy.update(dates[0])
    strategy.transact(2.0, "a")
    strategy.transact(1.0, "b")
    strategy.update(dates[1])
    error = ValueError("first close rejected")
    quantities = []

    def commission(quantity, price):
        quantities.append(quantity)
        if len(quantities) == 1:
            close(strategy)
            if replace_closed:
                strategy.perm["closed"] = strategy.perm["closed"].copy()
            raise error
        return 0.0

    strategy.set_commissions(commission)
    with pytest.raises(ValueError) as raised:
        close(strategy)
    assert raised.value is error
    assert quantities == [-2.0, -1.0]
    assert strategy["a"].position == 2.0
    assert strategy["b"].position == 0.0
    assert strategy.perm["closed"] == {"b"}
    strategy.temp["selected"] = ["a", "b"]
    algos.SelectActive()(strategy)
    assert strategy.temp["selected"] == ["a"]


def test_roll_positions_after_date():
    c1 = bt.Security("c1")
    c2 = bt.Security("c2")
    c3 = bt.Security("c3")
    s = bt.Strategy("s", children=[c1, c2, c3])
    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2", "c3"], data=100)
    c1 = s["c1"]
    c2 = s["c2"]
    c3 = s["c3"]

    roll = pd.DataFrame(
        {"date": [dts[1], dts[2]], "target": ["c3", "c1"], "factor": [0.5, 2.0]},
        index=["c1", "c2"],
    )

    algo = algos.RollPositionsAfterDates("roll")

    s.setup(data, roll=roll)

    s.update(dts[0])
    s.transact(100, "c1")
    s.transact(100, "c2")
    s.transact(100, "c3")
    algo(s)
    assert c1.position == 100
    assert c2.position == 100
    assert c3.position == 100

    # Don't run anything on dts[1], even though that's when c1 closes
    s.update(dts[2])
    algo(s)
    assert c1.position == 200  # From c2
    assert c2.position == 0
    assert c3.position == 100 + 50
    # c1 received c2's position but remains inactive while waiting to roll.
    assert s.perm["rolled"] == {"c1", "c2"}

    algo(s)
    assert c1.position == 0
    assert c3.position == 100 + 50 + 100
    assert s.perm["rolled"] == set(["c1", "c2"])


def test_close_positions_after_date_with_tz_aware_dates():
    s = bt.Strategy("s", children=[bt.Security("c1"), bt.Security("c2")])
    dts = pd.date_range("2010-01-01", periods=3, tz="America/New_York")
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100)
    cutoffs = pd.DataFrame({"date": pd.to_datetime(["2010-01-02", "2010-01-03"])}, index=["c1", "c2"])

    algo = algos.ClosePositionsAfterDates("cutoffs")
    s.setup(data, cutoffs=cutoffs)
    s.update(dts[0])
    s.transact(100, "c1")
    s.transact(100, "c2")

    s.update(dts[1])
    algo(s)
    assert s["c1"].position == 0
    assert s["c2"].position == 100
    assert s.perm["closed"] == {"c1"}


def test_roll_positions_after_date_with_tz_aware_dates():
    s = bt.Strategy("s", children=[bt.Security("c1"), bt.Security("c2"), bt.Security("c3")])
    dts = pd.date_range("2010-01-01", periods=3, tz="America/New_York")
    data = pd.DataFrame(index=dts, columns=["c1", "c2", "c3"], data=100)
    roll = pd.DataFrame(
        {"date": pd.to_datetime(["2010-01-02", "2010-01-03"]), "target": ["c3", "c1"], "factor": [0.5, 2.0]},
        index=["c1", "c2"],
    )

    algo = algos.RollPositionsAfterDates("roll")
    s.setup(data, roll=roll)
    s.update(dts[0])
    s.transact(100, "c1")
    s.transact(100, "c2")

    s.update(dts[1])
    algo(s)
    assert s["c1"].position == 0
    assert s["c2"].position == 100
    assert s["c3"].position == 50
    assert s.perm["rolled"] == {"c1"}


def test_close_positions_after_date_marks_lazily_added_securities():
    # c2 is given by name and c3 with lazy_add=True: neither joins target.children until it is traded.
    s = bt.Strategy("s", children=[bt.Security("c1"), "c2", bt.Security("c3", lazy_add=True)])
    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2", "c3"], data=100)
    cutoffs = pd.DataFrame({"date": pd.to_datetime(["2010-01-02", "2010-01-02", "2010-01-03"])}, index=["c1", "c2", "c3"])

    algo = algos.ClosePositionsAfterDates("cutoffs")
    s.setup(data, cutoffs=cutoffs)
    s.update(dts[0])
    s.transact(100, "c1")

    s.update(dts[1])
    algo(s)
    assert s["c1"].position == 0
    assert "c2" not in s.children
    assert s.perm["closed"] == {"c1", "c2"}

    s.temp["selected"] = ["c1", "c2", "c3"]
    assert algos.SelectActive()(s)
    assert s.temp["selected"] == ["c3"]


@pytest.mark.parametrize("declared", ["children", "lazy", "undeclared"])
@pytest.mark.parametrize("algo", ["close", "roll"])
def test_securities_past_their_date_stay_out_of_backtest(algo, declared):
    dates = pd.date_range("2024-01-01", periods=3)
    data = pd.DataFrame(100.0, index=dates, columns=["a", "b", "c"])
    # b is past its close or roll date before the backtest starts, so it is never selected.
    if algo == "close":
        dated = bt.algos.ClosePositionsAfterDates("dates")
        table = pd.DataFrame({"date": [pd.Timestamp("2023-12-01")]}, index=["b"])
    else:
        dated = bt.algos.RollPositionsAfterDates("dates")
        table = pd.DataFrame({"date": [pd.Timestamp("2023-12-01")], "target": ["c"], "factor": [1.0]}, index=["b"])
    stack = [dated, bt.algos.RunDaily(), bt.algos.SelectAll(), bt.algos.SelectActive(), bt.algos.WeighEqually(), bt.algos.Rebalance()]
    # Securities given lazily, or not given at all, only become children when first traded.
    children = None if declared == "undeclared" else [bt.Security(name, lazy_add=declared == "lazy") for name in ["a", "b", "c"]]
    backtest = bt.Backtest(
        bt.Strategy("s", stack, children),
        data,
        initial_capital=1000.0,
        integer_positions=False,
        commissions=lambda q, p: 1.0,
        additional_data={"dates": table},
    )
    backtest.run()

    # One purchase each of a and c on the first date: 998 after two 1.0 commissions buys 4.99 of each.
    assert backtest.strategy.fees.sum() == 2.0
    assert backtest.strategy.positions[["a", "c"]].iloc[-1].tolist() == pytest.approx([4.99, 4.99])
    assert backtest.strategy.value == pytest.approx(998.0)


def test_roll_positions_after_date_marks_lazily_added_securities():
    s = bt.Strategy("s", children=[bt.Security("c1"), bt.Security("c2", lazy_add=True), bt.Security("c3", lazy_add=True)])
    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2", "c3"], data=100)
    roll = pd.DataFrame({"date": pd.to_datetime(["2010-01-02", "2010-01-02"]), "target": ["c3", "c3"], "factor": [0.5, 2.0]}, index=["c1", "c2"])

    algo = algos.RollPositionsAfterDates("roll")
    s.setup(data, roll=roll)
    s.update(dts[0])
    s.transact(100, "c1")

    s.update(dts[1])
    algo(s)
    assert s["c1"].position == 0
    assert s["c3"].position == 50
    assert "c2" not in s.children
    assert s.perm["rolled"] == {"c1", "c2"}


@pytest.mark.parametrize("declared", ["children", "lazy", "undeclared"])
def test_roll_positions_after_date_validates_untraded_securities(declared):
    dts = pd.date_range("2010-01-01", periods=2)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100.0)
    roll = pd.DataFrame({"date": [dts[0]], "target": ["c2"], "factor": [np.nan]}, index=["c1"])
    children = None if declared == "undeclared" else [bt.Security(name, lazy_add=declared == "lazy") for name in ["c1", "c2"]]
    s = bt.Strategy("s", children=children)
    s.setup(data, roll=roll)
    s.update(dts[1])

    # c1 has never been traded, but its due roll is still checked.
    with pytest.raises(ValueError, match="must be finite"):
        algos.RollPositionsAfterDates("roll")(s)
    assert "rolled" not in s.perm


@pytest.mark.parametrize(("position", "factor"), [(0.0, 1.0), (2.0, 0.0)])
def test_roll_positions_after_date_marks_lazy_target_of_zero_transfer(position, factor):
    dates = pd.date_range("2024-01-01", periods=2)
    data = pd.DataFrame(100.0, index=dates, columns=["a", "b", "c"])
    roll = pd.DataFrame({"date": [dates[1], dates[1]], "target": ["b", "c"], "factor": [factor, 1.0]}, index=["a", "b"])
    strategy = bt.Strategy("s", children=[bt.Security("a"), "b", "c"])
    strategy.setup(data, roll=roll)
    strategy.adjust(1000.0)
    strategy.update(dates[0])
    strategy.transact(position, "a")
    strategy.update(dates[1])

    assert algos.RollPositionsAfterDates("roll")(strategy)
    assert strategy.perm["rolled"] == {"a", "b"}
    strategy.temp["selected"] = ["a", "b", "c"]
    assert algos.SelectActive()(strategy)
    assert strategy.temp["selected"] == ["c"]


def test_roll_positions_after_date_rolls_on_a_lazily_added_target():
    s = bt.Strategy("s", children=[bt.Security("c1"), bt.Security("c2", lazy_add=True), bt.Security("c3", lazy_add=True)])
    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2", "c3"], data=100)
    roll = pd.DataFrame({"date": [dts[0], dts[0]], "target": ["c2", "c3"], "factor": [1.0, 1.0]}, index=["c1", "c2"])

    algo = algos.RollPositionsAfterDates("roll")
    s.setup(data, roll=roll)
    s.update(dts[0])
    s.transact(100, "c1")

    # c2 is due as well, but it receives c1's position in this call, so it rolls on in the next.
    s.update(dts[1])
    algo(s)
    assert s["c2"].position == 100
    assert s.perm["rolled"] == {"c1", "c2"}

    s.update(dts[2])
    algo(s)
    assert s["c2"].position == 0
    assert s["c3"].position == 100
    assert s.perm["rolled"] == {"c1", "c2"}


@pytest.mark.parametrize("held", [0, 50])
@pytest.mark.parametrize("staggered", [False, True])
def test_roll_positions_after_date_rolls_on_a_declared_target(held, staggered):
    # Same chain as the lazily added target above, but c2 is declared as a
    # normal child. Declaration style must not strand the received position
    # in the expired intermediate security.
    s = bt.Strategy("s", children=[bt.Security("c1"), bt.Security("c2"), bt.Security("c3", lazy_add=True)])
    dts = pd.date_range("2010-01-01", periods=4)
    data = pd.DataFrame(index=dts, columns=["c1", "c2", "c3"], data=100)
    roll = pd.DataFrame({"date": [dts[2] if staggered else dts[1], dts[1]], "target": ["c2", "c3"], "factor": [1.0, 1.0]}, index=["c1", "c2"])

    algo = algos.RollPositionsAfterDates("roll")
    s.setup(data, roll=roll)
    s.update(dts[0])
    s.transact(100, "c1")
    if held:
        s.transact(held, "c2")

    if staggered:
        s.update(dts[1])
        algo(s)
        assert s.perm["rolled"] == {"c2"}

    s.update(dts[2])
    algo(s)
    assert s["c1"].position == 0
    assert s["c2"].position == 100
    assert s["c3"].position == held
    assert s.perm["rolled"] == {"c1", "c2"}
    s.temp["selected"] = ["c1", "c2", "c3"]
    assert algos.SelectActive()(s)
    assert s.temp["selected"] == ["c3"]

    s.update(dts[3])
    algo(s)
    assert s["c2"].position == 0
    assert s["c3"].position == 100 + held
    assert s.perm["rolled"] == {"c1", "c2"}


def test_roll_positions_after_date_does_not_restart_a_cycle():
    dates = pd.date_range("2026-01-01", periods=4)
    strategy = bt.Strategy("roll", children=[bt.Security("a"), bt.Security("b")])
    roll = pd.DataFrame({"date": dates[1], "target": ["b", "a"], "factor": [1.0, 1.0]}, index=["a", "b"])
    strategy.setup(pd.DataFrame(100.0, index=dates, columns=["a", "b"]), roll=roll)
    strategy.update(dates[0])
    strategy.transact(2, "a")
    algo = algos.RollPositionsAfterDates("roll")

    for date in dates[1:]:
        strategy.update(date)
        assert algo(strategy)
        assert strategy["a"].position == 0
        assert strategy["b"].position == 2
        assert strategy.perm["rolled"] == {"a", "b"}


@pytest.mark.parametrize("staggered", [False, True])
def test_roll_positions_after_date_does_not_repeat_a_destination_self_roll(staggered):
    dates = pd.date_range("2026-01-01", periods=4)
    strategy = bt.Strategy("roll", children=[bt.Security("a"), bt.Security("b")])
    roll = pd.DataFrame({"date": [dates[2] if staggered else dates[1], dates[1]], "target": ["b", "b"], "factor": [1.0, 0.5]}, index=["a", "b"])
    strategy.setup(pd.DataFrame(100.0, index=dates, columns=["a", "b"]), roll=roll)
    strategy.update(dates[0])
    strategy.transact(3, "a")
    strategy.transact(10, "b")
    algo = algos.RollPositionsAfterDates("roll")

    for date in dates[1:]:
        strategy.update(date)
        assert algo(strategy)

    assert strategy["a"].position == 0
    assert strategy["b"].position == 8
    assert strategy.perm["rolled"] == {"a", "b"}


def test_roll_positions_after_date_retries_pending_close_without_reentry():
    dates = pd.date_range("2026-01-01", periods=3)
    strategy = bt.Strategy("roll", children=[bt.Security("a"), bt.Security("b")])
    roll = pd.DataFrame({"date": dates[1], "target": ["b", "c"], "factor": [1.0, 1.0]}, index=["a", "b"])
    strategy.setup(pd.DataFrame(100.0, index=dates, columns=["a", "b", "c"]), roll=roll)
    strategy.update(dates[0])
    strategy.transact(2, "a")
    algo = algos.RollPositionsAfterDates("roll")
    strategy.update(dates[1])
    algo(strategy)
    strategy.update(dates[2])

    def reject_close(quantity, price):
        raise ValueError("fee unavailable")

    strategy.set_commissions(reject_close)
    with pytest.raises(ValueError, match="fee unavailable"):
        algo(strategy)
    assert strategy["b"].position == 2
    assert strategy.perm["rolled"] == {"a", "b"}

    calls = []

    def reenter_once(quantity, price):
        calls.append(quantity)
        if len(calls) == 1:
            algo(strategy)
        return 0.0

    strategy.set_commissions(reenter_once)
    assert algo(strategy)
    assert calls == [-2.0, 2.0]
    assert strategy["b"].position == 0
    assert strategy["c"].position == 2


def test_roll_positions_after_date_keeps_pending_roll_in_its_schedule():
    dates = pd.date_range("2026-01-01", periods=3)
    strategy = bt.Strategy("roll", children=[bt.Security("a"), bt.Security("b")])
    primary = pd.DataFrame({"date": dates[1], "target": ["b", "c"], "factor": [1.0, 1.0]}, index=["a", "b"])
    secondary = pd.DataFrame({"date": dates[1], "target": ["d"], "factor": [1.0]}, index=["b"])
    prices = pd.DataFrame(100.0, index=dates, columns=["a", "b", "c", "d"])
    strategy.setup(prices, primary=primary, secondary=secondary)
    strategy.update(dates[0])
    strategy.transact(2, "a")
    algo = algos.RollPositionsAfterDates("primary")
    strategy.update(dates[1])
    algo(strategy)
    strategy.update(dates[2])

    assert algos.RollPositionsAfterDates("secondary")(strategy)
    assert strategy["b"].position == 2
    assert "d" not in strategy.children
    assert algo(strategy)
    assert strategy["b"].position == 0
    assert strategy["c"].position == 2


@pytest.fixture(params=[(bt.Strategy, bt.Security), (bt.FixedIncomeStrategy, bt.FixedIncomeSecurity)], ids=["equity", "fixed-income"])
def roll_strategy(request):
    strategy_type, security_type = request.param
    dates = pd.date_range("2026-01-01", periods=2)
    strategy = strategy_type("roll", children=[security_type("old_a"), security_type("old_b"), security_type("new", lazy_add=True)])
    roll = pd.DataFrame({"date": dates[0], "target": "new", "factor": 0.5}, index=["old_a", "old_b"])
    strategy.setup(pd.DataFrame(100.0, index=dates, columns=["old_a", "old_b", "new"]), roll=roll)
    strategy.adjust(1000.0)
    strategy.update(dates[0])
    strategy.transact(2.0, "old_a")
    strategy.transact(2.0, "old_b")
    strategy.update(dates[0])
    return strategy


@pytest.mark.parametrize("failed_source", ["old_a", "old_b"])
@pytest.mark.parametrize("rejection", ["exception", "nonfinite"])
def test_roll_positions_after_date_clears_rejected_source(roll_strategy, failed_source, rejection):
    strategy = roll_strategy
    algo = algos.RollPositionsAfterDates("roll")
    calls = []
    error = ValueError("fee unavailable")
    failed_history = strategy[failed_source].data.copy(deep=True)

    def commission(quantity, price):
        calls.append((quantity, price))
        if len(calls) == (1 if failed_source == "old_a" else 2):
            if rejection == "exception":
                raise error
            return np.nan
        return 0.0

    strategy.set_commissions(commission)
    with pytest.raises(ValueError) as raised:
        algo(strategy)
    if rejection == "exception":
        assert raised.value is error
    else:
        assert "Transaction outlay and costs must be finite" in str(raised.value)

    completed = set() if failed_source == "old_a" else {"old_a"}
    assert strategy.perm["rolled"] == completed
    assert strategy[failed_source].position == 2.0
    assert strategy.capital == (600.0 if failed_source == "old_a" else 800.0)
    assert "new" not in strategy.children
    pd.testing.assert_frame_equal(strategy[failed_source].data, failed_history)
    strategy.temp["selected"] = ["old_a", "old_b"]
    algos.SelectActive()(strategy)
    assert strategy.temp["selected"] == (["old_a", "old_b"] if failed_source == "old_a" else ["old_b"])

    if failed_source == "old_a":
        # With no earlier sale to recover, the next bar can execute the full roll.
        strategy.set_commissions(lambda quantity, price: 0.0)
        strategy.update(strategy.data.index[1])
        algo(strategy)
        assert strategy["old_a"].position == strategy["old_b"].position == 0.0
        assert strategy["new"].position == 2.0
        assert strategy.capital == 800.0  # 600 + two sales of 200 - purchase of 200.
        assert strategy.value == 1000.0
        assert strategy.perm["rolled"] == {"old_a", "old_b"}


def test_roll_positions_after_date_preserves_recursive_callback(roll_strategy):
    strategy = roll_strategy
    strategy.get_data("roll").loc["old_b", "date"] = strategy.data.index[1]
    algo = algos.RollPositionsAfterDates("roll")
    calls = []

    def commission(quantity, price):
        calls.append((quantity, price, frozenset(strategy.perm["rolled"])))
        if len(calls) == 1:
            algo(strategy)
        return 0.0

    strategy.set_commissions(commission)
    algo(strategy)
    assert calls == [(-2.0, 100.0, {"old_a"}), (1.0, 100.0, {"old_a"})]
    assert strategy["old_a"].position == 0.0
    assert strategy["old_b"].position == 2.0
    assert strategy["new"].position == 1.0
    assert strategy.capital == 700.0
    assert strategy.perm["rolled"] == {"old_a"}


def test_roll_positions_after_date_preserves_completed_recursive_marker(roll_strategy):
    strategy = roll_strategy
    strategy.get_data("roll").loc["old_b", "target"] = "old_b"
    algo = algos.RollPositionsAfterDates("roll")
    calls = []
    error = ValueError("later close rejected")

    def commission(quantity, price):
        calls.append((quantity, price))
        if len(calls) == 4:
            raise error
        if len(calls) == 1:
            algo(strategy)
        return 0.0

    strategy.set_commissions(commission)
    with pytest.raises(ValueError) as raised:
        algo(strategy)
    assert raised.value is error
    # The nested roll already closed and reopened old_b before its outer close failed.
    assert calls == [(-2.0, 100.0), (-2.0, 100.0), (1.0, 100.0), (-1.0, 100.0)]
    assert strategy["old_a"].position == 0.0
    assert strategy["old_b"].position == 1.0
    assert strategy.capital == 900.0
    assert strategy.perm["rolled"] == {"old_a", "old_b"}
    assert "new" not in strategy.children


@pytest.mark.parametrize(("initial_position", "closed_quantity"), [(2.0, 2.0), (2.0, 1.0), (0.0, 0.0)], ids=["completed", "partial", "initially-empty"])
def test_roll_positions_after_date_preserves_markers_after_custom_close(roll_strategy, monkeypatch, initial_position, closed_quantity):
    strategy = roll_strategy
    if initial_position == 0.0:
        strategy.close("old_a", update=False)
    error = ValueError("custom close failed")

    def close(name, update=True):
        strategy[name].transact(-closed_quantity, update=update)
        raise error

    monkeypatch.setattr(strategy, "close", close)
    with pytest.raises(ValueError) as raised:
        algos.RollPositionsAfterDates("roll")(strategy)
    assert raised.value is error
    remaining = initial_position - closed_quantity
    assert strategy["old_a"].position == remaining
    assert strategy.capital == 800.0 - 100.0 * remaining
    assert strategy.perm["rolled"] == {"old_a"}
    assert "new" not in strategy.children


@pytest.mark.parametrize(
    ("factor", "position", "expected"),
    [
        (np.float16(0.25), 100_000, 25_000),
        (np.float16(0.25), 2049, 512.25),
        (np.float32(0.25), 2**24 + 1, 4_194_304.25),
    ],
)
@pytest.mark.parametrize("zero_dimensional", [False, True])
def test_roll_positions_after_date_preserves_boxed_factor_products(factor, position, expected, zero_dimensional):
    dates = pd.date_range("2024-01-01", periods=3)
    prices = pd.DataFrame({"old": 1.0, "new": [1.0, 1.0, 1.25]}, index=dates)
    # An object column retains the NumPy scalar. Narrowing the position first
    # would overflow in the first case and round away one unit in the others.
    if zero_dimensional:
        factor = np.array(factor)
    roll = pd.DataFrame(
        {"date": [dates[1]], "target": ["new"], "factor": np.array([factor], dtype=object)},
        index=["old"],
    )
    strategy = bt.Strategy("s", children=[bt.Security("old"), bt.Security("new")])
    strategy.setup(prices, roll=roll)
    capital = 5 * position
    strategy.adjust(capital)
    strategy.update(dates[0])
    strategy.transact(position, "old")
    strategy.update(dates[1])

    assert algos.RollPositionsAfterDates("roll")(strategy)
    assert strategy["old"].position == 0
    assert strategy["new"].position == expected
    assert strategy.capital == capital - expected
    assert strategy.perm["rolled"] == {"old"}
    strategy.update(dates[2])
    assert strategy.value == capital + expected * 0.25


@pytest.mark.parametrize(
    ("dtype", "shares", "expected"),
    [(np.float16, 1001, 1501.5), (np.float32, 2**23 + 1, 12_582_913.5)],
)
@pytest.mark.parametrize("boxed", [False, True])
def test_roll_positions_after_date_preserves_split_position_products(dtype, shares, expected, boxed):
    dates = pd.date_range("2024-01-01", periods=3)
    prices = pd.DataFrame({"old": [2.0, 1.0, 1.0], "new": [1.0, 1.0, 1.25]}, index=dates)
    # The split doubles the holding exactly. Its narrow dtype can still round
    # away half a unit on the roll, even with an ordinary Python factor.
    splits = pd.DataFrame({"old": [2.0]}, index=dates[1:2], dtype=dtype)
    factor = dtype(0.75) if boxed else 0.75
    roll = pd.DataFrame(
        {"date": [dates[1]], "target": ["new"], "factor": np.array([factor], dtype=object)},
        index=["old"],
    )
    transfer = algos.RollPositionsAfterDates("roll")
    strategy = bt.Strategy(
        "s", [algos.CorporateActions(pd.DataFrame(), splits), transfer], children=[bt.Security("old"), bt.Security("new")]
    )
    strategy.setup(prices, roll=roll)
    capital = 5 * shares
    strategy.adjust(capital)
    strategy.update(dates[0])
    strategy.transact(shares, "old")
    strategy.update(dates[1])
    assert strategy["old"].position == 2 * shares

    assert transfer(strategy)
    assert strategy["old"].position == 0
    assert strategy["new"].position == expected
    assert strategy.capital == capital - expected
    assert strategy.perm["rolled"] == {"old"}
    strategy.update(dates[2])
    assert strategy.value == capital + expected * 0.25


def test_roll_positions_after_date_aggregates_finite_factors():
    dates = pd.date_range("2010-01-01", periods=2)
    data = pd.DataFrame(100.0, index=dates, columns=["old_a", "old_b", "new"])
    strategy = bt.FixedIncomeStrategy(
        "strategy",
        children=[
            bt.FixedIncomeSecurity("old_a"),
            bt.FixedIncomeSecurity("old_b"),
            bt.FixedIncomeSecurity("new", lazy_add=True),
        ],
    )
    roll = pd.DataFrame(
        {
            "date": [dates[0], dates[0]],
            "target": ["new", "new"],
            "factor": [0.0, -0.5],
        },
        index=["old_a", "old_b"],
    )
    strategy.setup(data, roll=roll)
    strategy.update(dates[0])
    strategy.transact(10, "old_a")
    strategy.transact(20, "old_b")

    assert algos.RollPositionsAfterDates("roll")(strategy)

    # Both due rows roll atomically into the same lazily-created target.
    assert strategy["old_a"].position == 0
    assert strategy["old_b"].position == 0
    assert strategy["new"].position == -10
    assert strategy.perm["rolled"] == {"old_a", "old_b"}


@pytest.mark.parametrize(
    ("invalid_factor", "old_b_position", "new_position"),
    [
        pytest.param(np.nan, 20, 0, id="nan"),
        pytest.param(np.inf, 20, 0, id="positive-infinity"),
        pytest.param(-np.inf, 20, 0, id="negative-infinity"),
        pytest.param(pd.NA, 20, 0, id="missing"),
        pytest.param(np.finfo(float).max, 20, 0, id="non-finite-result"),
        pytest.param(1e308, 1, 1e308, id="destination-overflow"),
        pytest.param(1e308, -1, -1e308, id="destination-negative-overflow"),
    ],
)
def test_roll_positions_after_date_rejects_non_finite_rolls(invalid_factor, old_b_position, new_position):
    dates = pd.date_range("2010-01-01", periods=2)
    data = pd.DataFrame(100.0, index=dates, columns=["old_a", "old_b", "new"])
    if new_position:
        data["new"] = 0.0
    strategy = bt.FixedIncomeStrategy(
        "strategy",
        children=[
            bt.FixedIncomeSecurity("old_a"),
            bt.FixedIncomeSecurity("old_b"),
            bt.FixedIncomeSecurity("new", lazy_add=True),
        ],
    )
    roll = pd.DataFrame(
        {
            "date": [dates[0], dates[0]],
            "target": ["new", "new"],
            "factor": [0.5, invalid_factor],
        },
        index=["old_a", "old_b"],
    )
    strategy.setup(data, roll=roll)
    strategy.update(dates[0])
    strategy.transact(10, "old_a")
    strategy.transact(old_b_position, "old_b")
    if new_position:
        strategy.transact(new_position, "new")

    # A later invalid row must leave the entire due roll set untouched.
    before_children = tuple(strategy.children)
    before_lazy_children = tuple(strategy._lazy_children)
    before_positions = {name: strategy[name].position for name in before_children}
    before_capital = strategy.capital
    before_value = strategy.value
    before_perm = strategy.perm.copy()
    before_histories = {
        name: (strategy[name].positions.copy(), strategy[name].outlays.copy())
        for name in before_children
    }

    with pytest.raises(ValueError, match="finite"):
        algos.RollPositionsAfterDates("roll")(strategy)

    assert tuple(strategy.children) == before_children
    assert tuple(strategy._lazy_children) == before_lazy_children
    assert {name: strategy[name].position for name in before_children} == before_positions
    assert strategy.capital == before_capital
    assert strategy.value == before_value
    assert strategy.perm == before_perm
    for name, (positions, outlays) in before_histories.items():
        pd.testing.assert_series_equal(strategy[name].positions, positions)
        pd.testing.assert_series_equal(strategy[name].outlays, outlays)


@pytest.mark.parametrize("destination_due", [False, True])
def test_roll_positions_after_date_allows_finite_destination_positions(destination_due):
    dates = pd.date_range("2010-01-01", periods=2)
    strategy = bt.FixedIncomeStrategy("strategy", children=[bt.FixedIncomeSecurity("old"), bt.FixedIncomeSecurity("new")])
    roll = pd.DataFrame({"date": [dates[0]], "target": ["new"], "factor": [1e308]}, index=["old"])
    if destination_due:
        roll.loc["new"] = [dates[0], "old", 0.0]
    strategy.setup(pd.DataFrame(0.0, index=dates, columns=["old", "new"]), roll=roll)
    strategy.update(dates[0])
    strategy.transact(1.0, "old")
    strategy.transact(1e308 if destination_due else -1e308, "new")

    # A destination can offset the transfer or be closed before receiving it.
    assert algos.RollPositionsAfterDates("roll")(strategy)

    assert strategy["old"].position == 0
    assert strategy["new"].position == (1e308 if destination_due else 0.0)
    assert strategy.value == 0
    assert strategy.perm["rolled"] == ({"old", "new"} if destination_due else {"old"})


def test_replay_transactions():
    c1 = bt.Security("c1")
    c2 = bt.Security("c2")
    s = bt.Strategy("s", children=[c1, c2])
    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2", "c3"], data=100)
    c1 = s["c1"]
    c2 = s["c2"]

    transactions = pd.DataFrame(
        [
            (pd.Timestamp("2009-12-01 00"), "c1", 100, 99.5),
            (pd.Timestamp("2010-01-01 10"), "c1", -100, 101),
            (pd.Timestamp("2010-01-02 00"), "c2", 50, 103),
        ],
        columns=["Date", "Security", "quantity", "price"],
    )
    transactions = transactions.set_index(["Date", "Security"])

    algo = algos.ReplayTransactions("transactions")
    s.setup(
        data, bidoffer={}, transactions=transactions
    )  # Pass bidoffer so it will track bidoffer paid
    s.adjust(1000)
    s.update(dts[0])
    algo(s)
    assert c1.position == 100
    assert c2.position == 0
    assert c1.bidoffer_paid == -50

    s.update(dts[1])
    algo(s)
    assert c1.position == 0
    assert c2.position == 50
    assert c1.bidoffer_paid == -100
    assert c2.bidoffer_paid == 150


def test_replay_transactions_consistency():
    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2", "c3"], data=100)

    transactions = pd.DataFrame(
        [
            (pd.Timestamp("2010-01-01 00"), "c1", -100.0, 101.0),
            (pd.Timestamp("2010-01-02 00"), "c2", 50.0, 103.0),
        ],
        columns=["Date", "Security", "quantity", "price"],
    )
    transactions = transactions.set_index(["Date", "Security"])

    algo = algos.ReplayTransactions("transactions")
    # Exercise the public Backtest path without predeclaring blotter securities.
    strategy = bt.Strategy("strategy", algos=[algo])
    backtest = bt.backtest.Backtest(
        strategy,
        data,
        name="Test",
        additional_data={"bidoffer": {}, "transactions": transactions},
    )
    out = bt.run(backtest)
    t1 = transactions.sort_index(axis=1)
    t2 = out.get_transactions().sort_index(axis=1)
    assert t1.equals(t2)


def _transactions_from_before_the_data(dates, prior_price, prior_quantity=10.0):
    return pd.DataFrame(
        {"quantity": [prior_quantity, 1.0, 2.0], "price": pd.array([prior_price, 100.0, 100.0], dtype=object)},
        index=pd.MultiIndex.from_arrays([[dates[0] - pd.Timedelta(days=31), *dates[:2]], ["a"] * 3], names=["Date", "Security"]),
    )


@pytest.mark.parametrize("timezone", [None, "Asia/Tokyo"])
@pytest.mark.parametrize(
    ("options", "positions", "value"),
    [
        ({}, [1.0, 3.0, 3.0], 2000.0),
        # The prior position of 10 cost 900 and is worth 1000 on the first bar.
        ({"include_prior": True}, [11.0, 13.0, 13.0], 2100.0),
    ],
)
def test_backtest_replays_prior_transactions_on_request(timezone, options, positions, value):
    dates = pd.date_range("2024-01-01", periods=3, tz=timezone)
    data = pd.DataFrame({"a": 100.0}, index=dates)
    fills = _transactions_from_before_the_data(dates, 90.0)
    strategy = bt.Strategy("s", [algos.ReplayTransactions("fills", **options)])
    backtest = bt.Backtest(strategy, data, initial_capital=2000.0, additional_data={"bidoffer": {}, "fills": fills})
    backtest.run()

    assert backtest.strategy.positions.loc[dates, "a"].tolist() == positions
    assert backtest.strategy.values.loc[dates].tolist() == [value] * 3


def test_replaying_prior_transactions_requires_their_prices():
    dates = pd.date_range("2024-01-01", periods=3)
    data = pd.DataFrame({"a": 100.0}, index=dates)
    fills = _transactions_from_before_the_data(dates, None)
    strategy = bt.Strategy("s", [algos.ReplayTransactions("fills", include_prior=True)])
    backtest = bt.Backtest(strategy, data, additional_data={"bidoffer": {}, "fills": fills})

    with pytest.raises(ValueError, match="before the first bar need a price"):
        backtest.run()


def test_replaying_prior_transactions_ignores_an_unused_price():
    dates = pd.date_range("2024-01-01", periods=3)
    data = pd.DataFrame({"a": 100.0}, index=dates)
    fills = _transactions_from_before_the_data(dates, None, prior_quantity=0.0)
    strategy = bt.Strategy("s", [algos.ReplayTransactions("fills", include_prior=True)])
    backtest = bt.Backtest(strategy, data, additional_data={"bidoffer": {}, "fills": fills})
    backtest.run()

    assert backtest.strategy.positions.loc[dates, "a"].tolist() == [1.0, 3.0, 3.0]


def test_replay_transactions_restored_without_include_prior():
    dates = pd.date_range("2024-01-01", periods=3)
    data = pd.DataFrame({"a": 100.0}, index=dates)
    fills = _transactions_from_before_the_data(dates, 90.0)
    algo = algos.ReplayTransactions("fills")
    # Instances pickled before the argument existed do not have the attribute.
    del algo.include_prior
    backtest = bt.Backtest(bt.Strategy("s", [algo]), data, additional_data={"bidoffer": {}, "fills": fills})
    backtest.run()

    assert backtest.strategy.positions.loc[dates, "a"].tolist() == [1.0, 3.0, 3.0]


def test_backtest_does_not_send_prior_rfqs_to_the_model():
    dates = pd.date_range("2024-01-01", periods=3)
    data = pd.DataFrame({"a": 100.0}, index=dates)
    rfqs = _transactions_from_before_the_data(dates, 90.0)
    received = []

    def model(rfqs, target):
        received.extend(rfqs.index.get_level_values("Date"))
        return rfqs

    strategy = bt.Strategy("s", [algos.SimulateRFQTransactions("rfqs", model)])
    bt.Backtest(strategy, data, additional_data={"bidoffer": {}, "rfqs": rfqs}).run()

    assert received == list(dates[:2])


def test_replay_exported_transaction_prices_with_multiplier():
    dates = pd.date_range("2024-01-02", periods=3)
    data = pd.DataFrame({"asset": 100.0}, index=dates)
    fills = pd.DataFrame(
        {"quantity": [2.0, -1.0], "price": [101.0, 99.0]},
        index=pd.MultiIndex.from_tuples([(dates[0], "asset"), (dates[1], "asset")], names=["Date", "Security"]),
    )

    def run(transactions):
        strategy = bt.Strategy("strategy", [algos.ReplayTransactions("fills")], children=[bt.Security("asset", multiplier=10)])
        return bt.run(bt.Backtest(strategy, data, initial_capital=10000, additional_data={"bidoffer": {}, "fills": transactions}))

    original = run(fills)
    exported = original.get_transactions()
    pd.testing.assert_frame_equal(exported, fills[["price", "quantity"]])
    replayed = run(exported)
    for result in [original, replayed]:
        strategy = result.backtest_list[0].strategy
        # 2 * 101 * 10 paid, then 1 * 99 * 10 received; one unit remains marked at 100.
        assert strategy.capital == pytest.approx(8970)
        assert strategy.value == pytest.approx(9970)
        assert strategy["asset"].position == 1


@pytest.mark.parametrize("algo_name", ["replay", "rfq"])
@pytest.mark.parametrize(
    ("timezone", "numpy_clock"),
    [(None, False), (None, True), ("UTC", False), ("America/New_York", False), ("Asia/Tokyo", False)],
    ids=["naive", "numpy-clock", "utc", "new-york", "tokyo"],
)
def test_replayed_transactions_timezone_windows(algo_name, timezone, numpy_clock):
    # New York crosses DST here; elapsed-day arithmetic is not the interval oracle.
    dates = pd.date_range("2024-03-09", periods=3, tz=timezone)
    data = pd.DataFrame({"a": 100.0}, index=dates)
    transactions = pd.DataFrame(
        [
            (dates[2] + pd.Timedelta(minutes=1), "a", 19.0, 100.0),
            (dates[0], "a", 2.0, 100.0),
            (dates[1], "a", 11.0, 100.0),
            (dates[0] - pd.Timedelta(minutes=1), "a", 1.0, 100.0),
            (dates[0] + pd.Timedelta(minutes=1), "a", 7.0, 100.0),
            (dates[1] + pd.Timedelta(minutes=1), "a", 13.0, 100.0),
            (dates[2], "a", 17.0, 100.0),
        ],
        columns=["Date", "Security", "quantity", "price"],
    ).set_index(["Date", "Security"])
    original = transactions.copy(deep=True)
    calls = []

    def model(rfqs, target):
        calls.append(rfqs.copy(deep=True))
        return rfqs.copy()

    algo = algos.ReplayTransactions("orders") if algo_name == "replay" else algos.SimulateRFQTransactions("orders", model)
    strategy = bt.Strategy("s", children=[bt.Security("a")])
    strategy.setup(data, bidoffer={}, orders=transactions)
    strategy.adjust(1000.0)

    # Literal due rows protect row order and (previous, current] endpoints independently
    # of the production mask: first 2+1, then 11+7, then 13+17; the future 19 stays out.
    for i, (date, position, due_rows) in enumerate(zip(dates, [3.0, 21.0, 51.0], [[1, 3], [2, 4], [5, 6]])):
        strategy.update(date.to_datetime64() if numpy_clock else date)
        assert algo(strategy)
        assert strategy["a"].position == position
        assert strategy.capital == 1000.0 - 100.0 * position
        assert strategy.value == 1000.0
        if algo_name == "rfq":
            assert len(calls) == i + 1
            pd.testing.assert_frame_equal(calls[-1], transactions.iloc[due_rows])
    pd.testing.assert_frame_equal(transactions, original)


@pytest.mark.parametrize("algo_name", ["replay", "rfq"])
@pytest.mark.parametrize("timezone", [None, "UTC", "Asia/Tokyo"])
def test_replayed_transactions_preserve_minimum_boundary(algo_name, timezone):
    date = pd.Timestamp("2024-01-01", tz=timezone)
    minimum = pd.Timestamp.min if timezone is None else pd.Timestamp.min.tz_localize("UTC").tz_convert(timezone)
    transactions = pd.DataFrame(
        [(minimum, "ignored", 99.0, 100.0), (minimum + pd.Timedelta(1, "ns"), "a", 1.0, 100.0), (date, "a", 2.0, 100.0)],
        columns=["Date", "Security", "quantity", "price"],
    ).set_index(["Date", "Security"])
    calls = []

    def model(rfqs, target):
        calls.append(rfqs.copy(deep=True))
        return rfqs.copy()

    algo = algos.ReplayTransactions("orders") if algo_name == "replay" else algos.SimulateRFQTransactions("orders", model)
    strategy = bt.Strategy("s", children=[bt.Security("a")])
    strategy.setup(pd.DataFrame({"a": [100.0]}, index=[date]), bidoffer={}, orders=transactions)
    strategy.adjust(1000.0)
    strategy.update(date)

    # The existing floor is exclusive: even an invalid security at that boundary is
    # outside the batch, while the next representable instant and current date trade.
    assert algo(strategy)
    assert strategy["a"].position == 3.0
    assert strategy.capital == 700.0
    assert strategy.value == 1000.0
    if algo_name == "rfq":
        assert len(calls) == 1
        pd.testing.assert_frame_equal(calls[0], transactions.iloc[[1, 2]])


@pytest.mark.parametrize("algo_name", ["replay", "rfq"])
def test_replayed_transactions_with_tz_aware_dates(algo_name):
    dates = pd.date_range("2024-01-01", periods=3, tz="America/New_York")
    data = pd.DataFrame({"a": 100.0}, index=dates)
    transactions = pd.DataFrame(
        [(pd.Timestamp("2024-01-01"), "a", 2.0, 100.0), (pd.Timestamp("2024-01-02 03:00"), "a", 3.0, 100.0)],
        columns=["Date", "Security", "quantity", "price"],
    ).set_index(["Date", "Security"])

    def model(rfqs, target):
        return rfqs.copy()

    algo = algos.ReplayTransactions("orders") if algo_name == "replay" else algos.SimulateRFQTransactions("orders", model)
    strategy = bt.Strategy("s", children=[bt.Security("a")])
    strategy.setup(data, bidoffer={}, orders=transactions)
    strategy.adjust(1000.0)

    # Naive dates are New York times, so 03:00 on Jan 2 falls after that day's bar.
    for date, position in zip(dates, [2.0, 2.0, 5.0]):
        strategy.update(date)
        assert algo(strategy)
        assert strategy["a"].position == position


@pytest.mark.parametrize("algo_name", ["replay", "rfq"])
@pytest.mark.parametrize(
    ("construction", "expected_multiplier"),
    [
        ("absent", 1),
        ("string", 1),
        ("explicit", 1),
        ("lazy-multiplier", 2),
        ("explicit-multiplier", 2),
    ],
)
def test_replayed_transactions_resolve_lazy_securities(
    algo_name, construction, expected_multiplier
):
    date = pd.Timestamp("2010-01-01")
    data = pd.DataFrame({"x": [100.0]}, index=[date])
    transactions = pd.DataFrame(
        [(date, "x", 1.0, 99.0)],
        columns=["Date", "Security", "quantity", "price"],
    ).set_index(["Date", "Security"])

    # Exercise every native construction source, including a property-bearing lazy node.
    if construction == "absent":
        children = None
    elif construction == "string":
        children = ["x"]
    elif construction == "explicit":
        children = [bt.Security("x")]
    elif construction == "lazy-multiplier":
        children = [bt.Security("x", multiplier=2, lazy_add=True)]
    else:
        children = [bt.Security("x", multiplier=2)]

    # Replay and RFQ use separate public transaction-dispatch loops.
    if algo_name == "replay":
        algo = algos.ReplayTransactions("transactions")
        additional_data = {"transactions": transactions}
    else:
        algo = algos.SimulateRFQTransactions(
            "rfqs", lambda rfqs, target: transactions.loc[rfqs.index]
        )
        additional_data = {"rfqs": transactions.drop(columns="price")}

    strategy = bt.Strategy("strategy", children=children)
    strategy.setup(data, bidoffer={}, **additional_data)
    strategy.adjust(1000.0)
    strategy.update(date)

    assert algo(strategy)

    # Derive the portfolio and reconstructed transaction values independently.
    security = strategy["x"]
    assert security.multiplier == expected_multiplier
    assert security.position == 1.0
    assert security.bidoffer_paid == -1.0 * expected_multiplier
    assert strategy.capital == 1000.0 - 99.0 * expected_multiplier
    assert strategy.value == 1000.0 + expected_multiplier
    # The supplied fill stays per unit; only its currency cost scales with multiplier.
    expected_transactions = transactions.copy()
    pd.testing.assert_frame_equal(
        strategy.get_transactions().sort_index(axis=1),
        expected_transactions.sort_index(axis=1),
    )


@pytest.mark.parametrize("algo_name", ["replay", "rfq"])
def test_replayed_transactions_preserve_fixed_income_dispatch(algo_name):
    date = pd.Timestamp("2010-01-01")
    data = pd.DataFrame({"bond": [101.0]}, index=[date])
    transactions = pd.DataFrame(
        [(date, "bond", 5.0, 99.0)],
        columns=["Date", "Security", "quantity", "price"],
    ).set_index(["Date", "Security"])

    if algo_name == "replay":
        algo = algos.ReplayTransactions("transactions")
        additional_data = {"transactions": transactions}
    else:
        algo = algos.SimulateRFQTransactions(
            "rfqs", lambda rfqs, target: transactions.loc[rfqs.index]
        )
        additional_data = {"rfqs": transactions.drop(columns="price")}

    strategy = bt.FixedIncomeStrategy(
        "strategy", children=[bt.FixedIncomeSecurity("bond")]
    )
    strategy.setup(data, bidoffer={}, **additional_data)
    strategy.update(date)

    assert algo(strategy)

    # Fixed-income dispatch keeps quantity-based notional and price P&L semantics.
    assert strategy["bond"].position == 5.0
    assert strategy.notional_value == 5.0
    assert strategy.value == 10.0
    assert strategy.capital == -495.0


@pytest.mark.parametrize("algo_name", ["replay", "rfq"])
def test_replayed_transactions_reject_unknown_securities(algo_name):
    date = pd.Timestamp("2010-01-01")
    data = pd.DataFrame({"x": [100.0]}, index=[date])
    transactions = pd.DataFrame(
        [(date, "missing", 1.0, 99.0)],
        columns=["Date", "Security", "quantity", "price"],
    ).set_index(["Date", "Security"])

    if algo_name == "replay":
        algo = algos.ReplayTransactions("transactions")
        additional_data = {"transactions": transactions}
    else:
        algo = algos.SimulateRFQTransactions(
            "rfqs", lambda rfqs, target: transactions.loc[rfqs.index]
        )
        additional_data = {"rfqs": transactions.drop(columns="price")}

    strategy = bt.Strategy("strategy")
    strategy.setup(data, bidoffer={}, **additional_data)
    strategy.adjust(1000.0)
    strategy.update(date)

    # An undeclared label without market data must fail before creating a child.
    with pytest.raises(KeyError, match="missing"):
        algo(strategy)

    assert "missing" not in strategy.children
    assert strategy.capital == 1000.0
    assert strategy.value == 1000.0


@pytest.mark.parametrize("algo_name", ["replay", "rfq"])
@pytest.mark.parametrize(
    ("security", "quantity", "price", "error", "match"),
    [
        pytest.param("missing", 1.0, 99.0, KeyError, "missing", id="unknown-security"),
        pytest.param("y", 1.0, np.nan, ValueError, "finite", id="nan-price"),
        pytest.param("y", 1.0, np.inf, ValueError, "finite", id="infinite-price"),
        pytest.param("y", 1.0, "bad", ValueError, "numeric", id="nonnumeric-price"),
        pytest.param("y", np.inf, 99.0, ValueError, "finite", id="infinite-quantity"),
        pytest.param("y", "bad", 99.0, ValueError, "numeric", id="nonnumeric-quantity"),
        pytest.param("y", np.complex128(1 + 2j), 99.0, ValueError, "real", id="complex-quantity"),
        pytest.param("y", 1.0, np.complex128(99 + 2j), ValueError, "real", id="complex-price"),
    ],
)
def test_replayed_transactions_preflight_complete_batch(
    algo_name, security, quantity, price, error, match
):
    date = pd.Timestamp("2010-01-01")
    data = pd.DataFrame({"x": [100.0], "y": [100.0]}, index=[date])
    transactions = pd.DataFrame(
        [(date, "x", 1.0, 99.0), (date, security, quantity, price)],
        columns=["Date", "Security", "quantity", "price"],
        dtype=object,
    ).set_index(["Date", "Security"])

    if algo_name == "replay":
        algo = algos.ReplayTransactions("transactions")
        additional_data = {"transactions": transactions}
    else:
        algo = algos.SimulateRFQTransactions(
            "rfqs", lambda rfqs, target: transactions.loc[rfqs.index]
        )
        additional_data = {"rfqs": transactions.drop(columns="price")}

    # Keep the first valid target lazy so any partial dispatch is observable.
    strategy = bt.Strategy(
        "strategy",
        children=[
            bt.Security("x", lazy_add=True),
            bt.Security("y", lazy_add=True),
        ],
    )
    strategy.setup(data, bidoffer={}, **additional_data)
    strategy.adjust(1000.0)
    strategy.update(date)
    original_lazy_child = strategy._lazy_children["x"]

    with pytest.raises(error, match=match):
        algo(strategy)

    assert strategy.children == {}
    assert strategy._lazy_children["x"] is original_lazy_child
    assert set(strategy._lazy_children) == {"x", "y"}
    assert strategy.capital == 1000.0
    assert strategy.value == 1000.0


@pytest.mark.parametrize("algo_name", ["replay", "rfq"])
@pytest.mark.parametrize("input_kind", ["market-price", "decimal-quantity", "decimal-price"])
def test_replayed_transactions_normalize_numeric_inputs(algo_name, input_kind):
    from decimal import Decimal

    date = pd.Timestamp("2010-01-01")
    quantity = Decimal("1") if input_kind == "decimal-quantity" else 1.0
    price = None if input_kind == "market-price" else Decimal("99") if input_kind == "decimal-price" else 99.0
    transactions = pd.DataFrame(
        [(date, "x", 1.0, 99.0), (date, "y", quantity, price)],
        columns=["Date", "Security", "quantity", "price"],
        dtype=object,
    ).set_index(["Date", "Security"])
    if algo_name == "replay":
        algo = algos.ReplayTransactions("transactions")
        additional_data = {"transactions": transactions}
    else:
        algo = algos.SimulateRFQTransactions("rfqs", lambda rfqs, target: transactions)
        additional_data = {"rfqs": transactions.drop(columns="price")}

    strategy = bt.Strategy("strategy")
    strategy.setup(pd.DataFrame(100.0, index=[date], columns=["x", "y"]), bidoffer={}, **additional_data)
    strategy.adjust(1000.0)
    strategy.update(date)

    assert algo(strategy)
    assert strategy["x"].position == 1.0
    assert strategy["y"].position == 1.0
    expected_price = 100.0 if price is None else 99.0
    assert strategy.capital == 1000.0 - 99.0 - expected_price
    assert strategy.value == strategy.capital + 200.0
    assert strategy["x"].bidoffer_paid == -1.0
    assert strategy["y"].bidoffer_paid == expected_price - 100.0


@pytest.mark.parametrize("algo_name", ["replay", "rfq"])
@pytest.mark.parametrize("quantity", [0.0, np.nan], ids=["zero", "nan"])
def test_replayed_transactions_preserve_noop_quantity_with_unused_price(
    algo_name, quantity
):
    date = pd.Timestamp("2010-01-01")
    data = pd.DataFrame({"x": [100.0]}, index=[date])
    transactions = pd.DataFrame(
        [(date, "x", quantity, np.nan)],
        columns=["Date", "Security", "quantity", "price"],
    ).set_index(["Date", "Security"])

    if algo_name == "replay":
        algo = algos.ReplayTransactions("transactions")
        additional_data = {"transactions": transactions}
    else:
        algo = algos.SimulateRFQTransactions(
            "rfqs", lambda rfqs, target: transactions.loc[rfqs.index]
        )
        additional_data = {"rfqs": transactions.drop(columns="price")}

    strategy = bt.Strategy("strategy")
    strategy.setup(data, bidoffer={}, **additional_data)
    strategy.adjust(1000.0)
    strategy.update(date)

    # The transaction owner ignores price when quantity cannot move the position.
    assert algo(strategy)
    assert strategy["x"].position == 0.0
    assert strategy.capital == 1000.0
    assert strategy.value == 1000.0


@pytest.mark.parametrize("algo_name", ["replay", "rfq"])
def test_replayed_transactions_reject_strategy_targets(algo_name):
    date = pd.Timestamp("2010-01-01")
    data = pd.DataFrame({"x": [100.0], "nested": [100.0]}, index=[date])
    transactions = pd.DataFrame(
        [(date, "nested", 1.0, 99.0)],
        columns=["Date", "Security", "quantity", "price"],
    ).set_index(["Date", "Security"])

    if algo_name == "replay":
        algo = algos.ReplayTransactions("transactions")
        additional_data = {"transactions": transactions}
    else:
        algo = algos.SimulateRFQTransactions(
            "rfqs", lambda rfqs, target: transactions.loc[rfqs.index]
        )
        additional_data = {"rfqs": transactions.drop(columns="price")}

    strategy = bt.Strategy("strategy")
    strategy.setup(data, bidoffer={}, **additional_data)
    strategy.adjust(1000.0)
    strategy.update(date)
    strategy.children["nested"] = bt.Strategy("nested")

    with pytest.raises(TypeError, match="not a security"):
        algo(strategy)

    assert strategy.capital == 1000.0
    assert strategy.value == 1000.0


def test_simulate_rfq_transactions():
    c1 = bt.Security("c1")
    c2 = bt.Security("c2")
    s = bt.Strategy("s", children=[c1, c2])
    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2", "c3"], data=100)
    c1 = s["c1"]
    c2 = s["c2"]

    rfqs = pd.DataFrame(
        [
            ("A", pd.Timestamp("2009-12-01 00"), "c1", 100),
            ("B", pd.Timestamp("2010-01-01 10"), "c1", -100),
            ("C", pd.Timestamp("2010-01-01 12"), "c1", 75),
            ("D", pd.Timestamp("2010-01-02 00"), "c2", 50),
        ],
        columns=["id", "Date", "Security", "quantity"],
    )
    rfqs = rfqs.set_index(["Date", "Security"])

    def model(rfqs, target):
        # Dummy model - in practice this model would rely on positions and values in target
        transactions = rfqs[["quantity"]]
        prices = {"A": 99.5, "B": 101, "D": 103}
        transactions["price"] = rfqs.id.apply(lambda x: prices.get(x))
        return transactions.dropna()

    algo = algos.SimulateRFQTransactions("rfqs", model)

    s.setup(
        data, bidoffer={}, rfqs=rfqs
    )  # Pass bidoffer so it will track bidoffer paid
    s.adjust(1000)
    s.update(dts[0])
    algo(s)
    assert c1.position == 100
    assert c2.position == 0
    assert c1.bidoffer_paid == -50

    s.update(dts[1])
    algo(s)
    assert c1.position == 0
    assert c2.position == 50
    assert c1.bidoffer_paid == -100
    assert c2.bidoffer_paid == 150


@pytest.mark.parametrize("lazy", [False, True])
def test_update_risk_narrow_table_reaches_hedge(lazy):
    dates = pd.bdate_range("2024-06-03", periods=3)
    prices = pd.DataFrame(1.0, index=dates.tz_localize("America/New_York"), columns=["a", "h"])
    unit_risk = pd.DataFrame({"a": 0.25, "h": 2.0}, index=dates, dtype="float16")
    before_hedge = []

    def buy(target):
        target.transact(100_000, "a")
        return True

    def record(target):
        before_hedge.append(target.risk["d"])
        return True

    strategy = bt.FixedIncomeStrategy(
        "s",
        [
            algos.RunOnce(),
            buy,
            algos.UpdateRisk("d", history=2),
            record,
            algos.SelectThese(["h"]),
            algos.HedgeRisks(["d"]),
            algos.UpdateRisk("d", history=2),
        ],
        children=[bt.FixedIncomeSecurity("a", lazy_add=lazy), bt.HedgeSecurity("h", lazy_add=lazy)],
    )
    backtest = bt.Backtest(strategy, prices, initial_capital=1_000_000, additional_data={"unit_risk": {"d": unit_risk}}, progress_bar=False)
    with np.errstate(over="raise", invalid="raise"):
        backtest.run()

    # The position exceeds float16's range, but its exposure is 100,000 × 0.25.
    # Each hedge unit offsets 2, so the remaining risk is zero.
    root = backtest.strategy
    assert before_hedge == [25_000]
    assert root["a"].position == 100_000
    assert root["h"].position == -12_500
    for node, expected in [(root["a"], 25_000), (root["h"], -25_000), (root, 0)]:
        assert float(node.risk["d"]) == expected
        assert node.risks.loc[prices.index[0], "d"] == expected


@pytest.mark.parametrize(
    "dtype, unit, quantity, multiplier, expected",
    [
        # The position exceeds float16's range even for a short or a zero unit risk.
        ("float16", 0.25, -100_000, 1, -25_000),
        ("float16", 0.0, 100_000, 1, 0),
        # Only the multiplier takes this exposure beyond float16's range.
        ("float16", 1.0, 1_000, 100, 100_000),
        # The stored value of 0.1 is 0.0999755859375. Rounding the product gives 1.
        ("float16", 0.1, 10, 1, 0.999755859375),
        # A narrow multiplier must not round the widened exposure back to float16.
        ("float16", 0.25, 100_000, np.float16(1), 25_000),
        # Both operands and the first product fit in float32. The final product does not.
        ("float32", 2.0, 1e38, 2, 4e38),
    ],
)
def test_update_risk_narrow_leaf(dtype, unit, quantity, multiplier, expected):
    dates = pd.date_range("2024-01-01", periods=1)
    prices = pd.DataFrame({"a": 1.0}, index=dates)
    root = bt.Strategy("root", children=[bt.Security("a", multiplier=multiplier)])
    root.setup(prices, unit_risk={"d": pd.DataFrame({"a": unit}, index=dates, dtype=dtype)})
    root.adjust(max(1_000_000, 2 * abs(quantity) * float(multiplier)))
    root.update(dates[0])
    root.transact(quantity, "a")

    with np.errstate(over="raise", invalid="raise"):
        assert algos.UpdateRisk("d", history=2)(root)
    assert root["a"].position == quantity
    for node in (root, root["a"]):
        assert float(node.risk["d"]) == pytest.approx(expected, rel=1e-12)
        assert node.risks.loc[dates[0], "d"] == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("initialized", [False, True])
def test_update_risk_narrow_total(nested, initialized):
    dates = pd.date_range("2024-01-01", periods=2)
    prices = pd.DataFrame(1.0, index=dates, columns=["a", "b"])
    unit_risk = pd.DataFrame([0.5, 1.0], index=dates, columns=["a"], dtype="float16")
    unit_risk["b"] = unit_risk["a"]
    children = [bt.Security("a"), bt.Security("b")]
    root = bt.Strategy("root", children=[bt.Strategy("sleeve", children=children)] if nested else children)
    root.setup(prices, unit_risk={"d": unit_risk})
    root.adjust(100_000)
    root.update(dates[0])
    owner = root["sleeve"] if nested else root
    owner.transact(40_000, "a")
    owner.transact(40_000, "b")
    algo = algos.UpdateRisk("d", history=3)
    if initialized:
        assert algo(root)
    root.update(dates[1])

    # Each leaf is representable, but 40,000 + 40,000 exceeds float16.
    # Existing history must survive a wider total.
    with np.errstate(over="raise", invalid="raise"):
        assert algo(root)
    for node, expected in [(owner["a"], 40_000), (owner["b"], 40_000), (owner, 80_000), (root, 80_000)]:
        assert node.risk["d"] == expected
        assert node.risks.loc[dates[1], "d"] == expected
        if initialized:
            assert node.risks.loc[dates[0], "d"] == expected / 2


def test_update_risk_narrow_overflow_before_zero_multiplier():
    dates = pd.date_range("2024-01-01", periods=1)
    root = bt.Strategy("root", children=[bt.Security("a", multiplier=0)])
    prices = pd.DataFrame({"a": 1.0}, index=dates)
    root.setup(prices, unit_risk={"d": pd.DataFrame({"a": 2.0}, index=dates, dtype="float16")})
    root.adjust(1_000)
    root.update(dates[0])
    root.transact(1e308, "a")

    # The first product exceeds even float64. A subsequent zero multiplier
    # must not hide that failure or publish NaN in place of risk.
    with pytest.raises(FloatingPointError, match="overflow"):
        algos.UpdateRisk("d", history=2)(root)
    assert root["a"].position == 1e308
    for node in (root, root["a"]):
        assert not hasattr(node, "risk")
        assert not hasattr(node, "risks")


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("initialized", [False, True])
@pytest.mark.parametrize("failure", ["inf", "-inf", "product", "multiplier", "aggregate"])
def test_update_risk_rejects_infinite_exposure_before_mutation(nested, initialized, failure):
    dates = pd.date_range("2020-01-01", periods=2)
    prices = pd.DataFrame(100.0, index=dates, columns=["first", "last"])
    unit_risk = pd.DataFrame(3.0, index=dates, columns=prices.columns)
    multiplier = 2 if failure == "multiplier" else 1
    children = [bt.Security("first"), bt.Security("last", multiplier=multiplier)]
    sleeve = bt.Strategy("sleeve", children=children)
    root = bt.Strategy("root", children=[sleeve] if nested else children)
    root.setup(prices, unit_risk={"Test": unit_risk, "Other": unit_risk.copy()})
    root.adjust(1000)
    root.update(dates[0])
    target = root["sleeve"] if nested else root
    target.transact(1, "first")
    target.transact(2 if failure == "product" else 1, "last")
    algo = algos.UpdateRisk("Test", history=3)
    if initialized:
        assert algos.UpdateRisk("Other", history=1)(root)
        assert algo(root)
    root.update(dates[1])
    unit_risk.loc[dates[1], "last"] = {
        "inf": np.inf,
        "-inf": -np.inf,
        "product": 1e308,
        "multiplier": 1e308,
        "aggregate": 1e308,
    }[failure]
    if failure == "aggregate":
        unit_risk.loc[dates[1], "first"] = 1e308

    # A later bad leaf or total must not publish even the first valid sibling's risk.
    before = pickle.dumps(root)
    with np.errstate(over="raise"), pytest.raises((ValueError, FloatingPointError)):
        algo(root)
    assert pickle.dumps(root) == before


@pytest.mark.parametrize("dtype, missing", [("float64", np.nan), ("Float64", pd.NA)])
@pytest.mark.parametrize("history", [0, 2])
def test_update_risk_preserves_missing_exposure(dtype, missing, history):
    dates = pd.date_range("2020-01-01", periods=1)
    prices = pd.DataFrame({"asset": [100.0]}, index=dates)
    unit_risk = pd.DataFrame({"asset": pd.Series([missing], index=dates, dtype=dtype)})
    target = bt.Strategy("target", children=[bt.Security("asset")])
    target.setup(prices, unit_risk={"Test": unit_risk})
    target.adjust(1000)
    target.update(dates[0])
    target.transact(2, "asset")

    # Missing risk remains available to the downstream consumer's existing policy.
    assert algos.UpdateRisk("Test", history=history)(target)
    for node in (target, target["asset"]):
        assert pd.isna(node.risk["Test"])
        if history:
            assert pd.isna(node.risks.loc[dates[0], "Test"])
        else:
            assert not hasattr(node, "risks")


def test_update_risk():
    c1 = bt.Security("c1")
    c2 = bt.Security("c2")
    s = bt.Strategy("s", children=[c1, c2])
    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100)
    data.loc[dts[1], "c1"] = 105
    data.loc[dts[1], "c2"] = 95
    c1 = s["c1"]
    c2 = s["c2"]

    algo = algos.UpdateRisk("Test", history=False)

    s.setup(data, unit_risk={"Test": data})
    s.adjust(1000)

    s.update(dts[0])
    assert algo(s)
    assert s.risk["Test"] == 0
    assert c1.risk["Test"] == 0
    assert c2.risk["Test"] == 0

    s.transact(1, "c1")
    s.transact(5, "c2")
    assert algo(s)
    assert s.risk["Test"] == 600
    assert c1.risk["Test"] == 100
    assert c2.risk["Test"] == 500

    s.update(dts[1])
    assert algo(s)
    assert s.risk["Test"] == 105 + 5 * 95
    assert c1.risk["Test"] == 105
    assert c2.risk["Test"] == 5 * 95

    assert not hasattr(s, "risks")
    assert not hasattr(c1, "risks")
    assert not hasattr(c2, "risks")


@pytest.mark.parametrize(
    ("price_tz", "risk_tz"),
    [(None, None), ("America/New_York", None), ("America/New_York", "America/New_York")],
    ids=["naive", "naive-risk", "aware-risk"],
)
def test_update_risk_reads_naive_dates_in_backtest_timezone(price_tz, risk_tz):
    dates = pd.date_range("2024-06-03", periods=3)
    data = pd.DataFrame(100.0, index=dates.tz_localize(price_tz), columns=["a"])
    unit_risk = pd.DataFrame({"a": [2.0, 3.0, 4.0]}, index=dates.tz_localize(risk_tz))
    algo_stack = [algos.SelectAll(), algos.WeighEqually(), algos.Rebalance(), algos.UpdateRisk("DV01", history=1)]
    strategy = bt.Strategy("s", algo_stack, children=["a"])
    backtest = bt.Backtest(strategy, data, initial_capital=1000.0, additional_data={"unit_risk": {"DV01": unit_risk}}, progress_bar=False)
    backtest.run()

    # Ten units at a unit risk of 2, 3 and 4.
    assert backtest.strategy.risks["DV01"].iloc[1:].tolist() == [20.0, 30.0, 40.0]


def test_update_risk_rejects_ambiguous_naive_date():
    dates = pd.date_range("2024-11-03 04:30", periods=3, freq="h", tz="UTC").tz_convert("America/New_York")
    # The second and third bars both read 01:30 in New York.
    unit_risk = pd.DataFrame({"a": [3.0]}, index=[dates[2].tz_localize(None)])
    algo = algos.UpdateRisk("DV01")
    s = bt.Strategy("s", children=[bt.Security("a")])
    s.setup(pd.DataFrame({"a": 100.0}, index=dates), unit_risk={"DV01": unit_risk})
    s.adjust(1000)
    s.update(dates[1])
    s.transact(2, "a")

    with pytest.raises(Exception, match="(?i)ambiguous"):
        algo(s)
    assert not hasattr(s, "risk")

    # An aware date identifies exactly which of the two bars to use.
    unit_risk.index = dates[2:]
    with pytest.raises(KeyError):
        algo(s)
    s.update(dates[2])
    assert algo(s)
    assert s.risk["DV01"] == 6.0


@pytest.mark.parametrize("representation", ["float", "nullable", "duplicate-dates", "duplicate-measures"])
def test_update_risk_preserves_history_assignment(representation):
    dates = pd.date_range("2020-01-01", periods=3, tz="US/Eastern")
    prices = pd.DataFrame(100.0, index=dates, columns=["asset"])
    root = bt.Strategy("root", children=[bt.Security("asset", multiplier=2)])
    root.setup(prices, unit_risk={"delta": prices * 0.03})
    root.adjust(1000)
    root.update(dates[0])
    root.transact(2, "asset")
    root.risk = {"delta": 0.0}
    index = dates[[0, 0, 2]] if representation == "duplicate-dates" else dates
    columns = ["delta", "delta"] if representation == "duplicate-measures" else ["delta"]
    dtype = "Float64" if representation == "nullable" else "float64"
    root.risks = pd.DataFrame(np.nan, index=index, columns=columns, dtype=dtype)
    before = root.risks.copy()

    assert algos.UpdateRisk("delta", history=1)(root)

    # Two units, multiplier two, and unit risk three give twelve. Duplicate
    # labels retain native broadcasting; unobserved rows must stay missing.
    expected = before.copy()
    expected.loc[dates[0], "delta"] = 12.0
    pd.testing.assert_frame_equal(root.risks, expected)
    assert root.risk["delta"] == 12.0
    assert not hasattr(root["asset"], "risks")


@pytest.mark.parametrize("representation", ["custom-frame", "integer", "tuple", "callable"])
def test_update_risk_preserves_history_loc_fallback(monkeypatch, representation):
    class HistoryFrame(pd.DataFrame):
        @property
        def loc(self):
            accesses.append("loc")
            return super().loc

    accesses = []
    measure = {"custom-frame": "delta", "integer": 7, "tuple": ("delta", "duration"), "callable": lambda frame: "delta"}[representation]
    column = "delta" if representation == "callable" else measure
    dates = pd.date_range("2020-01-01", periods=2)
    prices = pd.DataFrame(100.0, index=dates, columns=["asset"])
    root = bt.Strategy("root", children=[bt.Security("asset", multiplier=2)])
    root.setup(prices, unit_risk={measure: prices * 0.03})
    root.adjust(1000)
    root.update(dates[0])
    root.transact(2, "asset")
    root.risk = {measure: 0.0}
    frame_type = HistoryFrame if representation == "custom-frame" else pd.DataFrame
    # A full hierarchical label exercises loc's supported tuple-key dispatch.
    columns = pd.MultiIndex.from_tuples([column]) if representation == "tuple" else pd.Index([column])
    root.risks = frame_type(np.nan, index=dates, columns=columns)

    def forbid_scalar_access(frame):
        raise AssertionError("Nonstandard histories and measures must retain loc dispatch")

    # Callable labels are evaluated by loc, and custom frames own their indexer.
    # Neither may be silently reinterpreted as ordinary scalar publication.
    monkeypatch.setattr(pd.DataFrame, "at", property(forbid_scalar_access))
    assert algos.UpdateRisk(measure, history=1)(root)
    assert root.risk[measure] == 12.0
    assert root.risks.iloc[0, 0] == 12.0
    assert pd.isna(root.risks.iloc[1, 0])
    if representation == "custom-frame":
        assert accesses == ["loc"]


def test_update_risk_history_1():
    c1 = bt.Security("c1")
    c2 = bt.Security("c2")
    s = bt.Strategy("s", children=[c1, c2])
    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100)
    data.loc[dts[1], "c1"] = 105
    data.loc[dts[1], "c2"] = 95
    c1 = s["c1"]
    c2 = s["c2"]

    algo = algos.UpdateRisk("Test", history=1)

    s.setup(data, unit_risk={"Test": data})
    s.adjust(1000)

    s.update(dts[0])
    assert algo(s)
    assert s.risks["Test"].iloc[0] == 0

    s.transact(1, "c1")
    s.transact(5, "c2")
    assert algo(s)
    assert s.risks["Test"].iloc[0] == 600

    s.update(dts[1])
    assert algo(s)
    assert s.risks["Test"].iloc[0] == 600
    assert s.risks["Test"].iloc[1] == 105 + 5 * 95

    assert not hasattr(c1, "risks")
    assert not hasattr(c2, "risks")


def test_update_risk_history_2():
    c1 = bt.Security("c1")
    c2 = bt.Security("c2")
    s = bt.Strategy("s", children=[c1, c2])
    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100)
    data.loc[dts[1], "c1"] = 105
    data.loc[dts[1], "c2"] = 95
    c1 = s["c1"]
    c2 = s["c2"]

    algo = algos.UpdateRisk("Test", history=2)

    s.setup(data, unit_risk={"Test": data})
    s.adjust(1000)

    s.update(dts[0])
    assert algo(s)
    assert s.risks["Test"].iloc[0] == 0
    assert c1.risks["Test"].iloc[0] == 0
    assert c2.risks["Test"].iloc[0] == 0

    s.transact(1, "c1")
    s.transact(5, "c2")
    assert algo(s)
    assert s.risks["Test"].iloc[0] == 600
    assert c1.risks["Test"].iloc[0] == 100
    assert c2.risks["Test"].iloc[0] == 500

    s.update(dts[1])
    assert algo(s)
    assert s.risks["Test"].iloc[0] == 600
    assert c1.risks["Test"].iloc[0] == 100
    assert c2.risks["Test"].iloc[0] == 500
    assert s.risks["Test"].iloc[1] == 105 + 5 * 95
    assert c1.risks["Test"].iloc[1] == 105
    assert c2.risks["Test"].iloc[1] == 5 * 95


@pytest.mark.parametrize("shallow_history", [0, 1, 2])
def test_update_risk_history_is_independent_of_measure_order(shallow_history):
    dts = pd.date_range("2020-01-01", periods=2)
    data = pd.DataFrame({"asset": [100.0, 100.0]}, index=dts)
    unit_risk = {
        "IR01": pd.DataFrame({"asset": [3.0, 4.0]}, index=dts),
        "DV01": pd.DataFrame({"asset": [5.0, 7.0]}, index=dts),
    }

    def run(measures):
        # Exercise history boundaries at root, sleeve, and security depths.
        target = bt.Strategy("root")
        target.setup(data, unit_risk=unit_risk)
        sleeve = bt.Strategy(
            "sleeve",
            children=[bt.Security("asset", multiplier=2)],
            parent=target,
        )
        sleeve.setup_from_parent()
        target.adjust(1000)
        target.update(dts[0])
        sleeve.transact(2, "asset")

        updates = {
            "IR01": algos.UpdateRisk("IR01", history=shallow_history),
            "DV01": algos.UpdateRisk("DV01", history=shallow_history + 1),
        }
        stack = bt.AlgoStack(*(updates[measure] for measure in measures))
        assert stack(target)
        return target

    # Reversing independent measures must not change values or history availability.
    shallow_first = run(("IR01", "DV01"))
    deep_first = run(("DV01", "IR01"))
    shallow_nodes = [
        shallow_first,
        shallow_first["sleeve"],
        shallow_first["sleeve"]["asset"],
    ]
    deep_nodes = [
        deep_first,
        deep_first["sleeve"],
        deep_first["sleeve"]["asset"],
    ]

    for depth, (actual, control) in enumerate(zip(shallow_nodes, deep_nodes)):
        assert actual.risk == control.risk == {"IR01": 12.0, "DV01": 20.0}
        # A history depth tracks nodes whose zero-based depth is below it.
        expected_history = {}
        if depth < shallow_history:
            expected_history["IR01"] = 12.0
        if depth < shallow_history + 1:
            expected_history["DV01"] = 20.0

        if expected_history:
            assert actual.risks.loc[dts[0]].dropna().to_dict() == expected_history
            pd.testing.assert_frame_equal(
                actual.risks.sort_index(axis=1), control.risks.sort_index(axis=1)
            )
        else:
            assert not hasattr(actual, "risks")
            assert not hasattr(control, "risks")


def test_update_risk_history_starts_when_deeper_measure_is_first_tracked():
    dts = pd.date_range("2020-01-01", periods=2)
    data = pd.DataFrame({"asset": [100.0, 100.0]}, index=dts)
    unit_risk = {
        "IR01": pd.DataFrame({"asset": [3.0, 4.0]}, index=dts),
        "DV01": pd.DataFrame({"asset": [5.0, 7.0]}, index=dts),
    }
    target = bt.Strategy("root")
    target.setup(data, unit_risk=unit_risk)
    sleeve = bt.Strategy(
        "sleeve",
        children=[bt.Security("asset", multiplier=2)],
        parent=target,
    )
    sleeve.setup_from_parent()
    target.adjust(1000)
    target.update(dts[0])
    sleeve.transact(2, "asset")
    shallow = algos.UpdateRisk("IR01", history=0)
    deeper = algos.UpdateRisk("DV01", history=3)

    # Establish current-only IR01 before deeper DV01 tracking starts a date later.
    assert shallow(target)
    target.update(dts[1])
    assert shallow(target)
    assert deeper(target)

    # Late history initialization must not fabricate the untracked measure's past.
    for node in (target, target["sleeve"], target["sleeve"]["asset"]):
        assert node.risk == {"IR01": 16.0, "DV01": 28.0}
        assert list(node.risks.columns) == ["DV01"]
        assert pd.isna(node.risks.loc[dts[0], "DV01"])
        assert node.risks.loc[dts[1], "DV01"] == 28.0


@pytest.mark.parametrize("nested", [False, True])
def test_update_risk_history_uses_observation_date(nested):
    dates = pd.date_range("2024-01-01", periods=7, tz="America/New_York")
    prices = pd.DataFrame(100.0, index=dates, columns=["closed", "never", "live"])
    unit_risk = pd.DataFrame(
        {name: np.arange(3.0, 10.0) for name in prices.columns}, index=dates
    )
    children = [bt.Security(name) for name in prices.columns]
    root = bt.Strategy(
        "root", children=[bt.Strategy("sleeve", children=children)] if nested else children
    )
    root.setup(prices, unit_risk={"IR01": unit_risk})
    owner = root["sleeve"] if nested else root
    root.adjust(1000)
    root.update(dates[0])
    owner.transact(2, "closed")
    owner.transact(1, "live")
    update = algos.UpdateRisk("IR01", history=3 if nested else 2)

    for i, date in enumerate(dates[:6]):
        root.update(date)
        if i == 1:
            owner.close("closed")
        # Reading price/position histories would refresh idle clocks and hide the defect.
        clocks = [child.now for child in owner.children.values()]
        assert update(root)
        assert [child.now for child in owner.children.values()] == clocks

    # Quantity times unit risk: two units on day one, then zero after closure.
    expected = {"closed": [6.0, 0, 0, 0, 0, 0], "never": [0.0] * 6, "live": list(range(3, 9))}
    for name, values in expected.items():
        child = owner[name]
        pd.testing.assert_series_equal(
            child.risks["IR01"],
            pd.Series(values + [np.nan], index=dates, name="IR01", dtype=float),
        )
        assert child.risk["IR01"] == values[-1]
    assert owner["closed"].risks["IR01"].mean() == 1.0
    assert owner["closed"].now < dates[5]
    assert owner["never"].now == dates[0]


@pytest.mark.parametrize("initialized", [False, True])
def test_update_risk_idle_history_starts_at_observation_date(initialized):
    dates = pd.date_range("2024-01-01", periods=7)
    prices = pd.DataFrame(100.0, index=dates, columns=["idle"])
    unit_risk = pd.DataFrame(7.0, index=dates, columns=prices.columns)
    root = bt.Strategy("root", children=[bt.Security("idle")])
    root.setup(prices, unit_risk={"IR01": unit_risk, "DV01": unit_risk})
    root.update(dates[0])
    if initialized:
        assert algos.UpdateRisk("IR01", history=0)(root)
    root.update(dates[5])
    idle = root["idle"]
    clock = idle.now
    assert clock < dates[5]

    assert algos.UpdateRisk("DV01", history=2)(root)
    # Tracking starts now; neither unobserved past nor future rows are fabricated.
    expected = pd.Series([np.nan] * 5 + [0.0, np.nan], index=dates, name="DV01")
    for node in (root, idle):
        pd.testing.assert_series_equal(node.risks["DV01"], expected)
        assert node.risk["DV01"] == 0.0
    assert idle.now == clock


def test_hedge_risk():
    c1 = bt.Security("c1")
    c2 = bt.Security("c2")
    c3 = bt.Security("c3")
    s = bt.Strategy("s", children=[c1, c2, c3])
    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2", "c3"], data=100)
    c1 = s["c1"]
    c2 = s["c2"]
    c3 = s["c3"]

    risk1 = pd.DataFrame(index=dts, columns=["c1", "c2", "c3"], data=0)
    risk2 = pd.DataFrame(index=dts, columns=["c1", "c2", "c3"], data=0)
    risk1["c1"] = 1
    risk1["c2"] = 10
    risk2["c1"] = 2
    risk2["c2"] = 5
    risk2["c3"] = 10

    stack = bt.core.AlgoStack(
        algos.UpdateRisk("Risk1"),
        algos.UpdateRisk("Risk2"),
        algos.SelectThese(["c2", "c3"]),
        algos.HedgeRisks(["Risk1", "Risk2"]),
        algos.UpdateRisk("Risk1"),
        algos.UpdateRisk("Risk2"),
    )

    s.setup(data, unit_risk={"Risk1": risk1, "Risk2": risk2})
    s.adjust(1000)

    s.update(dts[0])
    s.transact(100, "c1")
    stack(s)

    # Check that risk is hedged!
    assert s.risk["Risk1"] == 0
    assert s.risk["Risk2"] == pytest.approx(0, 13)
    # Check that positions are nonzero (trivial solution)
    assert c1.position == 100
    assert c2.position == -10
    assert c3.position == pytest.approx(-(100 * 2 - 10 * 5) / 10.0, 13)


@pytest.mark.parametrize(
    ("price_tz", "risk_tz"),
    [(None, None), ("America/New_York", None), ("America/New_York", "America/New_York")],
    ids=["naive", "naive-risk", "aware-risk"],
)
def test_hedge_risk_reads_naive_dates_in_backtest_timezone(price_tz, risk_tz):
    dates = pd.date_range("2024-06-03", periods=3)
    data = pd.DataFrame(100.0, index=dates.tz_localize(price_tz), columns=["hedge"])
    unit_risk = pd.DataFrame({"hedge": [1.0, 2.0, 4.0]}, index=dates.tz_localize(risk_tz))
    strategy = bt.Strategy("strategy", children=["hedge"])
    strategy.setup(data, unit_risk={"DV01": unit_risk})
    strategy.adjust(1000.0)
    strategy.update(data.index[1])
    strategy.risk = {"DV01": 30.0}
    strategy.temp["selected"] = ["hedge"]

    # The second date's unit risk of 2 takes 15 hedge units to offset 30.
    assert algos.HedgeRisks(["DV01"])(strategy)
    assert strategy["hedge"].position == -15.0


def test_hedge_risk_rejects_ambiguous_naive_date():
    dates = pd.date_range("2024-11-03 04:30", periods=3, freq="h", tz="UTC").tz_convert("America/New_York")
    # The second and third bars both read 01:30 in New York.
    unit_risk = pd.DataFrame({"hedge": [2.0]}, index=[dates[2].tz_localize(None)])
    algo = algos.HedgeRisks(["DV01"])
    strategy = bt.Strategy("strategy", children=[bt.Security("hedge")])
    strategy.setup(pd.DataFrame({"hedge": 100.0}, index=dates), unit_risk={"DV01": unit_risk})
    strategy.adjust(1000.0)
    strategy.update(dates[1])
    strategy.risk = {"DV01": 30.0}
    strategy.temp["selected"] = ["hedge"]

    with pytest.raises(Exception, match="(?i)ambiguous"):
        algo(strategy)
    assert strategy["hedge"].position == 0.0

    # An aware date identifies exactly which of the two bars to use.
    unit_risk.index = dates[2:]
    with pytest.raises(KeyError):
        algo(strategy)
    strategy.update(dates[2])
    assert algo(strategy)
    assert strategy["hedge"].position == -15.0


@pytest.mark.parametrize("missing_measure", ["Risk1", "Risk2"])
@pytest.mark.parametrize("present_but_none", [False, True])
def test_hedge_risk_reports_missing_unit_risk(missing_measure, present_but_none):
    dates = pd.date_range("2020-01-01", periods=1)
    prices = pd.DataFrame({"hedge": [100.0]}, index=dates)
    unit_risk = {measure: prices * 0.01 for measure in ("Risk1", "Risk2") if measure != missing_measure}
    if present_but_none:
        unit_risk[missing_measure] = None
    strategy = bt.Strategy("strategy", children=[bt.Security("hedge")])
    strategy.setup(prices, unit_risk=unit_risk)
    strategy.adjust(1000.0)
    strategy.update(dates[0])
    strategy.transact(5.0, "hedge")
    strategy.update(dates[0])
    strategy.risk = {"Risk1": 5.0, "Risk2": 10.0}
    strategy.temp["selected"] = ["hedge"]

    with pytest.raises(ValueError, match=f"unit_risk for {missing_measure} .* on strategy"):
        algos.HedgeRisks(["Risk1", "Risk2"])(strategy)

    assert strategy["hedge"].position == 5.0
    assert strategy.capital == 500.0


@pytest.mark.parametrize(("hedge_unit_risk", "hedge_multiplier"), [(1, 10), (10, 1)])
@pytest.mark.parametrize("lazy_add", [False, True])
def test_hedge_risk_security_multiplier(hedge_unit_risk: int, hedge_multiplier: int, lazy_add: bool):
    source = bt.Security("source")
    hedge = bt.HedgeSecurity("hedge", multiplier=hedge_multiplier, lazy_add=lazy_add)
    strategy = bt.Strategy("strategy", children=[source, hedge])
    dates = pd.date_range("2010-01-01", periods=1)
    prices = pd.DataFrame(100, index=dates, columns=["source", "hedge"])
    unit_risk = pd.DataFrame({"source": [1], "hedge": [hedge_unit_risk]}, index=dates)
    stack = bt.core.AlgoStack(
        algos.UpdateRisk("Risk"),
        algos.SelectThese(["hedge"]),
        algos.HedgeRisks(["Risk"]),
        algos.UpdateRisk("Risk"),
    )

    strategy.setup(prices, unit_risk={"Risk": unit_risk})
    strategy.update(dates[0])
    strategy.transact(100, "source")
    stack(strategy)

    # Equivalent per-contract sensitivities must produce the same hedge and residual.
    assert strategy["hedge"].position == -10
    assert vars(strategy)["risk"]["Risk"] == 0


@pytest.mark.parametrize(
    ("quantity", "throw_nan", "message"),
    [(np.inf, True, "infinite"), (np.inf, False, "infinite"), (-np.inf, True, "infinite"), (-np.inf, False, "infinite"), (np.nan, True, "nan")],
)
@pytest.mark.parametrize("lazy_add", [False, True])
def test_hedge_risk_rejects_invalid_vector_before_trading(quantity, throw_nan, message, lazy_add):
    dates = pd.date_range("2020-01-01", periods=1)
    prices = pd.DataFrame(100.0, index=dates, columns=["first", "last"])
    strategy = bt.Strategy("strategy", children=[bt.Security("first"), bt.HedgeSecurity("last", lazy_add=lazy_add)])
    strategy.setup(prices, unit_risk={"Risk": prices * 0.01})
    strategy.adjust(1000.0)
    strategy.update(dates[0])
    strategy.risk = {"Risk": 10.0}
    strategy.temp["selected"] = ["first", "last"]
    children = strategy.children.copy()
    lazy_children = strategy._lazy_children.copy()
    state = (strategy.capital, strategy["first"].position, strategy.stale, strategy.risk.copy())
    history = strategy.data.copy(deep=True)

    # Isolate validation timing from solver numerics: the first hedge is tradable,
    # but a later invalid result must prevent both fills and lazy-child creation.
    with (
        mock.patch.object(algos.np, "matmul", return_value=np.array([[2.0], [quantity]])),
        mock.patch.object(strategy, "transact", wraps=strategy.transact) as transact,
        pytest.raises(ValueError, match=f"last has {message} hedge notional"),
        np.errstate(all="raise"),
    ):
        algos.HedgeRisks(["Risk"], pseudo=True, throw_nan=throw_nan)(strategy)

    transact.assert_not_called()
    assert strategy.children == children
    assert strategy._lazy_children == lazy_children
    assert (strategy.capital, strategy["first"].position, strategy.stale, strategy.risk) == state
    pd.testing.assert_frame_equal(strategy.data, history)


@pytest.mark.parametrize("target_risk", [1e308, -1e308])
@pytest.mark.parametrize("throw_nan", [False, True])
def test_hedge_risk_rejects_overflow_from_finite_inputs(target_risk, throw_nan):
    dates = pd.date_range("2020-01-01", periods=1)
    prices = pd.DataFrame({"hedge": [100.0]}, index=dates)
    strategy = bt.Strategy("strategy", children=[bt.HedgeSecurity("hedge", lazy_add=True)])
    strategy.setup(prices, unit_risk={"Risk": pd.DataFrame({"hedge": [1e-320]}, index=dates)})
    strategy.adjust(1000.0)
    strategy.update(dates[0])
    strategy.risk = {"Risk": target_risk}
    strategy.temp["selected"] = ["hedge"]

    # Finite risk divided by subnormal unit risk needs roughly 1e628 contracts,
    # beyond float64. Reject the real solver result before even registering a child.
    with pytest.raises(ValueError, match="hedge has infinite hedge notional"), np.errstate(all="raise"):
        algos.HedgeRisks(["Risk"], throw_nan=throw_nan)(strategy)

    assert not strategy.children
    assert list(strategy._lazy_children) == ["hedge"]
    assert strategy.capital == 1000.0
    assert strategy.risk == {"Risk": target_risk}


def test_hedge_risk_preserves_nan_dispatch_when_disabled():
    dates = pd.date_range("2020-01-01", periods=1)
    prices = pd.DataFrame(100.0, index=dates, columns=["skipped", "traded"])
    strategy = bt.Strategy("strategy")
    strategy.setup(prices, unit_risk={"Risk": prices * 0.01})
    strategy.adjust(1000.0)
    strategy.update(dates[0])
    strategy.risk = {"Risk": 10.0}
    strategy.temp["selected"] = ["skipped", "traded"]

    # False-mode NaN still reaches native dispatch (including child creation),
    # while a finite sibling trades in the original selection order.
    with (
        mock.patch.object(algos.np, "matmul", return_value=np.array([[np.nan], [2.0]])),
        mock.patch.object(strategy, "transact", wraps=strategy.transact) as transact,
        np.errstate(all="raise"),
    ):
        assert algos.HedgeRisks(["Risk"], pseudo=True, throw_nan=False)(strategy)

    assert [call.args[1] for call in transact.call_args_list] == ["skipped", "traded"]
    assert strategy["skipped"].position == 0.0
    assert strategy["traded"].position == 2.0
    assert strategy.capital == 800.0


def test_hedge_risk_nan():
    c1 = bt.Security("c1")
    c2 = bt.Security("c2")
    c3 = bt.Security("c3")
    s = bt.Strategy("s", children=[c1, c2, c3])
    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2", "c3"], data=100)
    c1 = s["c1"]
    c2 = s["c2"]
    c3 = s["c3"]

    risk1 = pd.DataFrame(index=dts, columns=["c1", "c2", "c3"], data=0)
    risk2 = pd.DataFrame(index=dts, columns=["c1", "c2", "c3"], data=0)
    risk1["c1"] = 1
    risk1["c2"] = 10
    risk2["c1"] = float("nan")
    risk2["c2"] = 5
    risk2["c3"] = 10

    stack = bt.core.AlgoStack(
        algos.UpdateRisk("Risk1"),
        algos.UpdateRisk("Risk2"),
        algos.SelectThese(["c2", "c3"]),
        algos.HedgeRisks(["Risk1", "Risk2"], throw_nan=False),
    )
    stack_throw = bt.core.AlgoStack(
        algos.UpdateRisk("Risk1"),
        algos.UpdateRisk("Risk2"),
        algos.SelectThese(["c2", "c3"]),
        algos.HedgeRisks(["Risk1", "Risk2"]),
    )

    s.setup(data, unit_risk={"Risk1": risk1, "Risk2": risk2})
    s.adjust(1000)

    s.update(dts[0])
    s.transact(100, "c1")
    assert stack(s)

    did_throw = False
    try:
        stack_throw(s)
    except ValueError:
        did_throw = True
    assert did_throw


def test_hedge_risk_pseudo_under():
    c1 = bt.Security("c1")
    c2 = bt.Security("c2")
    c3 = bt.Security("c3")
    s = bt.Strategy("s", children=[c1, c2, c3])
    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2", "c3"], data=100)
    c1 = s["c1"]
    c2 = s["c2"]
    c3 = s["c3"]

    risk1 = pd.DataFrame(index=dts, columns=["c1", "c2", "c3"], data=0)
    risk2 = pd.DataFrame(index=dts, columns=["c1", "c2", "c3"], data=0)
    risk1["c1"] = 1
    risk1["c2"] = 10
    risk2["c1"] = 2
    risk2["c3"] = 10

    stack = bt.core.AlgoStack(
        algos.UpdateRisk("Risk1"),
        algos.UpdateRisk("Risk2"),
        algos.SelectThese(["c2"]),
        algos.HedgeRisks(["Risk1", "Risk2"], pseudo=True),
        algos.UpdateRisk("Risk1"),
        algos.UpdateRisk("Risk2"),
    )

    s.setup(data, unit_risk={"Risk1": risk1, "Risk2": risk2})
    s.adjust(1000)

    s.update(dts[0])
    s.transact(100, "c1")
    stack(s)

    # Check that risk is hedged!
    assert s.risk["Risk1"] == 0
    assert s.risk["Risk2"] != 0
    # Check that positions are nonzero (trivial solution)
    assert c1.position == 100
    assert c2.position == -10
    assert c3.position == 0


def test_hedge_risk_pseudo_over():
    c1 = bt.Security("c1")
    c2 = bt.Security("c2")
    c3 = bt.Security("c3")
    s = bt.Strategy("s", children=[c1, c2, c3])
    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2", "c3"], data=100)
    c1 = s["c1"]
    c2 = s["c2"]
    c2 = s["c2"]
    c3 = s["c3"]

    risk1 = pd.DataFrame(index=dts, columns=["c1", "c2", "c3"], data=0)
    risk1["c1"] = 1
    risk1["c2"] = 10
    risk1["c3"] = 10  # Same risk as c2

    stack = bt.core.AlgoStack(
        algos.UpdateRisk("Risk1"),
        algos.SelectThese(["c2", "c3"]),
        algos.HedgeRisks(["Risk1"], pseudo=True),
        algos.UpdateRisk("Risk1"),
    )

    s.setup(data, unit_risk={"Risk1": risk1})
    s.adjust(1000)

    s.update(dts[0])
    s.transact(100, "c1")
    stack(s)

    # Check that risk is hedged!
    assert s.risk["Risk1"] == 0
    # Check that positions are nonzero and risk is evenly split between hedge instruments
    assert c1.position == 100
    assert c2.position == -5
    assert c3.position == -5


def test_margin():
    algo = algos.Margin(0.1, 0.66666666667)

    s = bt.Strategy("s", algos=[algos.WeighSpecified(c1=2), algos.Rebalance()])

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1"], data=1)

    yesterday = dts[0] - timedelta(days=1)
    algo._last_date = yesterday

    s.setup(data)
    s.update(dts[0])
    s.adjust(1000)
    s.run()

    algo(s)

    # checked that we charged some margin interest
    fees = np.sum(s.fees)
    assert pytest.approx(0.26, 0.01) == fees

    # check that we've liquidated things to get us back to the maintenance requirement
    assert pytest.approx(1499, 0.001) == sum(child.value for child in s.children.values())

    assert pytest.approx(999.73, 0.001) == s.value


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("requirement", [0.1, 2.0 / 3.0])
def test_margin_interest_reduces_return_without_external_flow(nested, requirement):
    dates = pd.date_range("2024-01-01", periods=2)
    data = pd.DataFrame({"asset": [100.0, 100.0]}, index=dates)
    sleeve = bt.Strategy("sleeve", children=["asset"])
    root = bt.Strategy("root", children=[sleeve]) if nested else sleeve
    root.use_integer_positions(False)
    root.setup(data)
    root.adjust(1000.0)
    root.update(dates[0])
    target = root["sleeve"] if nested else root
    if nested:
        target.allocate(1000.0)
    target.allocate(2000.0, "asset")
    root.update(dates[0])
    margin = algos.Margin(0.1, requirement)
    margin(target)

    root.update(dates[1])
    margin(target)
    root.update(dates[1])

    expected_fee = 1000.0 * (1.1 ** (1.0 / 365.25) - 1.0)
    assert target.fees.loc[dates[1]] == pytest.approx(expected_fee)
    # Liquidation proceeds stay in the target to repay its margin, and interest is never a flow.
    assert target.flows.loc[dates[1]] == 0.0
    assert root.flows.loc[dates[1]] == 0.0
    assert root.value == pytest.approx(1000.0 - expected_fee)
    assert root.price == pytest.approx(100.0 * (1000.0 - expected_fee) / 1000.0)


@pytest.mark.parametrize(
    ("leverage", "requirement"),
    [(1.5, 0.8), (3.0, 0.5)],
)
def test_margin_liquidation_scales_with_leverage(leverage: float, requirement: float):
    algo = algos.Margin(0, requirement)
    s = bt.Strategy("s", algos=[algos.WeighSpecified(c1=leverage), algos.Rebalance()])
    # Fractional positions isolate the liquidation formula from integer rounding.
    s.use_integer_positions(False)
    dts = pd.date_range("2010-01-01", periods=1)
    data = pd.DataFrame(index=dts, columns=["c1"], data=1)
    algo._last_date = dts[0] - timedelta(days=1)

    s.setup(data)
    s.update(dts[0])
    s.adjust(1000)
    s.run()

    equity = s.value
    invested_value = s["c1"].value
    assert invested_value == pytest.approx(equity * leverage)
    assert equity / invested_value < requirement

    algo(s)

    # With no interest or transaction costs, liquidation preserves equity and targets E / R.
    expected_invested_value = equity / requirement
    invested_value = s["c1"].value
    assert s.value == pytest.approx(equity)
    assert invested_value == pytest.approx(expected_invested_value)
    assert s.value / invested_value == pytest.approx(requirement)


@pytest.mark.parametrize("nested", [False, True])
def test_margin_liquidation_keeps_proceeds_in_target(nested):
    dates = pd.date_range("2024-01-01", periods=2)
    data = pd.DataFrame({"asset": [100.0, 75.0]}, index=dates)
    sleeve = bt.Strategy("sleeve", children=["asset"])
    root = bt.Strategy("root", children=[sleeve]) if nested else sleeve
    root.use_integer_positions(False)
    root.setup(data)
    root.adjust(1000.0)
    root.update(dates[0])
    target = root["sleeve"] if nested else root
    if nested:
        target.allocate(1000.0)
    target.allocate(2500.0, "asset")
    root.update(dates[0])
    margin = algos.Margin(0, 0.25)
    margin(target)

    # 25 shares fall to 75: equity of 375 is only 20% of the 1875 held.
    root.update(dates[1])
    margin(target)
    root.update(dates[1])

    # Selling 5 shares repays 375 of the loan, so equity stays 375 against 1500 held.
    assert target["asset"].position == pytest.approx(20.0)
    assert target.capital == pytest.approx(-1125.0)
    assert target.value == pytest.approx(375.0)
    assert root.value == pytest.approx(375.0)


@pytest.mark.parametrize("lower_price", [0.0, 40.0, 50.0])
def test_margin_nonpositive_equity_closes_and_skips_zero_holdings(lower_price):
    dates = pd.date_range("2024-01-01", periods=3)
    data = pd.DataFrame({"a": [100.0, lower_price, 100.0]}, index=dates)
    sleeve = bt.Strategy("sleeve", [algos.RunOnce(), algos.WeighSpecified(a=2.0), algos.Rebalance(), algos.run_always(algos.Margin(0.1, 0.25))], children=["a"])
    root = bt.Strategy("root", [algos.RunOnce(), algos.WeighSpecified(sleeve=0.1), algos.Rebalance()], children=[sleeve])
    backtest = bt.Backtest(root, data, initial_capital=1000.0, integer_positions=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        backtest.run()
    day_rate = 1.1 ** (1.0 / 365.25) - 1.0
    debt_after_sale = 100.0 - 2.0 * lower_price
    fee1 = 100.0 * day_rate
    fee2 = (debt_after_sale + fee1) * day_rate
    assert backtest.strategy["sleeve"]["a"].positions.iloc[-2:].tolist() == [0.0, 0.0]
    assert backtest.strategy["sleeve"].value == pytest.approx(-debt_after_sale - fee1 - fee2)
    assert backtest.strategy.value == pytest.approx(900.0 - debt_after_sale - fee1 - fee2)


def test_margin_accrues_interest_on_debt_without_holdings():
    dates = pd.date_range("2024-01-01", periods=2)
    empty = bt.Strategy("empty")
    empty.setup(pd.DataFrame({"a": 100.0}, index=dates))
    empty.adjust(-100.0)
    empty.update(dates[0])
    margin = algos.Margin(0.1, 0.25)
    assert margin(empty)
    empty.update(dates[1])
    assert margin(empty)
    assert empty.capital == pytest.approx(-100.0 * 1.1 ** (1.0 / 365.25))


def test_corporate_actions():
    dts = pd.date_range("2010-01-01", periods=3)

    data = pd.DataFrame(index=dts, columns=["c1", "c2", "c3"], data=100)
    divs = pd.DataFrame(index=dts, columns=["c1", "c2"], data=0.0)
    divs.loc[dts[1], "c1"] = 2.0
    splits = pd.DataFrame(index=dts, columns=["c1", "c2"], data=1.0)
    splits.loc[dts[2], "c2"] = 10.0

    algo = algos.CorporateActions(divs, splits)

    s = bt.Strategy("s", children=["c1", "c2", "c3"])
    s.setup(data)
    s.adjust(30000)

    s.update(dts[0])
    s.allocate(10000, "c1", update=True)
    s.allocate(10000, "c2", update=True)
    s.allocate(10000, "c3", update=True)

    assert algo(s)
    assert s.capital == 0
    assert s["c1"].position == 100
    assert s["c2"].position == 100
    assert s["c3"].position == 100

    s.update(dts[1])

    assert algo(s)
    assert s.capital == 100 * 2.0
    assert s["c1"].position == 100
    assert s["c2"].position == 100
    assert s["c3"].position == 100

    s.update(dts[2])

    assert algo(s)
    assert s.capital == 100 * 2.0
    assert s["c1"].position == 100
    assert s["c2"].position == 100 * 10.0
    assert s["c3"].position == 100


@pytest.mark.parametrize("mixed_dtypes", [False, True], ids=["float64", "mixed-dtypes"])
@pytest.mark.parametrize(
    ("price_tz", "action_tz"),
    [(None, None), ("America/New_York", None), ("America/New_York", "America/New_York")],
    ids=["naive", "naive-actions", "aware-actions"],
)
def test_corporate_actions_reads_naive_dates_in_backtest_timezone(price_tz, action_tz, mixed_dtypes):
    dates = pd.date_range("2024-06-03", periods=3)
    data = pd.DataFrame({"a": [100.0, 50.0, 50.0]}, index=dates.tz_localize(price_tz))
    # A 2-for-1 split on the second date and a 1.0 dividend per post-split share on the third.
    splits = pd.DataFrame({"a": [1.0, 2.0, 1.0]}, index=dates.tz_localize(action_tz))
    dividends = pd.DataFrame({"a": [0.0, 0.0, 1.0]}, index=dates.tz_localize(action_tz))
    if mixed_dtypes:
        # Mixed column dtypes read each security's action separately.
        splits = splits.astype("float32").assign(other=1.0)
        dividends = dividends.astype("float32").assign(other=0.0)
    strategy = bt.Strategy(
        "s",
        [
            algos.CorporateActions(dividends, splits),
            algos.RunOnce(),
            algos.SelectAll(),
            algos.WeighEqually(),
            algos.Rebalance(),
        ],
    )
    backtest = bt.Backtest(strategy, data, initial_capital=10000.0)
    backtest.run()

    # 100 shares at 100 become 200 at 50, then receive 200 in dividends.
    assert backtest.strategy["a"].positions.tolist() == [0.0, 100.0, 200.0, 200.0]
    assert backtest.strategy.values.tolist() == pytest.approx([10000.0, 10000.0, 10000.0, 10200.0])


@pytest.mark.parametrize("action", ["split", "dividend"])
@pytest.mark.parametrize("python_datetime", [False, True])
def test_corporate_actions_rejects_ambiguous_naive_date(action, python_datetime):
    dates = pd.date_range("2024-11-03 04:30", periods=3, freq="h", tz="UTC").tz_convert("America/New_York")
    # The second and third bars both read 01:30 in New York.
    action_date = dates[2].tz_localize(None)
    values = pd.DataFrame({"a": [2.0]}, index=[action_date])
    splits = values if action == "split" else pd.DataFrame()
    dividends = values if action == "dividend" else pd.DataFrame()
    algo = algos.CorporateActions(dividends, splits)
    strategy = bt.Strategy("s", children=["a"])
    strategy.setup(pd.DataFrame({"a": 100.0}, index=dates))
    strategy.adjust(1000.0)
    strategy.update(dates[0])
    strategy.transact(2.0, "a")
    strategy.update(dates[0])
    strategy.update(dates[1].to_pydatetime() if python_datetime else dates[1])

    with pytest.raises(Exception, match="(?i)ambiguous"):
        algo(strategy)
    assert strategy["a"].position == 2.0
    assert strategy.capital == 800.0

    # An aware action date identifies exactly which of the two bars to use.
    values.index = dates[2:]
    algo = algos.CorporateActions(dividends, splits)
    strategy.update(dates[1])
    assert algo(strategy)
    assert strategy["a"].position == 2.0
    assert strategy.capital == 800.0
    strategy.update(dates[2])
    assert algo(strategy)
    assert strategy["a"].position == (4.0 if action == "split" else 2.0)
    assert strategy.capital == (804.0 if action == "dividend" else 800.0)


@pytest.mark.parametrize(("multiplier", "quantity"), [(1, 1000.0), (100, 10.0), (100, -10.0)])
def test_corporate_actions_dividend_respects_security_multiplier(multiplier, quantity):
    # The unadjusted price falls by the dividend on the ex date, so the dividend must offset
    # the loss whether 1,000 shares are held as 1,000 units or as 10 lots of 100.
    dates = pd.date_range("2024-01-01", periods=2)
    data = pd.DataFrame({"a": [50.0, 48.0]}, index=dates)
    dividends = pd.DataFrame({"a": [0.0, 2.0]}, index=dates)
    splits = pd.DataFrame({"a": 1.0}, index=dates)
    algo = algos.CorporateActions(dividends, splits)
    target = bt.Strategy("target", children=[bt.Security("a", multiplier=multiplier)])
    target.setup(data)
    target.adjust(100_000.0)
    target.update(dates[0])
    target.transact(quantity, "a")
    target.update(dates[0])
    value = target.value
    target.update(dates[1])

    assert algo(target)

    # 2.00 per share on 1,000 shares, received when long and paid when short.
    direction = np.sign(quantity)
    assert target.capital == pytest.approx(100_000.0 - direction * 50_000.0 + direction * 2_000.0)
    assert target.value == pytest.approx(value)


@pytest.mark.parametrize("dtype", ["float16", "float32"])
@pytest.mark.parametrize("quantity", [10_000.0, -10_000.0])
def test_corporate_actions_dividend_multiplier_avoids_narrow_overflow(dtype, quantity):
    dates = pd.date_range("2024-01-01", periods=2)
    target = bt.Strategy("target", children=[bt.Security("a", multiplier=100)])
    target.setup(pd.DataFrame({"a": [50.0, 48.0]}, index=dates))
    target.adjust(100_000_000.0)
    target.update(dates[0])
    target.transact(quantity, "a")
    target.update(dates[0])
    value = target.value
    target.update(dates[1])
    capital = target.capital
    dividends = pd.DataFrame({"a": [0.0, 2.0]}, index=dates, dtype=dtype)
    algo = algos.CorporateActions(dividends, pd.DataFrame())

    # The per-lot payment fits in float16, but scaling it by 100 does not.
    with np.errstate(over="raise", invalid="raise"):
        assert algo(target)

    assert target.capital == pytest.approx(capital + 2.0 * quantity * 100)
    assert target.value == pytest.approx(value)


@pytest.mark.parametrize("action", ["split", "dividend"])
@pytest.mark.parametrize("amount", [np.inf, -np.inf])
@pytest.mark.parametrize("dtype", ["float64", "float32", "Float32"])
@pytest.mark.parametrize("nested", [False, True])
def test_corporate_actions_rejects_nonfinite_before_mutation(action, amount, dtype, nested):
    dates = pd.date_range("2024-01-01", periods=2)
    data = pd.DataFrame({"first": [100.0, 50.0], "bad": [100.0, 100.0]}, index=dates)
    target = bt.Strategy("target", children=[bt.Security("first"), bt.Security("bad")])
    root = bt.Strategy("root", children=[target]) if nested else target
    # Strategy copies supplied children; exercise the installed target.
    target = root["target"] if nested else root
    root.use_integer_positions(False)
    root.setup(data)
    root.adjust(1000.0)
    root.update(dates[0])
    if nested:
        root.allocate(1000.0, "target")
    target["first"].transact(2.0)
    target["bad"].transact(2.0)
    root.update(dates[0])
    root.update(dates[1])
    splits = pd.DataFrame({"first": [2.0], "bad": pd.Series([amount if action == "split" else 1.0], dtype=dtype).values}, index=dates[1:])
    dividends = pd.DataFrame({"first": [1.0], "bad": pd.Series([amount if action == "dividend" else 0.0], dtype=dtype).values}, index=dates[1:])
    algo = algos.CorporateActions(dividends, splits)
    # A later invalid action must not leave the first valid split applied.
    before = pickle.dumps(root)
    with pytest.raises(ValueError, match="Corporate action .* must be finite"):
        algo(target)
    assert pickle.dumps(root) == before


def test_shared_corporate_action_tracks_each_strategy_by_identity():
    class EqualStrategy(bt.Strategy):
        def __eq__(self, other):
            return isinstance(other, EqualStrategy)

    date = pd.Timestamp("2024-06-03")
    prices = pd.DataFrame({"a": [10.0]}, index=[date])
    action = algos.CorporateActions(pd.DataFrame(), pd.DataFrame({"a": [2.0]}, index=[date]))
    targets = [EqualStrategy("first", children=["a"]), EqualStrategy("second", children=["a"])]
    for target in targets:
        target.setup(prices)
        target.adjust(1000)
        target.update(date)
        target.allocate(100.0, "a")
        assert action(target)

    # Returning to the first strategy must not repeat its split.
    assert action(targets[0])
    assert [target["a"].position for target in targets] == [20, 20]


@pytest.mark.parametrize("legacy", [False, True], ids=["current", "legacy"])
def test_corporate_actions_preserves_completed_split_after_pickle(legacy):
    date = pd.Timestamp("2024-06-03")
    target = bt.Strategy("book", children=["a"])
    target.setup(pd.DataFrame({"a": [10.0]}, index=[date]))
    target.adjust(1000)
    target.update(date)
    target.allocate(100.0, "a")
    action = algos.CorporateActions(pd.DataFrame(), pd.DataFrame({"a": [2.0]}, index=[date]))
    assert action(target)

    if legacy:
        # Earlier releases serialized completion as a dictionary keyed by the strategy.
        action._split_dates = {target: date}
    restored_action, restored_target = pickle.loads(pickle.dumps((action, target)))
    assert restored_action(restored_target)
    assert restored_target["a"].position == 20


def test_corporate_actions_reads_each_action_row_once():
    class LocCountingFrame(pd.DataFrame):
        _metadata: ClassVar[list[str]] = ["loc_accesses"]

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.loc_accesses = 0

        @property
        def _constructor(self):
            return LocCountingFrame

        @property
        def loc(self):
            self.loc_accesses += 1
            return super().loc

    date = pd.Timestamp("2024-01-02")
    names = ["long", "short", "flat"]
    data = pd.DataFrame(100.0, index=[date], columns=names)
    dividends = LocCountingFrame([[1.0, 2.0, 4.0]], index=[date], columns=names)
    splits = LocCountingFrame([[2.0, 0.5, 3.0]], index=[date], columns=names)
    algo = algos.CorporateActions(dividends, splits)
    target = bt.Strategy("target", children=[bt.Security(name) for name in names])
    target.setup(data)
    target.update(date)
    target.adjust(100.0, update=False)
    target["long"]._position = 10.0
    target["short"]._position = -5.0

    assert algo(target)

    # Splits precede dividends, so cash uses the adjusted long and short positions.
    assert target["long"].position == pytest.approx(20.0)
    assert target["short"].position == pytest.approx(-2.5)
    assert target["flat"].position == pytest.approx(0.0)
    assert target.capital == pytest.approx(115.0)
    assert target.root.stale
    assert algo.splits.loc_accesses == 1
    assert algo.dividends.loc_accesses == 1


@pytest.mark.parametrize("action", ["split", "dividend"])
@pytest.mark.parametrize("dtype", ["float32", "Float32"])
def test_corporate_actions_preserves_mixed_column_arithmetic(action, dtype):
    date = pd.Timestamp("2024-01-02")
    data = pd.DataFrame({"asset": [1.0]}, index=[date])
    actions = pd.DataFrame(
        {
            "asset": pd.Series([0.1], index=[date], dtype=dtype),
            "unheld": pd.Series([0.25], index=[date], dtype="float64"),
        }
    )
    empty = pd.DataFrame()
    algo = algos.CorporateActions(empty if action == "split" else actions, actions if action == "split" else empty)
    target = bt.Strategy("target", children=[bt.Security("asset")])
    target.setup(data)
    target.adjust(100_000_000.0)
    target.update(date)
    target["asset"].transact(10_000_000.0)
    target.update(date)
    position = target["asset"].position
    capital = target.capital
    # Preserve the existing scalar lookup's dtype and arithmetic exactly.
    expected = float(actions.loc[date, "asset"] * position)

    assert algo(target)

    assert target["asset"].position == (expected if action == "split" else position)
    assert target.capital == (capital if action == "split" else capital + expected)


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("include_zero_dividend_row", [False, True])
def test_corporate_actions_refreshes_stale_split_state_before_rebalance(nested: bool, include_zero_dividend_row: bool):
    dts = pd.date_range("2020-01-01", periods=2)
    data = pd.DataFrame({"c1": [100.0, 50.0], "c2": [100.0, 100.0]}, index=dts)

    # A nested target must invalidate the root rather than a target-local flag.
    if nested:
        root = bt.Strategy("root")
        root.use_integer_positions(False)
        root.setup(data)
        target = bt.Strategy("target", children=["c1", "c2"], parent=root)
        target.setup_from_parent()
    else:
        target = root = bt.Strategy("target", children=["c1", "c2"])
        root.use_integer_positions(False)
        root.setup(data)

    # Establish an exact 50/50 portfolio before the unadjusted split date.
    root.adjust(2000.0)
    root.update(dts[0])
    if nested:
        root.allocate(2000.0, "target")
    target.allocate(1000.0, "c1")
    target.allocate(1000.0, "c2")
    root.update(dts[0])
    root.update(dts[1])

    # A zero dividend row is inert and must not control split invalidation.
    dividend_index = dts[1:] if include_zero_dividend_row else dts[:0]
    dividends = pd.DataFrame(0.0, index=dividend_index, columns=["c1", "c2"])
    splits = pd.DataFrame({"c1": [2.0], "c2": [1.0]}, index=dts[1:])
    stack = bt.AlgoStack(
        algos.CorporateActions(dividends, splits),
        algos.WeighSpecified(c1=0.5, c2=0.5),
        algos.Rebalance(),
    )

    assert stack(target)

    # The split doubles quantity as price halves, so no rebalance trade is needed.
    assert target["c1"].position == pytest.approx(20.0)
    assert target["c2"].position == pytest.approx(10.0)
    assert target["c1"].value == pytest.approx(1000.0)
    assert target["c2"].value == pytest.approx(1000.0)
    assert target["c1"].weight == pytest.approx(0.5)
    assert target["c2"].weight == pytest.approx(0.5)
    assert target["c1"].outlays.loc[dts[1]] == pytest.approx(0.0)
    assert target["c2"].outlays.loc[dts[1]] == pytest.approx(0.0)
    assert target.capital == pytest.approx(0.0)
    assert target.value == pytest.approx(2000.0)
    assert root.value == pytest.approx(2000.0)


def _tax_strategy(prices):
    s = bt.Strategy("s", children=["c1"])
    s.setup(pd.DataFrame({"c1": prices}))
    s.adjust(100000)
    s.update(prices.index[0])
    return s


def _advance(s, date):
    # step through every bar, as a backtest would, so position history is recorded
    date = pd.Timestamp(date)
    for d in s.data.index[(s.data.index > s.now) & (s.data.index <= date)]:
        s.update(d)


def _trade(s, date, quantity):
    _advance(s, date)
    s.transact(quantity, "c1")
    s.update(pd.Timestamp(date))


def test_tax_liabilities_short_term_gain():
    prices = pd.Series(10.0, index=pd.date_range("2020-01-01", "2020-12-31"))
    prices.loc["2020-07-01":] = 15.0
    s = _tax_strategy(prices)
    algo = algos.TaxLiabilities(short_term_rate=0.4, long_term_rate=0.2)

    _trade(s, "2020-01-01", 100)
    _trade(s, "2020-07-01", -100)
    value_before = s.value
    algo(s)
    s.update(pd.Timestamp("2020-07-01"))

    assert s.fees.loc["2020-07-01"] == pytest.approx(200.0)
    assert s.value == pytest.approx(value_before - 200.0)
    row = algo.liabilities.loc["2020-07-01"]
    assert row["short_term_gain"] == pytest.approx(500.0)
    assert row["long_term_gain"] == pytest.approx(0.0)


def test_tax_liabilities_long_term_gain():
    prices = pd.Series(10.0, index=pd.date_range("2020-01-01", "2021-03-31"))
    prices.loc["2021-02-01":] = 15.0
    s = _tax_strategy(prices)
    algo = algos.TaxLiabilities(short_term_rate=0.4, long_term_rate=0.2)

    _trade(s, "2020-01-01", 100)
    _trade(s, "2021-02-01", -100)
    algo(s)
    s.update(pd.Timestamp("2021-02-01"))

    assert s.fees.loc["2021-02-01"] == pytest.approx(100.0)
    row = algo.liabilities.loc["2021-02-01"]
    assert row["long_term_gain"] == pytest.approx(500.0)
    assert row["short_term_gain"] == pytest.approx(0.0)


def test_tax_liabilities_holding_exactly_one_year_is_short_term():
    prices = pd.Series(10.0, index=pd.date_range("2020-01-01", "2021-03-31"))
    prices.loc["2021-01-01":] = 15.0
    s = _tax_strategy(prices)
    algo = algos.TaxLiabilities(short_term_rate=0.4, long_term_rate=0.2)

    _trade(s, "2020-01-01", 100)
    _trade(s, "2021-01-01", -100)
    algo(s)

    assert algo.liabilities.loc["2021-01-01", "short_term_gain"] == pytest.approx(500.0)


def test_tax_liabilities_matches_lots_first_in_first_out():
    prices = pd.Series(10.0, index=pd.date_range("2020-01-01", "2021-03-31"))
    prices.loc["2020-12-01":] = 20.0
    prices.loc["2021-03-01":] = 30.0
    s = _tax_strategy(prices)
    algo = algos.TaxLiabilities(short_term_rate=0.4, long_term_rate=0.2)

    # 10 shares @ 10 held over a year, then 10 shares @ 20 held three months
    _trade(s, "2020-01-01", 10)
    _trade(s, "2020-12-01", 10)
    algo(s)
    assert algo.liabilities["tax"].iloc[-1] == 0.0

    _trade(s, "2021-03-01", -15)
    algo(s)

    row = algo.liabilities.loc["2021-03-01"]
    assert row["long_term_gain"] == pytest.approx(10 * 20.0)
    assert row["short_term_gain"] == pytest.approx(5 * 10.0)
    assert row["tax"] == pytest.approx(200.0 * 0.2 + 50.0 * 0.4)


def test_tax_liabilities_loss_earns_credit():
    prices = pd.Series(10.0, index=pd.date_range("2020-01-01", "2020-12-31"))
    prices.loc["2020-07-01":] = 5.0
    s = _tax_strategy(prices)
    algo = algos.TaxLiabilities(short_term_rate=0.4, long_term_rate=0.2)

    _trade(s, "2020-01-01", 100)
    _trade(s, "2020-07-01", -100)
    value_before = s.value
    algo(s)
    s.update(pd.Timestamp("2020-07-01"))

    row = algo.liabilities.loc["2020-07-01"]
    assert row["short_term_gain"] == pytest.approx(-500.0)
    assert row["deduction"] == pytest.approx(500.0)
    assert row["tax"] == pytest.approx(-200.0)
    assert s.fees.loc["2020-07-01"] == pytest.approx(-200.0)
    assert s.value == pytest.approx(value_before + 200.0)


def test_tax_liabilities_nets_losses_against_other_bucket():
    prices = pd.DataFrame({"c1": 10.0, "c2": 10.0}, index=pd.date_range("2020-01-01", "2021-03-31"))
    prices.loc["2020-07-01":, "c1"] = 30.0
    prices.loc["2021-02-01":, "c1"] = 4.0
    prices.loc["2021-02-01":, "c2"] = 30.0
    s = bt.Strategy("s", children=["c1", "c2"])
    s.setup(prices)
    s.adjust(100000)
    s.update(prices.index[0])
    algo = algos.TaxLiabilities(short_term_rate=0.4, long_term_rate=0.2)

    # c2 bought early: 10 x (30 - 10) = 200 long-term gain. c1 bought mid-year: 10 x (4 - 30) = 260 short-term loss.
    s.transact(10, "c2")
    s.update(prices.index[0])
    _advance(s, "2020-07-01")
    s.transact(10, "c1")
    s.update(pd.Timestamp("2020-07-01"))
    _advance(s, "2021-02-01")
    s.transact(-10, "c1")
    s.transact(-10, "c2")
    s.update(pd.Timestamp("2021-02-01"))
    algo(s)

    row = algo.liabilities.loc["2021-02-01"]
    assert row["short_term_gain"] == pytest.approx(-260.0)
    assert row["long_term_gain"] == pytest.approx(200.0)
    assert row["deduction"] == pytest.approx(60.0)
    assert row["tax"] == pytest.approx(-60.0 * 0.4)


def test_tax_liabilities_carries_forward_losses_above_annual_limit():
    prices = pd.Series(10.0, index=pd.date_range("2020-01-01", "2021-12-31"))
    prices.loc["2020-03-01":] = 5.0
    prices.loc["2020-06-01":] = 4.0
    prices.loc["2021-03-01":] = 20.0
    s = _tax_strategy(prices)
    algo = algos.TaxLiabilities(short_term_rate=0.4, long_term_rate=0.2, loss_deduction_limit=3000)

    # lose 5000: deduct 3000 this year and carry 2000 forward
    _trade(s, "2020-01-01", 1000)
    _trade(s, "2020-03-01", -1000)
    algo(s)
    row = algo.liabilities.iloc[-1]
    assert row["deduction"] == pytest.approx(3000.0)
    assert row["tax"] == pytest.approx(-1200.0)
    assert row["short_term_carryforward"] == pytest.approx(2000.0)

    # the annual limit is used up, so another 100 loss this year only adds to the carryforward
    _trade(s, "2020-03-02", 100)
    _trade(s, "2020-06-01", -100)
    algo(s)
    row = algo.liabilities.iloc[-1]
    assert row["deduction"] == 0.0
    assert row["tax"] == 0.0
    assert row["short_term_carryforward"] == pytest.approx(2100.0)

    # next year a 1600 gain is offset by the 2100 carryforward, leaving 500 to deduct
    _trade(s, "2021-01-04", 100)
    _trade(s, "2021-03-01", -100)
    algo(s)
    row = algo.liabilities.iloc[-1]
    assert row["short_term_gain"] == pytest.approx(1600.0)
    assert row["deduction"] == pytest.approx(500.0)
    assert row["tax"] == pytest.approx(-200.0)
    assert row["short_term_carryforward"] == pytest.approx(0.0)


@pytest.mark.parametrize(("limit", "expected_tax"), [(0, 0.0), (None, -2000.0)])
def test_tax_liabilities_loss_deduction_limit(limit, expected_tax):
    prices = pd.Series(10.0, index=pd.date_range("2020-01-01", "2020-12-31"))
    prices.loc["2020-03-01":] = 5.0
    s = _tax_strategy(prices)
    algo = algos.TaxLiabilities(short_term_rate=0.4, long_term_rate=0.2, loss_deduction_limit=limit)

    _trade(s, "2020-01-01", 1000)
    _trade(s, "2020-03-01", -1000)
    algo(s)

    assert algo.liabilities["tax"].iloc[-1] == pytest.approx(expected_tax)

def test_tax_liabilities_short_cover_is_short_term():
    prices = pd.Series(10.0, index=pd.date_range("2020-01-01", "2021-03-31"))
    prices.loc["2021-02-01":] = 6.0
    s = _tax_strategy(prices)
    algo = algos.TaxLiabilities(short_term_rate=0.4, long_term_rate=0.2)

    _trade(s, "2020-01-01", -100)
    _trade(s, "2021-02-01", 100)
    algo(s)

    row = algo.liabilities.loc["2021-02-01"]
    assert row["short_term_gain"] == pytest.approx(400.0)
    assert row["long_term_gain"] == pytest.approx(0.0)
    assert row["tax"] == pytest.approx(160.0)


def test_tax_liabilities_only_taxes_trades_since_last_run():
    prices = pd.Series(10.0, index=pd.date_range("2020-01-01", "2020-12-31"))
    prices.loc["2020-03-01":] = 12.0
    s = _tax_strategy(prices)
    algo = algos.TaxLiabilities(short_term_rate=0.5, long_term_rate=0.2)

    _trade(s, "2020-01-01", 100)
    _trade(s, "2020-03-01", -50)
    algo(s)
    s.update(pd.Timestamp("2020-03-01"))
    assert algo.liabilities["tax"].iloc[-1] == pytest.approx(50.0)

    _advance(s, "2020-06-01")
    algo(s)
    assert algo.liabilities["tax"].iloc[-1] == 0.0
    assert s.fees.sum() == pytest.approx(50.0)

def test_tax_liabilities_in_backtest():
    dates = pd.date_range("2020-01-01", "2022-12-31", freq="B")
    data = pd.DataFrame({"c1": np.linspace(100, 200, len(dates)), "c2": np.linspace(100, 50, len(dates))}, index=dates)
    taxes = algos.TaxLiabilities(short_term_rate=0.4, long_term_rate=0.2)
    s = bt.Strategy(
        "s",
        [algos.RunQuarterly(), algos.SelectAll(), algos.WeighEqually(), algos.Rebalance(), taxes],
    )
    untaxed = bt.Strategy("untaxed", [algos.RunQuarterly(), algos.SelectAll(), algos.WeighEqually(), algos.Rebalance()])
    res = bt.run(bt.Backtest(s, data), bt.Backtest(untaxed, data))

    strategy = res.backtests["s"].strategy
    liabilities = strategy.perm["tax_liabilities"]
    assert liabilities["tax"].sum() > 0
    assert strategy.fees.sum() == pytest.approx(liabilities["tax"].sum())
    assert res["s"].stats.loc["total_return"] < res["untaxed"].stats.loc["total_return"]


@pytest.mark.parametrize("spread", [0.0, 1.0])
def test_tax_liabilities_taxes_trades_made_after_it_ran(spread):
    dates = pd.date_range("2020-01-01", periods=4)
    data = pd.DataFrame({"asset": [10.0, 12.0, 15.0, 15.0]}, index=dates)

    # The parent's Algos run before its child strategies trade on the same bar.
    def fund(target):
        if target.now == dates[0]:
            target.allocate(10000.0, "sleeve")
        elif target.now == dates[1]:
            # Part of the sale happens before the tax Algo runs, as a parent's allocation can.
            target["sleeve"]["asset"].transact(-20.0)
        return True

    def trade(target):
        quantity = {dates[0]: 100.0, dates[1]: -30.0}.get(target.now)
        if quantity:
            target.transact(quantity, "asset")
        return True

    root = bt.Strategy("root", [fund, _tax_algo()], [bt.Strategy("sleeve", [trade], ["asset"])])
    backtest = bt.Backtest(root, data, additional_data={"bidoffer": pd.DataFrame(spread, index=dates, columns=["asset"])})
    backtest.run()

    # 50 of the 100 shares bought at 10 plus half the spread are sold at 12 less half the spread.
    gain = 50 * ((12.0 - spread / 2) - (10.0 + spread / 2))
    liabilities = backtest.strategy.perm["tax_liabilities"]
    assert liabilities["short_term_gain"].sum() == pytest.approx(gain)
    assert liabilities["tax"].sum() == pytest.approx(gain * 0.4)


def test_tax_liabilities_records_tiny_trade_made_after_an_empty_bar():
    dates = pd.date_range("2026-01-01", periods=4)
    price = 2.0**30 + 1.0
    strategy = _tax_strategy(pd.Series([1.0, price, price, price], index=dates))
    strategy.use_integer_positions(False)
    tax = _tax_algo()

    _trade(strategy, dates[0], 1.0)
    tax(strategy)
    strategy.update(dates[1])
    tax(strategy)
    _trade(strategy, dates[1], -(2.0**-30))
    for date in dates[2:]:
        strategy.update(date)
        tax(strategy)

    # The tiny sale still realizes exactly one dollar at the new price.
    np.testing.assert_array_equal(tax.liabilities["short_term_gain"], [0.0, 0.0, 1.0, 0.0])
    np.testing.assert_allclose(tax.liabilities["tax"], [0.0, 0.0, 0.4, 0.0], atol=0)


def test_tax_liabilities_fully_invested_payable_resets_each_rebalance():
    # Rebalance reinvests all proceeds, so the tax drives cash negative. That balance is a tax
    # payable: the next Rebalance sizes to target.value (which includes it) and pays it off,
    # so it never stacks even when gains are realized every period.

    # records cash after Rebalance but before the tax. Backtests copy the strategy, so it uses perm.
    class CashAfterRebalance(bt.core.Algo):
        def __call__(self, target):
            target.perm.setdefault("cash_after_rebalance", {})[target.now] = target.capital
            return True

    dates = pd.bdate_range("2020-01-01", periods=2020)
    steps = np.arange(len(dates))
    data = pd.DataFrame({"up": 100 + 0.5 * steps, "down": 200 - 0.05 * steps}, index=dates)
    taxes = algos.TaxLiabilities(short_term_rate=0.4, long_term_rate=0.2)
    s = bt.Strategy("s", [algos.RunMonthly(), algos.SelectAll(), algos.WeighEqually(), algos.Rebalance(), CashAfterRebalance(), taxes])
    backtest = bt.Backtest(s, data, initial_capital=100000, integer_positions=False)
    bt.run(backtest)

    strategy = backtest.strategy
    tax = strategy.perm["tax_liabilities"]["tax"]
    cash_after_rebalance = pd.Series(strategy.perm["cash_after_rebalance"])

    # tax is charged in many consecutive periods
    assert (tax > 0).sum() > 12

    # each Rebalance pays off the previous period's payable before the new tax is charged
    assert cash_after_rebalance.abs().max() == pytest.approx(0.0, abs=1e-6)

    # so cash never goes below about one period of tax
    assert strategy.cash.min() < 0
    assert strategy.cash.min() >= -tax.max() - 1e-6


def test_tax_liabilities_run_more_often_than_rebalance():
    # TaxLiabilities runs every bar while Rebalance runs mid-month. A run with no trades does not
    # change the year's realized gains, so it charges nothing and payables never stack between
    # rebalances. The exception is a year's first run, which can credit the new year's deduction
    # of carried-forward losses. That only adds cash.

    # records cash after Rebalance but before the tax. Backtests copy the strategy, so it uses perm.
    class CashAfterRebalance(bt.core.Algo):
        def __call__(self, target):
            target.perm.setdefault("cash_after_rebalance", {})[target.now] = target.capital
            return True

    dates = pd.bdate_range("2020-01-01", "2023-12-31")
    steps = np.arange(len(dates))
    data = pd.DataFrame({"up": 100 + 0.1 * steps, "down": 100 - 0.08 * steps}, index=dates)

    # rebalance mid-month, never on a year's first bar, alternating between the two assets
    rebalance_dates = pd.bdate_range("2020-01-01", "2023-12-31", freq="BMS") + pd.offsets.BDay(10)
    in_up = np.arange(len(rebalance_dates)) % 2
    weights = pd.DataFrame({"up": in_up, "down": 1 - in_up}, index=rebalance_dates, dtype=float)

    taxes = algos.TaxLiabilities(short_term_rate=0.4, long_term_rate=0.2)
    # keep running on bars where RunOnDate stops the stack
    taxes.run_always = True
    s = bt.Strategy(
        "s",
        [algos.RunOnDate(*rebalance_dates), algos.WeighTarget(weights), algos.Rebalance(), CashAfterRebalance(), taxes],
    )
    backtest = bt.Backtest(s, data, initial_capital=100000, integer_positions=False)
    bt.run(backtest)

    strategy = backtest.strategy
    tax = strategy.perm["tax_liabilities"]["tax"]
    cash_after_rebalance = pd.Series(strategy.perm["cash_after_rebalance"])

    # the algo runs on every bar, far more often than Rebalance
    assert len(tax) == len(dates)
    assert len(cash_after_rebalance) == len(rebalance_dates)
    assert len(tax) > len(rebalance_dates)

    # every charge lands on a rebalance bar
    charges = tax[tax > 1e-9]
    assert len(charges) > 5
    assert charges.index.isin(cash_after_rebalance.index).all()

    # off-rebalance runs only pay new-year credits from carried-forward losses
    off_rebalance = tax[~tax.index.isin(cash_after_rebalance.index) & (tax.abs() > 1e-9)]
    assert len(off_rebalance) > 0
    assert (off_rebalance < 0).all()
    first_bar_of_year = dates.to_series().groupby(dates.year).min()
    assert off_rebalance.index.isin(first_bar_of_year).all()

    # each Rebalance still pays off the payable, so cash never goes below about one period of tax
    assert cash_after_rebalance.abs().max() == pytest.approx(0.0, abs=1e-6)
    assert strategy.cash.min() < 0
    assert strategy.cash.min() >= -tax.max() - 1e-6


@pytest.mark.parametrize("args", [(-0.1, 0.2), (0.3, float("nan")), (0.3, 0.2, -1.0)])
def test_tax_liabilities_rejects_invalid_args(args):
    with pytest.raises(ValueError):
        algos.TaxLiabilities(*args)


def _tax_algo(**kwargs):
    return algos.TaxLiabilities(short_term_rate=0.4, long_term_rate=0.2, **kwargs)


def _tax_target(date="2020-06-01"):
    # _deduct_losses only reads target.now
    return mock.Mock(now=pd.Timestamp(date))


@pytest.mark.parametrize(
    ("st_gain", "lt_gain", "expected_st", "expected_lt"),
    [
        # both buckets are gains: taxed as-is
        (100.0, 200.0, 100.0, 200.0),
        # short-term loss partially offsets a long-term gain
        (-100.0, 300.0, 0.0, 200.0),
        # short-term loss exceeds the long-term gain
        (-300.0, 100.0, -200.0, 0.0),
        # long-term loss partially offsets a short-term gain
        (300.0, -100.0, 200.0, 0.0),
        # long-term loss exceeds the short-term gain
        (100.0, -300.0, 0.0, -200.0),
        # both buckets are losses: nothing to net
        (-100.0, -200.0, -100.0, -200.0),
        # nothing realized
        (0.0, 0.0, 0.0, 0.0),
    ],
)
def test_tax_liabilities_calculate_tax_nets_buckets(st_gain, lt_gain, expected_st, expected_lt):
    algo = _tax_algo()

    tax, st, lt = algo._calculate_tax(st_gain, lt_gain)

    assert st == pytest.approx(expected_st)
    assert lt == pytest.approx(expected_lt)
    assert tax == pytest.approx(max(expected_st, 0.0) * 0.4 + max(expected_lt, 0.0) * 0.2)


def test_tax_liabilities_calculate_tax_applies_carryforward_per_bucket():
    algo = _tax_algo()
    algo._short_term_carryforward = 50.0
    algo._long_term_carryforward = 30.0

    tax, st, lt = algo._calculate_tax(200.0, 100.0)

    assert st == pytest.approx(150.0)
    assert lt == pytest.approx(70.0)
    assert tax == pytest.approx(150.0 * 0.4 + 70.0 * 0.2)


def test_tax_liabilities_calculate_tax_nets_carryforward_against_other_bucket():
    algo = _tax_algo()
    algo._short_term_carryforward = 150.0

    # 100 short-term gain - 150 carried = -50, which then offsets the long-term gain
    tax, st, lt = algo._calculate_tax(100.0, 200.0)

    assert st == pytest.approx(0.0)
    assert lt == pytest.approx(150.0)
    assert tax == pytest.approx(150.0 * 0.2)


def test_tax_liabilities_calculate_tax_does_not_change_state():
    algo = _tax_algo()
    algo._short_term_carryforward = 500.0
    algo._long_term_carryforward = 250.0

    algo._calculate_tax(100.0, 100.0)

    assert algo._short_term_carryforward == 500.0
    assert algo._long_term_carryforward == 250.0
    assert algo._deducted == {}


def test_tax_liabilities_deduct_losses_with_no_losses():
    algo = _tax_algo()
    algo._short_term_carryforward = 999.0
    algo._long_term_carryforward = 999.0

    tax, deduction = algo._deduct_losses(_tax_target(), 50.0, 100.0, 50.0)

    assert tax == pytest.approx(50.0)
    assert deduction == 0.0
    # the carryforward was already consumed by _calculate_tax, so it's reset, not accumulated
    assert algo._short_term_carryforward == 0.0
    assert algo._long_term_carryforward == 0.0


def test_tax_liabilities_deduct_losses_within_limit():
    algo = _tax_algo()

    tax, deduction = algo._deduct_losses(_tax_target(), 0.0, -1000.0, 0.0)

    assert deduction == pytest.approx(1000.0)
    assert tax == pytest.approx(-400.0)
    assert algo._short_term_carryforward == 0.0
    assert algo._deducted == {2020: pytest.approx(1000.0)}


def test_tax_liabilities_deduct_losses_carries_forward_above_limit():
    algo = _tax_algo(loss_deduction_limit=3000)

    tax, deduction = algo._deduct_losses(_tax_target(), 0.0, -5000.0, 0.0)

    assert deduction == pytest.approx(3000.0)
    assert tax == pytest.approx(-1200.0)
    assert algo._short_term_carryforward == pytest.approx(2000.0)
    assert algo._long_term_carryforward == 0.0


def test_tax_liabilities_deduct_losses_short_term_first():
    algo = _tax_algo(loss_deduction_limit=3000)

    tax, deduction = algo._deduct_losses(_tax_target(), 0.0, -2000.0, -2000.0)

    assert deduction == pytest.approx(3000.0)
    # long-term losses are still credited at the short-term rate
    assert tax == pytest.approx(-3000.0 * 0.4)
    assert algo._short_term_carryforward == pytest.approx(0.0)
    assert algo._long_term_carryforward == pytest.approx(1000.0)


def test_tax_liabilities_deduct_losses_uses_remaining_annual_allowance():
    algo = _tax_algo(loss_deduction_limit=3000)
    algo._deducted = {2020: 2500.0}

    tax, deduction = algo._deduct_losses(_tax_target("2020-11-01"), 0.0, -1000.0, 0.0)

    assert deduction == pytest.approx(500.0)
    assert tax == pytest.approx(-200.0)
    assert algo._short_term_carryforward == pytest.approx(500.0)
    assert algo._deducted[2020] == pytest.approx(3000.0)


def test_tax_liabilities_deduct_losses_allowance_resets_each_year():
    algo = _tax_algo(loss_deduction_limit=3000)
    algo._deducted = {2020: 3000.0}

    _, deduction = algo._deduct_losses(_tax_target("2021-01-04"), 0.0, -1000.0, 0.0)

    assert deduction == pytest.approx(1000.0)
    assert algo._deducted == {2020: 3000.0, 2021: pytest.approx(1000.0)}


@pytest.mark.parametrize(("limit", "expected_deduction", "expected_carry"), [(None, 10000.0, 0.0), (0, 0.0, 10000.0)])
def test_tax_liabilities_deduct_losses_limit_extremes(limit, expected_deduction, expected_carry):
    algo = _tax_algo(loss_deduction_limit=limit)

    tax, deduction = algo._deduct_losses(_tax_target(), 0.0, -10000.0, 0.0)

    assert deduction == pytest.approx(expected_deduction)
    assert tax == pytest.approx(-expected_deduction * 0.4)
    assert algo._short_term_carryforward == pytest.approx(expected_carry)


def test_tax_liabilities_empty_before_first_run():
    liabilities = _tax_algo().liabilities

    assert liabilities.empty
    assert list(liabilities.columns) == ["short_term_gain", "long_term_gain", "deduction", "tax", "short_term_carryforward", "long_term_carryforward"]
    assert liabilities.index.name == "Date"


def test_tax_liabilities_without_securities_records_zero_tax():
    s = bt.Strategy("s")
    s.setup(pd.DataFrame({"c1": 10.0}, index=pd.date_range("2020-01-01", periods=3)))
    s.adjust(1000)
    s.update(pd.Timestamp("2020-01-01"))
    algo = _tax_algo()

    assert algo(s)

    row = algo.liabilities.loc["2020-01-01"]
    assert row["tax"] == 0.0
    assert row["short_term_gain"] == 0.0
    assert s.perm["tax_liabilities"].equals(algo.liabilities)


def test_tax_liabilities_default_holding_period_is_one_year():
    assert _tax_algo().holding_period == pd.DateOffset(years=1)
    assert _tax_algo(holding_period=pd.DateOffset(months=6)).holding_period == pd.DateOffset(months=6)


@pytest.mark.parametrize("gain_first", [False, True])
@pytest.mark.parametrize("limit", [0.0, 3000.0])
def test_tax_liabilities_reconciles_calendar_year_gains(gain_first, limit):
    dates = pd.to_datetime(["2019-01-02", "2020-01-02", "2020-02-03", "2020-03-02"])
    data = pd.DataFrame({"gain": [10.0, 10.0, 20.0 if gain_first else 10.0, 20.0], "loss": [20.0, 20.0, 20.0 if gain_first else 10.0, 10.0]}, index=dates)
    strategy = bt.Strategy("taxed", children=["gain", "loss"])
    strategy.setup(data)
    strategy.adjust(100000.0)
    strategy.update(dates[0])
    taxes = _tax_algo(loss_deduction_limit=limit)
    strategy.transact(100, "gain")
    taxes(strategy)
    strategy.update(dates[0])
    strategy.update(dates[1])
    strategy.transact(100, "loss")
    taxes(strategy)
    strategy.update(dates[1])
    strategy.update(dates[2])
    strategy.transact(-100, "gain" if gain_first else "loss")
    taxes(strategy)
    strategy.update(dates[2])
    strategy.update(dates[3])
    strategy.transact(-100, "loss" if gain_first else "gain")
    taxes(strategy)
    strategy.update(dates[3])

    # Equal long-term gains and short-term losses leave no annual liability.
    assert taxes.liabilities["tax"].sum() == pytest.approx(0.0)
    assert taxes.liabilities["deduction"].sum() == pytest.approx(0.0)
    assert taxes._short_term_carryforward == pytest.approx(0.0)
    assert taxes._deducted[2020] == pytest.approx(0.0)
    assert strategy.fees.sum() == pytest.approx(0.0)


def test_tax_liabilities_does_not_offset_previous_year_gains():
    dates = pd.to_datetime(["2020-01-02", "2020-02-03", "2021-01-04", "2021-02-01"])
    strategy = _tax_strategy(pd.Series([10.0, 20.0, 20.0, 10.0], index=dates))
    taxes = _tax_algo(loss_deduction_limit=0)
    for date, quantity in zip(dates, [100, -100, 100, -100]):
        _trade(strategy, date, quantity)
    taxes(strategy)

    # The first tax call must respect the years of the historical sales.
    assert taxes.liabilities["tax"].sum() == pytest.approx(400.0)
    assert taxes._short_term_carryforward == pytest.approx(1000.0)


def test_tax_liabilities_applies_each_years_loss_allowance():
    dates = pd.to_datetime(["2020-01-02", "2020-02-03", "2022-01-03"])
    strategy = _tax_strategy(pd.Series([10.0, 5.0, 5.0], index=dates))
    taxes = _tax_algo()
    _trade(strategy, dates[0], 1000)
    _trade(strategy, dates[1], -1000)
    _advance(strategy, dates[2])
    taxes(strategy)

    assert taxes.liabilities["tax"].sum() == pytest.approx(-2000.0)
    assert taxes._deducted[2020] == pytest.approx(3000.0)
    assert taxes._deducted[2021] == pytest.approx(2000.0)
    assert taxes._short_term_carryforward == pytest.approx(0.0)


@pytest.mark.parametrize("reverse_children", [False, True])
def test_tax_liabilities_keeps_same_name_security_lots_separate(reverse_children):
    dates = pd.date_range("2020-01-01", periods=2)
    data = pd.DataFrame({"asset": [10.0, 20.0]}, index=dates)
    children = [bt.Strategy("shares", children=[bt.Security("asset")]), bt.Strategy("contracts", children=[bt.Security("asset", multiplier=10)])]
    strategy = bt.Strategy("root", children=children[::-1] if reverse_children else children)
    strategy.setup(data)
    strategy.adjust(100000.0)
    strategy.update(dates[0])
    for name in ["shares", "contracts"]:
        strategy.allocate(10000.0, name)
        strategy[name]["asset"].transact(10)
    taxes = _tax_algo()
    taxes(strategy)
    strategy.update(dates[1])
    strategy["shares"]["asset"].transact(-10)
    taxes(strategy)

    assert taxes.liabilities["short_term_gain"].sum() == pytest.approx(100.0)
    assert taxes.liabilities["tax"].sum() == pytest.approx(40.0)


@pytest.mark.parametrize("direction", [-1, 1])
@pytest.mark.parametrize("multiplier", [0.0, 0.1, 10.0])
def test_tax_liabilities_includes_bid_offer_with_multipliers(direction, multiplier):
    dates = pd.date_range("2020-01-01", periods=2)
    prices = pd.DataFrame({"asset": [10.0, 14.0]}, index=dates)
    strategy = bt.Strategy("taxed", children=[bt.Security("asset", multiplier=multiplier)])
    strategy.setup(prices, bidoffer=pd.DataFrame(2.0, index=dates, columns=["asset"]))
    strategy.adjust(100000.0)
    strategy.update(dates[0])
    strategy.transact(direction * 10, "asset")
    taxes = _tax_algo(loss_deduction_limit=None)
    taxes(strategy)
    strategy.update(dates[1])
    strategy.transact(-direction * 10, "asset")
    taxes(strategy)
    strategy.update(dates[1])

    gain = (direction * 4.0 - 2.0) * 10 * multiplier
    assert taxes.liabilities["short_term_gain"].sum() == pytest.approx(gain)
    assert taxes.liabilities["tax"].sum() == pytest.approx(gain * 0.4)
    assert strategy.fees.sum() == pytest.approx(gain * 0.4)


def _split_backtest(prices, splits, trades, nested=False, wrap=lambda algo: algo):
    """Trade fixed quantities by date in a taxed strategy, or in the child of one."""
    splits = pd.DataFrame({"c1": splits}, index=prices.index)

    def trade(target):
        if target.now in trades:
            target.transact(trades[target.now], "c1")
        return True

    def fund(target):
        if target.now == prices.index[0]:
            target.allocate(50000.0, "sleeve")
        return True

    trading = [wrap(algos.CorporateActions(splits * 0.0, splits)), trade]
    if nested:
        strategy = bt.Strategy("root", [fund, _tax_algo()], [bt.Strategy("sleeve", trading, ["c1"])])
    else:
        strategy = bt.Strategy("s", [*trading, _tax_algo()], ["c1"])
    backtest = bt.Backtest(strategy, pd.DataFrame({"c1": prices}), integer_positions=False, progress_bar=False)
    backtest.run()
    return backtest.strategy


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize(
    "trades, gains",
    [
        # 100 shares bought at 100 become 200 shares, which are sold at 60.
        ({0: 100.0, 2: -200.0}, [0.0, 0.0, 2000.0, 0.0]),
        # Half of them are sold at 50 on the day of the split, which leaves the position at 100.
        ({0: 100.0, 1: -100.0, 2: -100.0}, [0.0, 0.0, 1000.0, 0.0]),
        # A short position splits as well and is covered at 60.
        ({0: -100.0, 2: 200.0}, [0.0, 0.0, -2000.0, 0.0]),
        # No position is open at the split.
        ({1: 100.0, 2: -100.0}, [0.0, 0.0, 1000.0, 0.0]),
    ],
)
def test_tax_liabilities_split_is_not_a_trade(trades, gains, nested):
    dates = pd.date_range("2020-01-01", periods=5)
    prices = pd.Series([100.0, 50.0, 60.0, 60.0, 60.0], index=dates)

    strategy = _split_backtest(prices, [1.0, 2.0, 1.0, 1.0, 1.0], {dates[i]: q for i, q in trades.items()}, nested)

    liabilities = strategy.perm["tax_liabilities"]["short_term_gain"]
    if nested:
        # The parent's Algos run first, so it sees each trade one bar later.
        liabilities = liabilities.shift(-1).dropna()
    assert liabilities.iloc[:4].tolist() == pytest.approx(gains)


@pytest.mark.parametrize("ratio", [2.0, 1.5, 0.25])
@pytest.mark.parametrize(
    "nested, wrap",
    [
        (False, lambda algo: algo),
        (True, lambda algo: algo),
        # Within Or, the split waits for the child's turn, after the parent has been taxed.
        (True, lambda algo: algos.Or([algo])),
    ],
    ids=["flat", "nested", "nested_late"],
)
def test_tax_liabilities_split_matches_adjusted_prices(ratio, nested, wrap):
    dates = pd.date_range("2020-01-01", periods=600)
    adjusted = pd.Series(np.linspace(10.0, 20.0, 600), index=dates)
    # Shares in split-adjusted terms. The sales reach over lots from before and after the split.
    trades = {dates[0]: 100.0, dates[100]: 60.0, dates[300]: 30.0, dates[500]: -120.0, dates[550]: -70.0}
    splits = pd.Series(1.0, index=dates)
    expected = _split_backtest(adjusted, splits, trades, nested)

    splits.iloc[300] = ratio
    factor = splits.cumprod()
    actual = _split_backtest(adjusted / factor, splits, {date: q * factor[date] for date, q in trades.items()}, nested, wrap)

    assert expected.perm["tax_liabilities"][["short_term_gain", "long_term_gain"]].sum().gt(0).all()
    pd.testing.assert_frame_equal(actual.perm["tax_liabilities"], expected.perm["tax_liabilities"])
    pd.testing.assert_series_equal(actual.values, expected.values)


def test_tax_liabilities_split_after_state_saved_without_splits():
    dates = pd.date_range("2020-01-01", periods=3)
    splits = pd.DataFrame({"c1": [1.0, 2.0, 1.0]}, index=dates)
    actions, tax = algos.CorporateActions(splits * 0.0, splits), _tax_algo()
    strategy = _tax_strategy(pd.Series([100.0, 50.0, 60.0], index=dates))
    _trade(strategy, dates[0], 100)
    tax(strategy)
    # Earlier versions kept only the position and the bid/offer paid.
    tax._last_seen = {security: seen[:2] for security, seen in tax._last_seen.items()}

    strategy.update(dates[1])
    actions(strategy)
    tax(strategy)
    _trade(strategy, dates[2], -200)
    tax(strategy)

    np.testing.assert_allclose(tax.liabilities["short_term_gain"], [0.0, 0.0, 2000.0])


def test_tax_liabilities_keeps_lot_identity_after_pickle():
    dates = pd.date_range("2020-01-01", periods=2)
    taxes = _tax_algo()
    strategy = bt.Strategy("taxed", algos=[taxes], children=["c1"])
    strategy.setup(pd.DataFrame({"c1": [10.0, 20.0]}, index=dates))
    strategy.adjust(1000.0)
    strategy.update(dates[0])
    strategy.transact(10, "c1")
    strategy.run()
    strategy.update(dates[0])
    restored = pickle.loads(pickle.dumps(strategy))
    restored.update(dates[1])
    restored.transact(-10, "c1")
    restored.run()

    assert restored.perm["tax_liabilities"]["tax"].sum() == pytest.approx(40.0)
    assert strategy.perm["tax_liabilities"]["tax"].sum() == pytest.approx(0.0)


@pytest.mark.parametrize("hours", [1, 6, 12, 24])
def test_margin_interest_accrues_across_intraday_updates(hours):
    dates = pd.date_range("2024-01-01", periods=24 // hours + 1, freq=f"{hours}h")
    strategy = bt.Strategy("strategy", children=["asset"])
    strategy.use_integer_positions(False)
    strategy.setup(pd.DataFrame({"asset": 100.0}, index=dates))
    strategy.adjust(1000.0)
    strategy.update(dates[0])
    strategy.allocate(2000.0, "asset")
    strategy.update(dates[0])
    margin = algos.Margin(0.1, 0.1)
    for date in dates:
        strategy.update(date)
        assert margin(strategy)
        strategy.update(date)

    expected_fee = 1000.0 * (1.1 ** (1.0 / 365.25) - 1.0)
    assert strategy.fees.sum() == pytest.approx(expected_fee)
    assert strategy.capital == pytest.approx(-1000.0 - expected_fee)
    assert strategy.value == pytest.approx(1000.0 - expected_fee)


@pytest.mark.parametrize("fixed_income", [False, True])
@pytest.mark.parametrize("price", [-37.63, 0.0, 1.0])
def test_close_dead_preserves_tradable_negative_prices(fixed_income, price):
    dates = pd.date_range("2020-04-17", periods=2)
    data = pd.DataFrame({"oil": [30.0, price]}, index=dates)
    strategy_type = bt.FixedIncomeStrategy if fixed_income else bt.Strategy
    security_type = bt.FixedIncomeSecurity if fixed_income else bt.Security
    strategy = strategy_type("strategy", children=[security_type("oil", multiplier=2)])
    strategy.setup(data)
    strategy.update(dates[0])
    strategy.adjust(1000.0)
    strategy.transact(2.0, "oil")
    strategy.update(dates[0])
    strategy.update(dates[1])
    strategy.temp["weights"] = {"oil": 0.2}

    assert algos.CloseDead()(strategy)

    assert strategy["oil"].position == (0.0 if price == 0 else 2.0)
    assert strategy.temp["weights"] == ({} if price == 0 else {"oil": 0.2})


@pytest.mark.parametrize("target", [np.float16(0.1), np.float32(0.1), np.int64(1)])
@pytest.mark.parametrize("weights", [{"a": 0.5, "b": 0.5}, {"a": 0.3, "b": 0.7}, {"a": 70000.0, "b": 70000.0}])
def test_TargetVol_numpy_scalar_target(target, weights):
    prices = _target_vol_label_prices()
    results = []
    for value in (target, target.item()):
        strategy = bt.Strategy("s")
        strategy.setup(prices)
        strategy.update(prices.index[-1])
        strategy.temp["weights"] = weights.copy()
        assert algos.TargetVol(value)(strategy)
        results.append(strategy.temp["weights"])
    assert results[0] == pytest.approx(results[1], rel=1e-12)


@pytest.mark.parametrize(
    "weigh_algo_factory",
    [
        lambda: algos.WeighInvVol(lookback=pd.DateOffset(days=10)),
        lambda: algos.WeighERC(lookback=pd.DateOffset(days=10)),
        lambda: algos.WeighMeanVar(lookback=pd.DateOffset(days=10)),
    ],
    ids=["WeighInvVol", "WeighERC", "WeighMeanVar"],
)
def test_risk_weight_algos_deduplicate_selected_without_mutating_input(weigh_algo_factory):
    dates = pd.bdate_range("2020-01-01", periods=6)
    prices = pd.DataFrame(
        {
            "a": [100.0, 102.0, 101.0, 104.0, 103.0, 106.0],
            "b": [50.0, 48.0, 49.5, 47.0, 48.5, 46.0],
        },
        index=dates,
    )
    dup_selected = ["b", "a", "b"]
    unique_selected = list(dict.fromkeys(dup_selected))

    s_dup = bt.Strategy("s_dup")
    s_dup.setup(prices)
    s_dup.update(dates[-1])
    s_dup.temp["selected"] = dup_selected

    s_uniq = bt.Strategy("s_uniq")
    s_uniq.setup(prices)
    s_uniq.update(dates[-1])
    s_uniq.temp["selected"] = unique_selected

    assert weigh_algo_factory()(s_dup)
    assert weigh_algo_factory()(s_uniq)

    assert dup_selected == ["b", "a", "b"]
    assert list(s_dup.temp["weights"].index) == ["b", "a"]
    assert s_dup.temp["weights"].to_dict() == pytest.approx(s_uniq.temp["weights"].to_dict(), abs=1e-12)
    assert s_dup.temp["weights"].sum() == pytest.approx(1.0, abs=1e-12)


def test_weigh_inv_vol_duplicate_selected_does_not_trade_wrong_direction_in_backtest():
    dates = pd.bdate_range("2020-01-01", periods=5)
    prices = pd.DataFrame(
        {
            "a": [100.0, 101.0, 102.0, 103.0, 104.0],
            "b": [100.0, 90.0, 110.0, 92.0, 115.0],
        },
        index=dates,
    )

    class SeedAndDuplicateSelect(bt.Algo):
        def __call__(self, target):
            if target.now == dates[1]:
                # Put 'a' below its distinct target but above its duplicate-adjusted target.
                target.allocate(60_000.0, child="a")
                return False
            if target.now != dates[-1]:
                return False
            target.temp["selected"] = ["a", "a", "b"]
            return True

    s_dup = bt.Strategy("s_dup", [SeedAndDuplicateSelect(), algos.WeighInvVol(lookback=pd.DateOffset(days=10)), algos.Rebalance()])
    bt_dup = bt.Backtest(s_dup, prices, initial_capital=100_000.0, integer_positions=False)
    bt_dup.run()

    class SeedAndUniqueSelect(bt.Algo):
        def __call__(self, target):
            if target.now == dates[1]:
                target.allocate(60_000.0, child="a")
                return False
            if target.now != dates[-1]:
                return False
            target.temp["selected"] = ["a", "b"]
            return True

    s_uniq = bt.Strategy("s_uniq", [SeedAndUniqueSelect(), algos.WeighInvVol(lookback=pd.DateOffset(days=10)), algos.Rebalance()])
    bt_uniq = bt.Backtest(s_uniq, prices, initial_capital=100_000.0, integer_positions=False)
    bt_uniq.run()

    pd.testing.assert_frame_equal(bt_dup.strategy.positions, bt_uniq.strategy.positions)
    pd.testing.assert_series_equal(bt_dup.strategy.values, bt_uniq.strategy.values)
    # The duplicate used to make the strategy sell instead of buy.
    pos_before = bt_uniq.strategy.positions.loc[dates[1], "a"]
    assert bt_dup.strategy.positions.loc[dates[-1], "a"] > pos_before


@pytest.mark.parametrize(
    "weigh_algo_factory",
    [
        lambda: algos.WeighInvVol(lookback=pd.DateOffset(days=10)),
        lambda: algos.WeighERC(lookback=pd.DateOffset(days=10)),
        lambda: algos.WeighMeanVar(lookback=pd.DateOffset(days=10)),
    ],
    ids=["WeighInvVol", "WeighERC", "WeighMeanVar"],
)
def test_risk_weight_algos_duplicate_singleton_selected_returns_full_weight(weigh_algo_factory):
    dates = pd.DatetimeIndex(["2020-01-01"])
    prices = pd.DataFrame({"a": [100.0]}, index=dates)
    s = bt.Strategy("s")
    s.setup(prices)
    s.update(dates[0])
    s.temp["selected"] = ["a", "a"]

    assert weigh_algo_factory()(s)
    assert s.temp["weights"] == {"a": 1.0}
    assert s.temp["selected"] == ["a", "a"]


def test_weigh_mean_var_duplicate_singleton_still_enforces_bounds():
    dates = pd.DatetimeIndex(["2020-01-01"])
    prices = pd.DataFrame({"a": [100.0]}, index=dates)
    s = bt.Strategy("s")
    s.setup(prices)
    s.update(dates[0])
    s.temp["selected"] = ["a", "a"]

    with pytest.raises(ValueError, match="Weight bounds must include 1"):
        algos.WeighMeanVar(lookback=pd.DateOffset(days=10), bounds=(0.2, 0.8))(s)


@pytest.mark.parametrize("weigh", [algos.WeighInvVol, algos.WeighERC, algos.WeighMeanVar])
@pytest.mark.parametrize("mask", [[True, False, True], [True, True, True]])
def test_risk_weight_algos_accept_boolean_column_masks(weigh, mask):
    dates = pd.date_range("2020-01-01", periods=5)
    prices = pd.DataFrame({"a": [100, 102, 101, 104, 106], "b": [100, 99, 103, 101, 102], "c": [100, 104, 105, 99, 103]}, index=dates)
    strategy = bt.Strategy("s")
    strategy.setup(prices)
    strategy.update(dates[-1])
    expected = prices.columns[mask].tolist()
    for selection in (mask, pd.Series(mask, index=prices.columns).iloc[::-1]):
        strategy.temp["selected"] = selection
        assert weigh()(strategy)
        assert strategy.temp["weights"].index.tolist() == expected
        assert strategy.temp["weights"].sum() == pytest.approx(1.0)


def test_weigh_erc_combines_explicit_weights_for_duplicate_labels():
    dates = pd.date_range("2020-01-01", periods=5)
    prices = pd.DataFrame({"a": [100, 102, 101, 104, 106], "b": [100, 99, 103, 101, 102]}, index=dates)
    strategy = bt.Strategy("s")
    strategy.setup(prices)
    strategy.update(dates[-1])
    strategy.temp["selected"] = ["b", "a", "b"]
    assert algos.WeighERC(initial_weights=[0.2, 0.3, 0.5], risk_weights=[0.2, 0.3, 0.5])(strategy)
    weights = strategy.temp["weights"]

    assert algos.WeighERC(initial_weights=[0.7, 0.3], risk_weights=[0.7, 0.3])(strategy)
    assert list(weights.index) == ["b", "a"]
    pd.testing.assert_series_equal(weights, strategy.temp["weights"])


def test_weigh_erc_duplicate_singleton_rejects_zero_risk_target():
    strategy = bt.Strategy("s")
    strategy.temp["selected"] = ["a", "a"]
    with pytest.raises(ValueError, match="risk_weights must be finite and nonnegative with a positive total"):
        algos.WeighERC(risk_weights=[0, 0])(strategy)


@pytest.mark.parametrize(
    "weights, limit",
    [
        # Exact binary-fraction narrow-float weights with a Python float limit (previously RecursionError / cap violation).
        ({"a": np.float16(0.75), "b": np.float16(0.25)}, 0.6),
        ({"a": np.float32(0.75), "b": np.float32(0.25)}, 0.6),
        (pd.Series({"a": np.float16(0.75), "b": np.float16(0.25)}), 0.6),
        (pd.Series({"a": np.float32(0.75), "b": np.float32(0.25)}), 0.6),
        (pd.Series({"a": 0.75, "b": 0.25}, dtype="Float32"), 0.6),
        (pd.Series({"a": 0.5, "b": 0.375, "c": 0.125}, dtype="Float32"), 0.4),
        # Non-dyadic float16 weights matching float64 promotion (previously RecursionError).
        ({"a": np.float16(0.8), "b": np.float16(0.2)}, 0.6),
        # Mixed narrow-float weights and narrow-float limit (previously raised TypeError).
        ({"a": np.float16(0.75), "b": np.float16(0.25)}, np.float32(0.6)),
        # Narrow-float scalar / 0-d array limit matches its exact float64 value on float64 weights.
        ({"a": 0.8, "b": 0.2}, np.float16(0.6)),
        ({"a": 0.8, "b": 0.2}, np.float32(0.6)),
        (pd.Series({"a": 0.8, "b": 0.2}), np.array(0.6, dtype=np.float32)),
    ],
)
def test_limit_weights_narrow_float_weights_and_limits(weights, limit):
    s = bt.Strategy("s")
    dates = pd.date_range("2020-01-01", periods=2)
    s.setup(pd.DataFrame({"a": 100.0, "b": 100.0}, index=dates))
    s.temp["weights"] = weights

    algo = algos.LimitWeights(limit)
    assert algo(s)
    out = s.temp["weights"]
    limit_f64 = float(limit[()]) if isinstance(limit, np.ndarray) else float(limit)
    reference = bt.ffn.limit_weights(pd.Series({k: float(v) for k, v in weights.items()}, dtype=float), limit_f64)
    assert out.to_dict() == pytest.approx(reference.to_dict(), abs=1e-12)
    for k in weights.keys():
        assert float(out[k]) <= limit_f64 + 1e-15


def test_limit_weights_promotes_object_series_with_narrow_values():
    weights = pd.Series([np.float16(0.6), np.float16(0.4)], index=["a", "b"], dtype=object)
    strategy = bt.Strategy("s")
    strategy.temp["weights"] = weights

    assert algos.LimitWeights(0.6)(strategy)
    out = strategy.temp["weights"]
    assert float(out["a"]) <= 0.6
    pd.testing.assert_series_equal(out, bt.ffn.limit_weights(weights.astype(float), 0.6))


def test_limit_weights_narrow_float_limit_below_equal_weight_clears_weights():
    s = bt.Strategy("s")
    dates = pd.date_range("2020-01-01", periods=2)
    s.setup(pd.DataFrame({"a": 100.0, "b": 100.0}, index=dates))
    s.temp["weights"] = {"a": np.float32(0.8), "b": np.float32(0.2)}

    assert algos.LimitWeights(np.float16(0.4))(s)
    assert s.temp["weights"] == {}


def test_limit_weights_narrow_float_backtest_matches_float64():
    dates = pd.bdate_range("2020-01-01", periods=3)
    prices = pd.DataFrame({"a": [100.0, 105.0, 102.0], "b": [50.0, 49.0, 51.0]}, index=dates)

    class NarrowWeights(bt.Algo):
        def __call__(self, target):
            target.temp["weights"] = {"a": np.float32(0.75), "b": np.float32(0.25)}
            return True

    s_narrow = bt.Strategy("s_narrow", [NarrowWeights(), algos.LimitWeights(0.6), algos.Rebalance()])
    s_wide = bt.Strategy("s_wide", [algos.WeighSpecified(a=0.75, b=0.25), algos.LimitWeights(0.6), algos.Rebalance()])
    bt_narrow = bt.Backtest(s_narrow, prices, initial_capital=100_000.0, integer_positions=False)
    bt_narrow.run()
    bt_wide = bt.Backtest(s_wide, prices, initial_capital=100_000.0, integer_positions=False)
    bt_wide.run()

    pd.testing.assert_series_equal(bt_narrow.strategy.values, bt_wide.strategy.values)
    assert bt_narrow.strategy.positions.loc[dates[0], "a"] * 100.0 / 100_000.0 == pytest.approx(0.6)
    assert bt_narrow.strategy.positions.loc[dates[0], "b"] * 50.0 / 100_000.0 == pytest.approx(0.4)


@pytest.mark.parametrize("cash_value", [1.0, 1, np.float32(1.0), np.float16(1.0), np.array(1.0, dtype=np.float32)])
def test_rebalance_over_time_full_cash_does_not_reinvest_on_later_bars(cash_value):
    dates = pd.bdate_range("2020-01-01", periods=6)
    prices = pd.DataFrame({"a": [100.0, 102.0, 104.0, 103.0, 106.0, 108.0], "b": [50.0, 49.0, 51.0, 50.0, 52.0, 54.0]}, index=dates)

    class FullCashOnDay1(bt.Algo):
        def __call__(self, target):
            if target.now == dates[0]:
                target.temp["weights"] = {"a": 0.5, "b": 0.5}
            elif target.now == dates[1]:
                target.temp["weights"] = {"a": 0.5, "b": 0.5}
                target.temp["cash"] = cash_value
            return True

    strategy = bt.Strategy("s", [FullCashOnDay1(), algos.RebalanceOverTime(n=3)])
    backtest = bt.Backtest(strategy, prices, initial_capital=100_000.0, integer_positions=False)
    backtest.run()

    # Day 0 opens both positions; Day 1's full-cash reserve closes them immediately.
    assert backtest.strategy.positions.loc[dates[0], "a"] > 0.0
    assert backtest.strategy.positions.loc[dates[0], "b"] > 0.0
    assert (backtest.strategy.positions.loc[dates[1:]] == 0.0).all().all()
    assert backtest.strategy.cash.loc[dates[1]] == pytest.approx(backtest.strategy.values.loc[dates[1]])
    assert backtest.strategy.cash.loc[dates[-1]] == pytest.approx(backtest.strategy.values.loc[dates[-1]])


def test_rebalance_over_time_full_cash_cancels_in_progress_phase():
    dates = pd.bdate_range("2020-01-01", periods=6)
    prices = pd.DataFrame({"a": [100.0, 101.0, 102.0, 103.0, 104.0, 105.0], "b": [50.0, 50.0, 51.0, 52.0, 51.0, 53.0]}, index=dates)

    class CancelMidPhase(bt.Algo):
        def __call__(self, target):
            if target.now == dates[0]:
                target.temp["weights"] = {"a": 0.5, "b": 0.5}
            elif target.now == dates[1]:
                # Risk-off full cash arrives without new target weights.
                target.temp["cash"] = 1.0
            return True

    strategy = bt.Strategy("s", [CancelMidPhase(), algos.RebalanceOverTime(n=4)])
    backtest = bt.Backtest(strategy, prices, initial_capital=100_000.0, integer_positions=False)
    backtest.run()

    assert backtest.strategy.positions.loc[dates[0], "a"] > 0.0
    assert (backtest.strategy.positions.loc[dates[1:]] == 0.0).all().all()
    assert backtest.strategy.cash.loc[dates[1]] == pytest.approx(backtest.strategy.values.loc[dates[1]])
    assert backtest.strategy.cash.loc[dates[-1]] == pytest.approx(backtest.strategy.values.loc[dates[-1]])


def test_rebalance_over_time_full_cash_preserves_untradable_and_fi_behavior():
    dates = pd.bdate_range("2020-01-01", periods=5)
    prices = pd.DataFrame({"a": [100.0, 101.0, 102.0, 103.0, 104.0], "b": [50.0, 51.0, 50.0, 52.0, 53.0]}, index=dates)
    tradable = pd.DataFrame({"a": [False, True, True, True, True], "b": [True, True, True, True, True]}, index=dates)

    class DirectA(bt.Algo):
        def __call__(self, target):
            if target.now == dates[0]:
                target.allocate(50_000.0, child="a")
                target.temp["weights"] = {"a": 0.5, "b": 0.5}
                target.temp["cash"] = 1.0
            return True

    class HoldUntradableWhenWeighted(algos.HoldUntradable):
        def __call__(self, target):
            if "weights" not in target.temp:
                return True
            return super().__call__(target)

    strategy = bt.Strategy(
        "s",
        [DirectA(), HoldUntradableWhenWeighted(tradable), algos.RebalanceOverTime(n=3)],
        children=["a", "b"],
    )
    backtest = bt.Backtest(strategy, prices, initial_capital=100_000.0, integer_positions=False)
    backtest.run()

    # 'a' was untradable on Day 0 so it stayed held; Day 1 must not buy back 'b' or add to 'a'.
    positions = backtest.strategy.positions.reindex(columns=["a", "b"], fill_value=0.0)
    pos_a_day0 = positions.loc[dates[0], "a"]
    assert pos_a_day0 > 0.0
    assert positions.loc[dates[0], "b"] == 0.0
    pd.testing.assert_series_equal(positions.loc[dates[1]], pd.Series({"a": pos_a_day0, "b": 0.0}, name=dates[1]))
    assert positions.loc[dates[2:], "b"].eq(0.0).all()

    # Fixed-income strategies ignore temp['cash'], so phased notional rebalancing continues.
    notional = pd.Series(1000.0, index=dates)

    class FIWithCashKey(bt.Algo):
        def __call__(self, target):
            bt.algos.SetNotional("notional")(target)
            if target.now == dates[0]:
                target.temp["weights"] = {"a": 1.0}
                target.temp["cash"] = 1.0
            return True

    fi_strategy = bt.FixedIncomeStrategy(
        "fi",
        [FIWithCashKey(), algos.RebalanceOverTime(n=2)],
        children=[bt.FixedIncomeSecurity("a")],
    )
    fi_backtest = bt.Backtest(fi_strategy, prices, additional_data={"notional": notional})
    fi_backtest.run()
    assert fi_backtest.strategy.positions.loc[dates[0], "a"] == pytest.approx(500.0)
    assert fi_backtest.strategy.positions.loc[dates[1], "a"] == pytest.approx(1000.0)


@pytest.mark.parametrize(
    "scenario",
    ["empty_window_initial_holding", "weekend_gap", "all_nan_active_column"],
)
def test_pte_rebalance_ledoit_wolf_returns_false_on_empty_lookback_window(scenario):
    if scenario == "empty_window_initial_holding":
        dates = pd.bdate_range("2020-01-02", periods=4)
        prices = pd.DataFrame({"a": [100.0, 102.0, 104.0, 101.0], "b": [50.0, 51.0, 49.0, 52.0]}, index=dates)
        target_weights = pd.DataFrame({"a": [0.5] * 4, "b": [0.5] * 4}, index=dates)
        lookback = pd.DateOffset(days=5)
        lag = pd.DateOffset(days=1)

        class SeedAndCheck(bt.Algo):
            def __call__(self, target):
                if target.now == dates[0]:
                    target.allocate(5000.0, child="a")
                return True

        stack = [
            SeedAndCheck(),
            algos.SelectAll(),
            algos.WeighTarget(target_weights),
            algos.PTE_Rebalance(0.01, target_weights, lookback=lookback, lag=lag, covar_method="ledoit-wolf"),
            algos.Rebalance(),
        ]
        strategy = bt.Strategy("s", stack)
        backtest = bt.Backtest(strategy, prices, initial_capital=10_000.0, integer_positions=False)
        backtest.run()
        assert backtest.strategy.positions.loc[dates[0], "a"] == pytest.approx(50.0)
        assert backtest.strategy.positions.loc[dates[0], "b"] == 0.0

        # Directly verify day-0 empty window returns False instead of raising ValueError.
        s = bt.Strategy("s")
        s.setup(prices)
        s.update(dates[0])
        s.adjust(10_000.0)
        s.allocate(5000.0, child="a")
        s.update(dates[0])
        algo = algos.PTE_Rebalance(0.01, target_weights, lookback=lookback, lag=lag, covar_method="ledoit-wolf")
        assert not algo(s)
    elif scenario == "weekend_gap":
        # Friday followed by Monday: lag=1d, lookback=3d sees only Friday on Monday (0 returns -> empty window).
        dates = pd.DatetimeIndex(["2020-01-03", "2020-01-06", "2020-01-07", "2020-01-08", "2020-01-09"])
        prices = pd.DataFrame({"a": [100.0, 110.0, 99.0, 108.0, 102.0], "b": [50.0, 48.0, 52.0, 49.0, 53.0]}, index=dates)
        target_weights = pd.DataFrame({"a": [0.5] * 5, "b": [0.5] * 5}, index=dates)
        s = bt.Strategy("s")
        s.setup(prices)
        s.update(dates[0])
        s.adjust(10_000.0)
        s.allocate(5000.0, child="a")
        s.update(dates[0])
        s.update(dates[1])
        algo = algos.PTE_Rebalance(0.01, target_weights, lookback=pd.DateOffset(days=3), lag=pd.DateOffset(days=1), covar_method="ledoit-wolf")
        assert not algo(s)
        # Once >=2 returns exist in the window (Thursday lag=1d sees Mon->Tue and Tue->Wed), PTE triggers.
        s.update(dates[2])
        s.update(dates[3])
        s.update(dates[4])
        assert algo(s)
    else:
        dates = pd.bdate_range("2020-01-01", periods=5)
        prices = pd.DataFrame({"a": [100.0, 102.0, 101.0, 105.0, 103.0], "b": [np.nan, np.nan, np.nan, np.nan, 50.0]}, index=dates)
        target_weights = pd.DataFrame({"a": [0.5] * 5, "b": [0.5] * 5}, index=dates)
        s = bt.Strategy("s")
        s.setup(prices)
        s.update(dates[3])
        s.adjust(10_000.0)
        s.allocate(5000.0, child="a")
        s.update(dates[3])
        algo = algos.PTE_Rebalance(0.01, target_weights, lookback=pd.DateOffset(days=3), lag=pd.DateOffset(days=0), covar_method="ledoit-wolf")
        assert not algo(s)
        # Confirm standard covariance matches ledoit-wolf and returns False on the same window.
        std_algo = algos.PTE_Rebalance(0.01, target_weights, lookback=pd.DateOffset(days=3), lag=pd.DateOffset(days=0), covar_method="standard")
        assert not std_algo(s)
