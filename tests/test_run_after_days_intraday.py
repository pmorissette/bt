import pandas as pd

import bt


def test_run_after_days_preserves_strategy_bootstrap_gate():
    strategy = bt.Strategy("s")
    assert bt.algos.RunAfterDays(0)(strategy) is True
    assert bt.algos.RunAfterDays(1)(strategy) is False


def test_run_after_days_accepts_prior_timestamp_state():
    strategy = bt.Strategy("s")
    gate = bt.algos.RunAfterDays(0)
    gate.last_date = pd.Timestamp("2025-01-03 09:30")
    strategy.now = pd.Timestamp("2025-01-03 19:30")
    assert gate(strategy) is False
    strategy.now = pd.Timestamp("2025-01-06 09:30")
    assert gate(strategy) is True


def test_run_after_days_counts_numpy_intraday_timestamps():
    bars = pd.DatetimeIndex(["2025-01-02 09:30", "2025-01-02 19:30", "2025-01-03 09:30"])
    strategy = bt.Strategy("s")
    strategy.setup(pd.DataFrame({"asset": 100.0}, index=bars))
    gate = bt.algos.RunAfterDays(1)

    for stamp, expected in zip(bars.to_numpy(), [False, False, True], strict=True):
        strategy.update(stamp)
        assert gate(strategy) is expected


def test_run_after_days_keeps_intraday_positions_in_warmup():
    bars = pd.DatetimeIndex(
        [
            "2025-01-02 09:30",
            "2025-01-02 19:30",
            "2025-01-03 09:30",
            "2025-01-03 19:30",
            "2025-01-06 09:30",
        ],
        tz="America/New_York",
    )
    prices = pd.DataFrame({"asset": 100.0}, index=bars)
    strategy = bt.Strategy(
        "intraday",
        [bt.algos.RunAfterDays(2), bt.algos.WeighSpecified(asset=1.0), bt.algos.Rebalance()],
    )
    backtest = bt.Backtest(strategy, prices, initial_capital=1000.0, progress_bar=False)

    backtest.run()

    assert backtest.strategy["asset"].positions.loc[bars].tolist() == [
        0.0,
        0.0,
        0.0,
        0.0,
        10.0,
    ]
