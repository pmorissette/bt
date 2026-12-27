import pandas as pd

import bt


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
