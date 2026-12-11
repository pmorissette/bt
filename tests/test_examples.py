import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def test_pairs_trading_example_runs():
    path = Path(__file__).resolve().parents[1] / "examples" / "pairs_trading.py"
    spec = importlib.util.spec_from_file_location("pairs_trading_example", path)
    example = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(example)

    result = example.run()

    strategy = result.backtests["PairsStrategy"].strategy
    # Every pairs trade is a child strategy created while the backtest runs.
    assert any(isinstance(child, example.bt.Strategy) for child in strategy.children.values())
    assert np.isfinite(strategy.prices).all()
    # Closed trades return their cash to the parent, which has no external flow after
    # its initial capital, so its price follows its value.
    assert strategy.prices.iloc[-1] == pytest.approx(100.0 * strategy.values.iloc[-1] / strategy.values.iloc[0])


@pytest.fixture
def entry_filter_example():
    path = Path(__file__).resolve().parents[1] / "examples" / "entry_filter_audit.py"
    spec = importlib.util.spec_from_file_location("entry_filter_audit_example", path)
    example = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(example)
    return example


def test_entry_filter_audit_example(entry_filter_example):
    example = entry_filter_example
    result = example.run()
    baseline = example.audit_table(result, "baseline")
    filtered = example.audit_table(result, "filtered")
    assert baseline[["candidate_id", "date", "symbol"]].equals(filtered[["candidate_id", "date", "symbol"]])
    assert baseline["candidate_id"].tolist() == ["entry-A", "entry-B"]
    assert baseline["decision"].tolist() == ["admitted", "slot_full"]
    assert filtered["decision"].tolist() == ["filter_rejected", "admitted"]

    for name, audit, pnl in [("baseline", baseline, 3.0), ("filtered", filtered, 10.0)]:
        transactions = result.get_transactions(name)
        entry = audit.loc[audit["decision"] == "admitted", ["date", "symbol"]]
        assert transactions.loc[transactions["quantity"] > 0].index.tolist() == list(entry.itertuples(index=False, name=None))
        assert transactions["quantity"].tolist() == [1.0, -1.0]
        assert example.realized_pnl(transactions) == pytest.approx(pnl)
        strategy = result.backtests[name].strategy
        assert strategy.values.iloc[-1] - example.INITIAL_CAPITAL == pytest.approx(pnl)


@pytest.mark.parametrize(
    "signal_price, entry_price, decision",
    [
        (100.0, 104.99, "admitted"),
        (100.0, 105.00, "admitted"),
        (100.0, 105.01, "filter_rejected"),
        (10.20, 10.71, "admitted"),
    ],
)
def test_entry_filter_price_limit(entry_filter_example, signal_price, entry_price, decision):
    example = entry_filter_example
    dates = pd.date_range("2025-01-02 10:00", periods=3, freq="min")
    prices = pd.DataFrame({"A": entry_price}, index=dates)
    candidates = {dates[0]: [("entry-A", "A", signal_price)]}
    strategy = example.bt.Strategy("filtered", [example.AuditEntries(candidates, dates[-1], max_gap=0.05)])
    result = example.bt.run(example.bt.Backtest(strategy, prices, progress_bar=False))

    assert example.audit_table(result, "filtered")["decision"].tolist() == [decision]
