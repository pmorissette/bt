import importlib.util
from pathlib import Path

import numpy as np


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
