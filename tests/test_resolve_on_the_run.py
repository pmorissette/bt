import pandas as pd
import pytest

import bt
from bt import algos


@pytest.mark.parametrize("selected", [[], ["bond"], ["bond", "bond"]])
def test_resolve_on_the_run_without_aliases_on_unmapped_date(selected):
    dates = pd.date_range("2024-01-01", periods=2)
    prices = pd.DataFrame({"bond": [100.0, 101.0]}, index=dates)
    aliases = pd.DataFrame({"otr": ["bond"]}, index=dates[:1])
    strategy = bt.Strategy("strategy")
    strategy.setup(prices, on_the_run=aliases)
    strategy.update(dates[1])
    strategy.temp["selected"] = selected.copy()

    assert algos.ResolveOnTheRun("on_the_run")(strategy)
    assert strategy.temp["selected"] == selected


def test_resolve_on_the_run_requires_mapping_for_selected_alias():
    dates = pd.date_range("2024-01-01", periods=2)
    prices = pd.DataFrame({"bond": [100.0, 101.0]}, index=dates)
    aliases = pd.DataFrame({"otr": ["bond"]}, index=dates[:1])
    strategy = bt.Strategy("strategy")
    strategy.setup(prices, on_the_run=aliases)
    strategy.update(dates[1])
    strategy.temp["selected"] = ["otr"]

    with pytest.raises(KeyError):
        algos.ResolveOnTheRun("on_the_run")(strategy)


@pytest.mark.parametrize("missing", [None, float("nan"), pd.NA])
@pytest.mark.parametrize("include_no_data", [False, True])
@pytest.mark.parametrize("include_negative", [False, True])
def test_resolve_on_the_run_drops_alias_without_security(missing, include_no_data, include_negative):
    dates = pd.date_range("2024-01-01", periods=2)
    prices = pd.DataFrame({"bond_10y": [100.0, 101.0], "bond_30y": [99.0, 98.0], "stock": [10.0, 11.0]}, index=dates)
    aliases = pd.DataFrame({"10y": ["bond_10y", "bond_10y"], "30y": [missing, "bond_30y"]}, index=dates, dtype=object)
    strategy = bt.Strategy("strategy")
    strategy.setup(prices, on_the_run=aliases)
    algo = algos.ResolveOnTheRun("on_the_run", include_no_data=include_no_data, include_negative=include_negative)

    strategy.update(dates[0])
    strategy.temp["selected"] = ["10y", "30y", "stock"]
    assert algo(strategy)
    assert strategy.temp["selected"] == ["bond_10y", "stock"]

    strategy.temp["selected"] = ["30y"]
    assert algo(strategy)
    assert strategy.temp["selected"] == []

    strategy.update(dates[1])
    strategy.temp["selected"] = ["10y", "30y", "stock"]
    assert algo(strategy)
    assert strategy.temp["selected"] == ["bond_10y", "bond_30y", "stock"]
