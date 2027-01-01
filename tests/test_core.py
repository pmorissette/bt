from __future__ import division

import copy
import pickle
import random
import warnings

import numpy as np
import pandas as pd
import pytest

from unittest import mock

import bt
from bt.core import Node, StrategyBase, SecurityBase, AlgoStack, Strategy
from bt.core import FixedIncomeStrategy, HedgeSecurity, FixedIncomeSecurity
from bt.core import CouponPayingSecurity, CouponPayingHedgeSecurity
from bt.core import is_zero
from bt.core import CostModel, SqrtCostModel, AlmgrenChrissCostModel


class DeterministicHashString(str):
    """Provide stable hashes that expose unordered universe filtering."""

    def __hash__(self) -> int:
        return "AEBDCZ".index(self)


@pytest.mark.parametrize("security_type", [bt.Security, CouponPayingSecurity])
@pytest.mark.parametrize("add_column", [False, True])
@pytest.mark.parametrize("restore", [lambda node: node, copy.deepcopy, lambda node: pickle.loads(pickle.dumps(node))], ids=["original", "deepcopy", "pickle"])
def test_data_and_history_stay_current_after_numpy_read(security_type, add_column, restore):
    dates = pd.date_range("2020-01-01", periods=3)
    prices = pd.DataFrame({"asset": [100.0, 101.0, 102.0]}, index=dates)
    strategy = Strategy("strategy", children=[security_type("asset")])
    strategy.setup(
        prices,
        bidoffer=prices * 0.001,
        coupons=prices * 0.01,
        cost_long=prices * 0.002,
    )
    strategy.adjust(10000.0)
    strategy.update(dates[0])
    security = strategy["asset"]
    security.transact(10)
    strategy.update(dates[0])
    original = strategy
    strategy = restore(strategy)
    security = strategy["asset"]
    for node in [strategy, security]:
        if add_column:
            node.data["signal"] = 42.0
        node.data.to_numpy()

    strategy.update(dates[1])
    for node in [strategy, security]:
        assert node.values.iloc[-1] == node.value
        assert node.data.loc[dates[1], "value"] == node.value
        if add_column:
            assert (node.data["signal"] == 42.0).all()
        pd.testing.assert_series_equal(node.values, node.data["value"].loc[:dates[1]])
        pd.testing.assert_series_equal(node.notional_values, node.data["notional_value"].loc[:dates[1]])
        pd.testing.assert_series_equal(node.bidoffers_paid, node.data["bidoffer_paid"].loc[:dates[1]])
    pd.testing.assert_series_equal(strategy.prices, strategy.data["price"].loc[:dates[1]])
    pd.testing.assert_series_equal(strategy.cash, strategy.data["cash"])
    pd.testing.assert_series_equal(security.prices, prices["asset"].loc[:dates[1]])
    if isinstance(security, CouponPayingSecurity):
        pd.testing.assert_series_equal(security.coupons, security.data["coupon"].loc[:dates[1]])
        pd.testing.assert_series_equal(security.holding_costs, security.data["holding_cost"].loc[:dates[1]])
    if strategy is not original:
        assert original.now == dates[0]
        assert original.data.loc[dates[1], "value"] == 0.0


@pytest.mark.parametrize("node_type", [Strategy, bt.Security, CouponPayingSecurity])
def test_setup_resets_bidoffer_mode(node_type):
    dates = pd.date_range("2020-01-01", periods=3)
    prices = pd.DataFrame({"asset": [100.0, 101.0, 102.0]}, index=dates)
    node = node_type("asset")
    for enabled in [True, False, True]:
        kwargs = {"coupons": prices * 0.01}
        if enabled:
            kwargs["bidoffer"] = prices * 0.001
        node.setup(prices, **kwargs)
        node.update(dates[0])
        assert node._bidoffer_set == enabled
        assert ("bidoffer_paid" in node.data) == enabled
        if not enabled:
            with pytest.raises(RuntimeError, match="Bid/offer accounting not turned on"):
                node.bidoffers_paid


@pytest.mark.parametrize("restore", [lambda node: node, copy.deepcopy, lambda node: pickle.loads(pickle.dumps(node))], ids=["original", "deepcopy", "pickle"])
def test_security_without_universe_prices_preserves_missing_history(restore):
    dates = pd.date_range("2020-01-01", periods=3)
    security = bt.Security("asset")
    security.setup(pd.DataFrame(index=dates), bidoffer=pd.DataFrame(index=dates))
    security = restore(security)
    assert security.data[["price", "value", "position", "notional_value"]].isna().all().all()

    security.update(dates[1], {"asset": 100.0})
    assert security.prices.name == "price"
    assert security.bidoffers.name == "bidoffer"
    assert pd.isna(security.prices.iloc[0])
    assert security.prices.iloc[-1] == 100.0


def test_node_tree1():
    # Create a regular strategy
    c1 = Node("c1")
    c2 = Node("c2")
    p = Node("p", children=[c1, c2, "c3", "c4"])

    assert "c1" in p.children
    assert "c2" in p.children
    assert p["c1"] != c1
    assert p["c1"] != c2
    c1 = p["c1"]
    c2 = p["c2"]

    assert len(p.children) == 2
    assert p == c1.parent
    assert p == c2.parent
    assert p == c1.root
    assert p == c2.root

    # Create a new parent strategy with a child sub-strategy
    m = Node("m", children=[p, c1])
    p = m["p"]
    mc1 = m["c1"]
    c1 = p["c1"]
    c2 = p["c2"]

    assert len(m.children) == 2
    assert "p" in m.children
    assert "c1" in m.children
    assert mc1 != c1

    assert p.parent == m
    assert len(p.children) == 2
    assert "c1" in p.children
    assert "c2" in p.children
    assert p == c1.parent
    assert p == c2.parent
    assert m == p.root
    assert m == c1.root
    assert m == c2.root

    # Add a new node into the strategy
    c0 = Node("c0", parent=p)
    c0 = p["c0"]
    assert "c0" in p.children
    assert p == c0.parent
    assert m == c0.root
    assert len(p.children) == 3

    # Add a new sub-strategy into the parent strategy
    p2 = Node("p2", children=[c0, c1], parent=m)
    p2 = m["p2"]
    c0 = p2["c0"]
    c1 = p2["c1"]
    assert "p2" in m.children
    assert p2.parent == m
    assert len(p2.children) == 2
    assert "c0" in p2.children
    assert "c1" in p2.children
    assert c0 != p["c0"]
    assert c1 != p["c1"]
    assert p2 == c0.parent
    assert p2 == c1.parent
    assert m == p2.root
    assert m == c0.root
    assert m == c1.root


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("stale", [False, True])
def test_node_registration_preserves_root_stale(nested, stale):
    root = Node("root")
    parent = Node("parent", parent=root) if nested else root
    root.stale = stale

    # Registration changes membership, not the owner's pending update marker.
    child = Node("registered", parent=parent, children=[Node("leaf")])

    assert root.stale is stale
    assert child.root is root
    assert child["leaf"].root is root
    assert Node("independent").stale is False


@pytest.mark.parametrize("nested", [False, True])
def test_strategy_registration_preserves_pending_accounting(nested):
    securities = [bt.Security("held"), bt.Security("next")]
    children = [Strategy("parent", children=securities)] if nested else securities
    root = Strategy("root", children=children)
    root.use_integer_positions(False)
    root.set_commissions(lambda q, p: 7.0 if q else 0.0)
    dates = pd.date_range("2024-01-01", periods=2)
    data = pd.DataFrame({"held": 100.0, "next": 50.0}, index=dates)
    root.setup(data)
    root.adjust(1000.0)
    root.update(dates[0])
    target = root["parent"] if nested else root
    if nested:
        root.allocate(1000.0, "parent")
        root.update(dates[0])

    target.transact(1.0, "held", update=False)
    assert root.stale
    registered = Strategy("registered", parent=target)
    registered.setup_from_parent()

    # Cash 893 plus the 100 holding gives 993, even before an explicit update.
    # Using the stale 1000 instead would buy 9.86 rather than 9.79 shares.
    assert root.value == pytest.approx(993.0)
    target.rebalance(0.5, "next")
    assert target["next"].position == pytest.approx(9.79)
    assert root.value == pytest.approx(986.0)


def test_node_tree2():
    # Just like test_node_tree1, but using the dictionary constructor
    c = Node("template")
    p = Node("p", children={"c1": c, "c2": c, "c3": "", "c4": ""})
    assert "c1" in p.children
    assert "c2" in p.children
    assert p["c1"] != c
    assert p["c1"] != c
    c1 = p["c1"]
    c2 = p["c2"]

    assert len(p.children) == 2
    assert c1.name == "c1"
    assert c2.name == "c2"
    assert p == c1.parent
    assert p == c2.parent
    assert p == c1.root
    assert p == c2.root


def test_node_tree3():
    c1 = Node("c1")
    c2 = Node("c1")  # Same name!
    raised = False
    try:
        p = Node("p", children=[c1, c2, "c3", "c4"])
    except ValueError:
        raised = True
    assert raised

    raised = False
    try:
        p = Node("p", children=["c1", "c1"])
    except ValueError:
        raised = True
    assert raised

    c1 = Node("c1")
    c2 = Node("c2")
    p = Node("p", children=[c1, c2, "c3", "c4"])
    raised = False
    try:
        Node("c1", parent=p)
    except ValueError:
        raised = True
    assert raised

    # This does not raise, as it's just providing an implementation of 'c3',
    # which had been declared earlier
    c3 = Node("c3", parent=p)
    assert "c3" in p.children


def test_integer_positions():
    c1 = Node("c1")
    c2 = Node("c2")
    c1.integer_positions = False
    p = Node("p", children=[c1, c2])
    c1 = p["c1"]
    c2 = p["c2"]
    assert p.integer_positions
    assert c1.integer_positions
    assert c2.integer_positions

    p.use_integer_positions(False)
    assert not p.integer_positions
    assert not c1.integer_positions
    assert not c2.integer_positions

    c3 = Node("c3", parent=p)
    c3 = p["c3"]
    assert not c3.integer_positions

    p2 = Node("p2", children=[p])
    p = p2["p"]
    c1 = p["c1"]
    c2 = p["c2"]
    assert p2.integer_positions
    assert p.integer_positions
    assert c1.integer_positions
    assert c2.integer_positions


def test_strategybase_tree():
    s1 = SecurityBase("s1")
    s2 = SecurityBase("s2")
    s = StrategyBase("p", [s1, s2])

    s1 = s["s1"]
    s2 = s["s2"]

    assert len(s.children) == 2
    assert "s1" in s.children
    assert "s2" in s.children
    assert s == s1.parent
    assert s == s2.parent


def test_node_members():
    s1 = SecurityBase("s1")
    s2 = SecurityBase("s2")
    s = StrategyBase("p", [s1, s2])

    s1 = s["s1"]
    s2 = s["s2"]

    actual = s.members
    assert len(actual) == 3
    assert s1 in actual
    assert s2 in actual
    assert s in actual

    actual = s1.members
    assert len(actual) == 1
    assert s1 in actual

    actual = s2.members
    assert len(actual) == 1
    assert s2 in actual


def test_node_to_dot_preserves_repeated_names():
    """The two SPY leaves belong to different sleeves and neither is the root."""
    tree = Strategy("SPY", children=[Strategy(name, children=[bt.Security("SPY")]) for name in ("left", "right")])
    graph = tree.to_dot()
    assert graph == copy.deepcopy(tree).to_dot()
    assert graph == f"digraph {{\n{tree.to_dot(False)}\n}}"

    # Follow the edges by ID so repeated labels cannot hide a shared leaf.
    lines = [line.strip() for line in graph.splitlines()[1:-1]]
    labels = dict(line.split(" ", 1) for line in lines if " -> " not in line)
    edges = [line.split(" -> ") for line in lines if " -> " in line]
    assert len(labels) == 5
    assert len(edges) == 4
    root = next(parent for parent, child in edges if labels[child] == '[label="left"]')
    assert labels[root] == '[label="SPY"]'
    sleeves = {child for parent, child in edges if parent == root}
    assert {labels[key] for key in sleeves} == {'[label="left"]', '[label="right"]'}
    leaves = {child for parent, child in edges if parent in sleeves}
    assert len(leaves) == 2
    assert root not in leaves
    assert all(labels[leaf] == '[label="SPY"]' for leaf in leaves)
    for sleeve in sleeves:
        assert sum(parent == sleeve for parent, _ in edges) == 1


def test_node_to_dot_preserves_isolated_escaped_label():
    """A lone node needs a declaration, and a literal backslash must not expand as a DOT escape."""
    tree = Strategy(r'fund "A" \N')
    body = tree.to_dot(False)
    assert tree.to_dot() == f"digraph {{\n{body}\n}}"
    assert body.strip().endswith(r'[label="fund \"A\" \\N"]')


def test_node_to_dot_escapes_nul_in_label():
    assert "\x00" not in Strategy("fund\x00").to_dot()


def test_node_to_dot_exports_a_shallow_copy_of_a_branch():
    tree = Strategy("fund", children=[Strategy("sleeve", children=[bt.Security("SPY")])])
    branch = tree["sleeve"]
    assert copy.copy(branch).to_dot() == branch.to_dot()


def test_node_to_dot_distinguishes_fragments_from_different_trees():
    left = Strategy("left", children=[bt.Security("SPY")])
    right = Strategy("right", children=[bt.Security("SPY")])
    declarations = [line.strip().split()[0] for tree in (left, right) for line in tree.to_dot(False).splitlines() if "[label=" in line]
    assert len(set(declarations)) == 4


def test_node_to_dot_preserves_child_overrides():
    class StyledSecurity(bt.Security):
        def to_dot(self, root=True):
            return super().to_dot(root) + "\n\t// custom child output"

    tree = Strategy("fund", children=[StyledSecurity("SPY")])
    assert "// custom child output" in tree.to_dot()


def test_node_to_dot_connects_child_with_custom_declaration():
    class StyledSecurity(bt.Security):
        def to_dot(self, root=True):
            return '\t"SPY" [color=red]'

    tree = Strategy("fund", children=[StyledSecurity("SPY")])
    assert ' -> "SPY"\n' in tree.to_dot()


def test_node_to_dot_keeps_ids_short_for_long_names():
    tree = Strategy("fund", children=[bt.Security("x" * 10000)])
    edge = next(line.strip() for line in tree.to_dot().splitlines() if " -> " in line)
    assert len(edge) < 256


def test_node_to_dot_distinguishes_renamed_siblings():
    tree = Strategy("fund", children=[bt.Security("SPY"), bt.Security("QQQ")])
    tree["QQQ"].name = "SPY"
    leaves = {line.partition(" -> ")[2] for line in tree.to_dot().splitlines() if " -> " in line}
    assert len(leaves) == 2


def test_node_full_name():
    s1 = SecurityBase("s1")
    s2 = SecurityBase("s2")
    s = StrategyBase("p", [s1, s2])

    # we cannot access s1 and s2 directly since they are copied
    # we must therefore access through s
    assert s.full_name == "p"
    assert s["s1"].full_name == "p>s1"
    assert s["s2"].full_name == "p>s2"


def test_security_setup_prices():
    c1 = SecurityBase("c1")
    c2 = SecurityBase("c2")
    s = StrategyBase("p", [c1, c2])

    c1 = s["c1"]
    c2 = s["c2"]

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100)
    data.loc[dts[0], "c1"] = 105
    data.loc[dts[0], "c2"] = 95

    s.setup(data)

    i = 0
    s.update(dts[i], data.loc[dts[i]])

    assert c1.price == 105
    assert len(c1.prices) == 1
    assert c1.prices.iloc[0] == 105

    assert c2.price == 95
    assert len(c2.prices) == 1
    assert c2.prices.iloc[0] == 95

    # now with setup
    c1 = SecurityBase("c1")
    c2 = SecurityBase("c2")
    s = StrategyBase("p", [c1, c2])
    c1 = s["c1"]
    c2 = s["c2"]

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100)
    data.loc[dts[0], "c1"] = 105
    data.loc[dts[0], "c2"] = 95

    s.setup(data)

    i = 0
    s.update(dts[i], data.loc[dts[i]])

    assert c1.price == 105
    assert len(c1.prices) == 1
    assert c1.prices.iloc[0] == 105

    assert c2.price == 95
    assert len(c2.prices) == 1
    assert c2.prices.iloc[0] == 95


def test_strategybase_tree_setup():
    c1 = SecurityBase("c1")
    c2 = SecurityBase("c2")
    s = StrategyBase("p", [c1, c2])

    c1 = s["c1"]
    c2 = s["c2"]

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100)
    data.loc[dts[1], "c1"] = 105
    data.loc[dts[1], "c2"] = 95

    s.setup(data)

    assert len(s.data) == 3
    assert len(c1.data) == 3
    assert len(c2.data) == 3

    assert len(s._prices) == 3
    assert len(c1._prices) == 3
    assert len(c2._prices) == 3

    assert len(s._values) == 3
    assert len(c1._values) == 3
    assert len(c2._values) == 3


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("dtype, capital", [(np.float16, 2048.0), (np.float32, 100000000.0), (np.float64, 100000000.0), (float, 100000000.0)])
def test_numpy_capital_flows_preserve_precision(dtype, capital, nested):
    dates = pd.date_range("2020-01-01", periods=2)
    root = StrategyBase("root", [StrategyBase("leaf")] if nested else [])
    root.setup(pd.DataFrame({"asset": [100.0, 100.0]}, index=dates))
    target = root["leaf"] if nested else root
    target.adjust(dtype(capital))
    root.update(dates[0])
    root.update(dates[1])
    target.adjust(dtype(1))
    target.adjust(dtype(1))
    root.update(dates[1])

    # Each input is exact in its own dtype; adding it must not narrow the ledger.
    assert float(target.capital) == capital + 2.0
    assert float(root.value) == capital + 2.0
    assert target.flows.sum() == capital + 2.0
    assert root.flows.sum() == capital + 2.0


@pytest.mark.parametrize("via_parent", [False, True])
@pytest.mark.parametrize("delta", [-1, 1])
@pytest.mark.parametrize("dtype, capital", [(np.float16, 2048.0), (np.float32, 100000000.0), (np.float64, 100000000.0), (float, 100000000.0)])
def test_numpy_internal_allocations_preserve_flows(dtype, capital, delta, via_parent):
    dates = pd.date_range("2020-01-01", periods=2)
    root = StrategyBase("root", [StrategyBase("leaf")])
    root.setup(pd.DataFrame({"asset": [100.0, 100.0]}, index=dates))
    root.adjust(2 * capital)
    root.update(dates[0])
    root.update(dates[1])
    leaf = root["leaf"]
    if via_parent:
        root.allocate(dtype(capital), child="leaf", update=False)
        root.allocate(dtype(delta), child="leaf", update=False)
    else:
        leaf.allocate(dtype(capital), update=False)
        leaf.allocate(dtype(delta), update=False)
    root.update(dates[1])

    # An internal transfer is a flow for the sleeve, but changes no root wealth.
    transferred = capital + delta
    assert float(leaf.capital) == transferred
    assert leaf.flows.iloc[-1] == transferred
    assert root.capital == 2 * capital - transferred
    assert root.value == 2 * capital
    assert root.flows.iloc[-1] == 0.0
    assert leaf.price == 100.0


@pytest.mark.parametrize("method", ["allocate", "transact"])
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("dtype, amount", [(np.float16, 2048.0), (np.float32, 100000000.0), (np.float64, 100000000.0), (float, 100000000.0)])
def test_numpy_weighted_transfers_preserve_precision(dtype, amount, sign, method):
    dates = pd.date_range("2020-01-01", periods=2)
    leaf = bt.FixedIncomeStrategy("leaf", children=[bt.FixedIncomeSecurity("a"), bt.FixedIncomeSecurity("b")])
    root = bt.FixedIncomeStrategy("root", children=[leaf])
    root.use_integer_positions(False)
    root.setup(pd.DataFrame(1.0, index=dates, columns=["a", "b"]))
    capital = 4 * amount + 1000.0
    root.adjust(capital)
    root.update(dates[0])
    root.allocate(3.0, "leaf")
    leaf = root["leaf"]
    leaf.transact(1.0, "a")
    leaf.transact(2.0, "b")
    root.update(dates[0])
    root.update(dates[1])

    transferred = sign * amount
    getattr(leaf, method)(dtype(transferred))
    root.update(dates[1])

    # The one-third/two-thirds split must retain double-precision quantities.
    np.testing.assert_allclose([leaf["a"].position, leaf["b"].position], [1.0 + transferred / 3.0, 2.0 + transferred * 2.0 / 3.0], rtol=1e-15, atol=1e-10)
    flow = transferred if method == "allocate" else 0.0
    assert leaf.capital == pytest.approx(flow - transferred, rel=0, abs=1e-7)
    assert root.capital == capital - 3.0 - flow
    assert root.value == pytest.approx(capital, rel=0, abs=1e-7)
    assert leaf.flows.iloc[-1] == flow
    assert root.flows.iloc[-1] == 0.0


@pytest.mark.parametrize("price_type", [np.float16, np.float32])
@pytest.mark.parametrize("amount_type, amount", [(np.float16, 2048.0), (np.float32, 100000000.0), (np.float64, 100000000.0), (float, 100000000.0)])
def test_numpy_cash_allocations_preserve_derived_quantities(amount_type, amount, price_type):
    dates = pd.date_range("2020-01-01", periods=2)
    price, multiplier = price_type(100.01), price_type(2.0)
    root = StrategyBase("root", [SecurityBase("asset", multiplier=multiplier)])
    root.use_integer_positions(False)
    root.setup(pd.DataFrame({"asset": np.array([price, price], dtype=price_type)}, index=dates))
    capital = 1000000000.0
    root.adjust(capital)
    root.update(dates[0])

    security = root["asset"]
    security.allocate(amount_type(amount))
    root.update(dates[0])

    expected_quantity = amount / (float(price) * float(multiplier))
    assert float(security.position) == pytest.approx(expected_quantity, rel=1e-15)
    assert float(security.outlay(security.position)[0]) == pytest.approx(amount, rel=1e-15)
    assert float(root.capital) == pytest.approx(capital - amount, rel=0, abs=1e-7)
    assert float(root.value) == capital


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("dtype, shares", [(np.float16, 2048.0), (np.float32, 16777216.0), (np.float64, 16777216.0), (float, 16777216.0)])
def test_numpy_orders_preserve_position_precision(dtype, shares, sign):
    dates = pd.date_range("2020-01-01", periods=2)
    prices = pd.DataFrame({"asset": [100.0, 100.0]}, index=dates)
    root = StrategyBase("root", [SecurityBase("asset")])
    root.setup(prices)
    capital = shares * 100.0 + 10000.0
    root.adjust(capital)
    root.update(dates[0])
    security = root["asset"]
    security.transact(dtype(sign * shares))
    security.transact(dtype(sign))
    root.update(dates[1])

    expected_position = sign * (shares + 1.0)
    assert float(security.position) == expected_position
    assert root.capital == capital - expected_position * 100.0
    assert root.value == capital


@pytest.mark.parametrize("delta", [-1, 1])
@pytest.mark.parametrize("quantity_type", [np.float32, float])
@pytest.mark.parametrize("split_dtype", ["float32", "Float32"])
def test_numpy_split_positions_preserve_subsequent_trades(split_dtype, quantity_type, delta):
    dates = pd.date_range("2020-01-01", periods=2)
    shares, capital = 2**24, 2**31
    root = bt.Strategy("root", children=[bt.Security("asset")])
    root.setup(pd.DataFrame({"asset": [100.0, 50.0]}, index=dates))
    root.adjust(float(capital))
    root.update(dates[0])
    security = root["asset"]
    security.transact(float(shares))
    root.update(dates[0])
    root.update(dates[1])
    splits = pd.DataFrame({"asset": pd.Series([2.0], index=dates[1:], dtype=split_dtype)})
    assert bt.algos.CorporateActions(pd.DataFrame(), splits)(root)
    root.update(dates[1])

    security.transact(quantity_type(delta))
    root.update(dates[1])

    # The exact split preserves wealth; paying for a share must change the holding.
    assert float(security.position) == 2 * shares + delta
    assert float(root.capital) == capital - shares * 100 - delta * 50
    assert float(root.value) == capital


@pytest.mark.parametrize("capital, quantity, fee", [(1000.0, 1.0, np.float16(0.01)), (100000010.0, 1000000.0, np.float32(1.0))])
def test_numpy_commission_is_charged_in_full(capital, quantity, fee):
    dates = pd.date_range("2020-01-01", periods=2)
    prices = pd.DataFrame({"asset": [100.0, 100.0]}, index=dates)
    observations = []

    class Trade(bt.Algo):
        def __call__(self, target):
            target.transact(quantity, "asset")
            return True

    def commission(q, price):
        observations.append((q, price))
        return fee

    strategy = bt.Strategy("strategy", [bt.algos.RunOnce(), Trade()])
    backtest = bt.Backtest(strategy, prices, initial_capital=capital, commissions=commission)
    backtest.run()
    expected_cash = capital - quantity * 100.0 - float(fee)

    assert observations == [(quantity, 100.0)]
    assert backtest.strategy["asset"].position == quantity
    assert backtest.strategy.fees.sum() == float(fee)
    assert backtest.strategy.capital == expected_cash
    assert backtest.strategy.value == capital - float(fee)


@pytest.mark.parametrize("custom_price", [False, True])
@pytest.mark.parametrize("sign", [1, -1])
def test_numpy_outlay_preserves_price_and_spread_precision(custom_price, sign):
    dates = pd.date_range("2020-01-01", periods=2)
    price, spread, execution_price = np.float32(100.01), np.float32(0.1), np.float32(100.02)
    multiplier, quantity, fee = np.float32(10.0), np.float32(sign * 1000000.0), np.float16(0.01)
    root = StrategyBase("root", [SecurityBase("asset", multiplier=multiplier)])
    root.setup(pd.DataFrame({"asset": [price, price]}, index=dates), bidoffer=pd.DataFrame({"asset": [spread, spread]}, index=dates))
    root.set_commissions(lambda q, p: fee)
    root.adjust(2000000000.0)
    root.update(dates[0])
    security = root["asset"]
    full_outlay, outlay, returned_fee, bidoffer = security.outlay(quantity, p=execution_price if custom_price else None)

    # Reconstruct money from the supplied quote units, without NumPy promotion.
    q, mark, mult = float(quantity), float(price), float(multiplier)
    if custom_price:
        expected_outlay = q * float(execution_price) * mult
        expected_spread = q * (float(execution_price) - mark) * mult
    else:
        expected_spread = abs(q) * 0.5 * float(spread) * mult
        expected_outlay = q * mark * mult + expected_spread
    # Separate equivalent floating-point expressions may differ by one ulp.
    tolerance = 2 * np.finfo(float).eps
    assert float(bidoffer) == pytest.approx(expected_spread, rel=tolerance)
    assert float(outlay) == pytest.approx(expected_outlay, rel=tolerance)
    assert float(returned_fee) == float(fee)
    assert float(full_outlay) == pytest.approx(expected_outlay + float(fee), rel=tolerance)


@pytest.mark.parametrize(
    ("quote", "multiplier", "mark", "expected_price"),
    [
        pytest.param(np.float16(300), np.float16(300), 250, 90_000, id="product-overflow"),
        pytest.param(np.float16(0), 100_000.0, 1, 0, id="zero-quote"),
        pytest.param(100_000.0, np.float16(0), 1, 0, id="zero-multiplier"),
    ],
)
def test_narrow_custom_fill_passes_finite_commission_price(quote, multiplier, mark, expected_price):
    dates = pd.date_range("2020-01-01", periods=2)
    prices = pd.DataFrame({"asset": float(mark)}, index=dates)
    calls = []

    class Trade(bt.Algo):
        def __call__(self, target):
            target["asset"].transact(2, price=quote)
            return True

    def commission(quantity, price):
        calls.append((quantity, price))
        return abs(quantity) * float(price) / 1_000

    strategy = bt.Strategy("strategy", [bt.algos.RunOnce(), Trade()], children=[bt.Security("asset", multiplier=multiplier)])
    backtest = bt.Backtest(strategy, prices, commissions=commission, additional_data={"bidoffer": prices * 0})
    with np.errstate(over="raise", invalid="raise"):
        backtest.run()

    fee = 2 * expected_price / 1_000
    marked_value = 2 * mark * float(multiplier)
    cash = 1_000_000 - 2 * expected_price - fee
    assert calls == [(2, expected_price)]
    assert backtest.strategy["asset"].position == 2
    assert backtest.strategy.fees.sum() == fee
    assert backtest.strategy.bidoffers_paid.sum() == 2 * expected_price - marked_value
    assert backtest.strategy.capital == cash
    assert backtest.strategy.value == cash + marked_value


def test_narrow_custom_fill_with_numpy_integer_multiplier():
    quote = np.float32(2e38)
    dates = pd.date_range("2024-01-01", periods=2)
    strategy = bt.Strategy("s", children=[bt.Security("a", multiplier=np.int8(2))])
    strategy.setup(pd.DataFrame({"a": 1.0}, index=dates))
    strategy.update(dates[0])
    strategy.set_commissions(lambda quantity, price: price / 1_000)

    with np.errstate(over="raise", invalid="raise"):
        full_outlay, outlay, fee, _ = strategy["a"].outlay(1.0, p=quote)

    expected_price = float(quote) * 2
    assert outlay == pytest.approx(expected_price)
    assert fee == pytest.approx(expected_price / 1_000)
    assert full_outlay == pytest.approx(expected_price + expected_price / 1_000)


def test_strategybase_tree_adjust():
    c1 = SecurityBase("c1")
    c2 = SecurityBase("c2")
    s = StrategyBase("p", [c1, c2])

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100)
    data.loc[dts[1], "c1"] = 105
    data.loc[dts[1], "c2"] = 95

    s.setup(data)

    s.adjust(1000)

    assert s.capital == 1000
    assert s.value == 1000
    assert c1.value == 0
    assert c2.value == 0
    assert c1.weight == 0
    assert c2.weight == 0

    s.update(dts[0])
    assert s.flows[dts[0]] == 1000


@pytest.mark.parametrize("amount", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("strategy_type", [StrategyBase, FixedIncomeStrategy])
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("through_algo", [False, True])
def test_strategybase_rejects_nonfinite_capital_flow(
    amount, strategy_type, nested, through_algo
):
    dates = pd.date_range("2024-01-01", periods=2)
    data = pd.DataFrame({"asset": [100.0, 100.0]}, index=dates)
    children = [strategy_type("leaf")] if nested else []
    root = strategy_type("root", children=children)
    root.setup(data)
    root.adjust(1000.0)
    root.update(dates[0])
    root.update(dates[1])
    root.adjust(0.0)
    target = root["leaf"] if nested else root

    # Snapshot the whole tree, including ancestor histories and paper portfolios.
    # The guard must precede fee/flow writes even when the root is already stale.
    before = pickle.dumps(root)
    with pytest.raises(ValueError, match="Capital flow amount must be finite"):
        if through_algo:
            bt.algos.CapitalFlow(amount)(target)
        else:
            target.adjust(amount, update=False, fee=1.0)
    assert pickle.dumps(root) == before


@pytest.mark.parametrize("amount", [100.0, -100.0, 0.0, np.float32(0.5), np.float64(-0.5)])
def test_strategybase_adjust_propagates_external_flow_to_ancestors(amount):
    dates = pd.date_range("2024-01-01", periods=2)
    data = pd.DataFrame({"asset": [100.0, 100.0]}, index=dates)
    root = StrategyBase(
        "root",
        [StrategyBase("child", [StrategyBase("leaf")])],
    )
    child = root["child"]
    leaf = child["leaf"]
    root.setup(data)
    root.adjust(1000.0)
    root.update(dates[0])
    root.update(dates[1])

    leaf.adjust(amount)
    root.update(dates[1])

    # Every value-owning ancestor needs the external flow in its return denominator.
    for strategy in (root, child, leaf):
        assert strategy.flows.loc[dates[1]] == amount
        assert strategy.price == pytest.approx(100.0)
    assert root.value == pytest.approx(1000.0 + amount)
    assert child.value == pytest.approx(amount)
    assert leaf.value == pytest.approx(amount)


def test_fixed_income_adjust_propagates_external_flow_to_ancestors():
    dates = pd.date_range("2024-01-01", periods=2)
    data = pd.DataFrame({"asset": [100.0, 100.0]}, index=dates)
    root = FixedIncomeStrategy(
        "root",
        children=[FixedIncomeStrategy("child")],
    )
    root.setup(data)
    child = root["child"]
    root.update(dates[0])
    root.update(dates[1])

    child.adjust(100.0)
    root.update(dates[1])

    # Additive P&L must also remain neutral when the flow enters a child sleeve.
    assert root.flows.loc[dates[1]] == 100.0
    assert child.flows.loc[dates[1]] == 100.0
    assert root.price == pytest.approx(100.0)
    assert child.price == pytest.approx(100.0)


def test_strategybase_adjust_does_not_propagate_non_flow():
    dates = pd.date_range("2024-01-01", periods=2)
    data = pd.DataFrame({"asset": [100.0, 100.0]}, index=dates)
    root = StrategyBase("root", [StrategyBase("child")])
    root.setup(data)
    child = root["child"]
    root.adjust(1000.0)
    root.update(dates[0])
    child.allocate(500.0)
    root.update(dates[0])
    root.update(dates[1])

    child.adjust(100.0, flow=False)
    root.update(dates[1])

    # A non-flow change in a sleeve remains genuine performance at the root.
    assert child.flows.loc[dates[1]] == 0.0
    assert root.flows.loc[dates[1]] == 0.0
    assert root.value == pytest.approx(1100.0)
    assert root.price == pytest.approx(110.0)


@pytest.mark.parametrize(
    "strategy_type, pnl, expected_price",
    [(Strategy, 10.0, 101.0), (FixedIncomeStrategy, 10.0, 102.0), (Strategy, -10.0, 99.0), (FixedIncomeStrategy, -10.0, 98.0)],
)
def test_return_when_cash_flow_offsets_pnl(strategy_type, pnl, expected_price):
    dates = pd.date_range("2024-01-01", periods=2)
    strategy = strategy_type("portfolio")
    strategy.setup(pd.DataFrame({"asset": 100.0}, index=dates))
    strategy.adjust(1000.0)
    strategy.update(dates[0])
    strategy.transact(5, "asset")
    strategy.update(dates[0])
    strategy.update(dates[1])

    # Withdraw a dividend or deposit enough to cover a fee.
    strategy.adjust(pnl, flow=False)
    strategy.adjust(-pnl)
    strategy.update(dates[1])

    assert strategy.value == 1000.0
    assert strategy.notional_value == 500.0
    assert strategy.flows.iloc[-1] == -pnl
    assert strategy.price == pytest.approx(expected_price)
    assert strategy.prices.iloc[-1] == pytest.approx(expected_price)

    # Reversing both adjustments brings the day's net flow back to zero.
    strategy.adjust(-pnl, flow=False)
    strategy.adjust(pnl)
    strategy.update(dates[1])
    assert strategy.flows.iloc[-1] == 0.0
    assert strategy.price == pytest.approx(100.0)
    assert strategy.prices.iloc[-1] == pytest.approx(100.0)


def test_strategybase_tree_update():
    c1 = SecurityBase("c1")
    c2 = SecurityBase("c2")
    s = StrategyBase("p", [c1, c2])
    c1 = s["c1"]
    c2 = s["c2"]

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100)
    data.loc[dts[1], "c1"] = 105
    data.loc[dts[1], "c2"] = 95

    s.setup(data)

    i = 0
    s.update(dts[i], data.loc[dts[i]])

    assert c1.price == 100
    assert c2.price == 100

    i = 1
    s.update(dts[i], data.loc[dts[i]])

    assert c1.price == 105
    assert c2.price == 95

    i = 2
    s.update(dts[i], data.loc[dts[i]])

    assert c1.price == 100
    assert c2.price == 100


def test_update_fails_if_price_is_nan_and_position_open():
    c1 = SecurityBase("c1")

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1"], data=100)
    data.loc[dts[1], "c1"] = np.nan

    c1.setup(data)

    i = 0
    # mock in position
    c1._position = 100
    c1.update(dts[i], data.loc[dts[i]])

    # test normal case - position & non-nan price
    assert c1._value == 100 * 100

    i = 1
    # this should fail, because we have non-zero position, and price is nan, so
    # bt has no way of updating the _value
    try:
        c1.update(dts[i], data.loc[dts[i]])
        assert False
    except Exception as e:
        assert str(e).startswith("Position is open")

    # on the other hand, if position was 0, this should be fine, and update
    # value to 0
    c1._position = 0
    c1.update(dts[i], data.loc[dts[i]])
    assert c1._value == 0


# Cross both price-ingestion paths with each distinct rejection mechanism.
@pytest.mark.parametrize(
    ("invalid_price", "position", "multiplier", "message"),
    [
        pytest.param(np.inf, 0.0, 1.0, "Price is infinite", id="positive-infinity-closed"),
        pytest.param(-np.inf, 100.0, 1.0, "Price is infinite", id="negative-infinity-long"),
        pytest.param(np.inf, -100.0, 1.0, "Price is infinite", id="positive-infinity-short"),
        pytest.param(np.nan, 100.0, 1.0, "Position is open", id="nan-long"),
        pytest.param(np.nan, -100.0, 1.0, "Position is open", id="nan-short"),
        pytest.param(np.finfo(float).max, 1.0, 2.0, "non-finite value", id="overflow-long"),
        pytest.param(np.finfo(float).max, -1.0, 2.0, "non-finite value", id="overflow-short"),
    ],
)
@pytest.mark.parametrize("price_source", ["setup", "update"])
def test_update_rejects_nonfinite_price_or_value_before_state_mutation(
    invalid_price,
    position,
    multiplier,
    message,
    price_source,
):
    dates = pd.date_range("2010-01-01", periods=2)
    if price_source == "setup":
        universe = pd.DataFrame({"asset": [100.0, invalid_price]}, index=dates)
        updates = [None, None]
    else:
        universe = pd.DataFrame(index=dates)
        updates = [{"asset": 100.0}, {"asset": invalid_price}]

    security = SecurityBase("asset", multiplier=multiplier)
    security.setup(universe)
    security._position = position
    security.update(dates[0], updates[0])

    # Snapshot every update-owned state surface to prove rejection is atomic.
    state = (
        security.now,
        security._price,
        security._value,
        security._notl_value,
        security._last_pos,
        security._needupdate,
        security.data.copy(deep=True),
        security._prices.copy(deep=True),
    )

    with pytest.raises(ValueError, match=message), np.errstate(all="raise"):
        security.update(dates[1], updates[1])

    assert security.now == state[0]
    assert security._price == state[1]
    assert security._value == state[2]
    assert security._notl_value == state[3]
    assert security._last_pos == state[4]
    assert security._needupdate == state[5]
    pd.testing.assert_frame_equal(security.data, state[6])
    pd.testing.assert_series_equal(security._prices, state[7])


# Preserve the established missing-price behavior when no position is held.
@pytest.mark.parametrize("price_source", ["setup", "update"])
def test_update_accepts_nan_price_for_zero_position(price_source):
    dates = pd.date_range("2010-01-01", periods=2)
    if price_source == "setup":
        universe = pd.DataFrame({"asset": [100.0, np.nan]}, index=dates)
        updates = [None, None]
    else:
        universe = pd.DataFrame(index=dates)
        updates = [{"asset": 100.0}, {"asset": np.nan}]

    security = SecurityBase("asset")
    security.setup(universe)
    security.update(dates[0], updates[0])
    security.update(dates[1], updates[1])

    assert security.now == dates[1]
    assert np.isnan(security._price)
    assert security._value == 0.0
    assert security._positions.loc[dates[1]] == 0.0
    assert np.isnan(security._prices.loc[dates[1]])


@pytest.mark.parametrize("dtype", ["Float32", "Float64", "Int64", "UInt64"])
def test_security_nullable_prices_preserve_missing_price_validation(dtype):
    dates = pd.date_range("2024-01-01", periods=3)
    prices = pd.DataFrame({"asset": [None, 100, None]}, index=dates, dtype=dtype)
    original = prices.copy(deep=True)
    security = SecurityBase("asset")
    security.setup(prices)
    security.update(dates[0])

    assert np.isnan(security.price)
    assert security.value == 0.0
    security.update(dates[1])
    assert security.price == 100.0

    # The same missing observation must still reject an open position before mutation.
    security._position = 10.0
    history = security.data.copy(deep=True)
    with pytest.raises(ValueError, match="Position is open"):
        security.update(dates[2])
    assert security.now == dates[1]
    assert security.price == 100.0
    assert security.position == 10.0
    pd.testing.assert_frame_equal(security.data, history)
    pd.testing.assert_frame_equal(prices, original)


def test_strategybase_tree_allocate():
    c1 = SecurityBase("c1")
    c2 = SecurityBase("c2")
    s = StrategyBase("p", [c1, c2])

    c1 = s["c1"]
    c2 = s["c2"]

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100)
    data.loc[dts[1], "c1"] = 105
    data.loc[dts[1], "c2"] = 95

    s.setup(data)

    i = 0
    s.update(dts[i], data.loc[dts[i]])

    s.adjust(1000)
    # since children have w == 0 this should stay in s
    s.allocate(1000)

    assert s.value == 1000
    assert s.capital == 1000
    assert c1.value == 0
    assert c2.value == 0

    # now allocate directly to child
    c1.allocate(500)

    assert c1.position == 5
    assert c1.value == 500
    assert s.capital == 1000 - 500
    assert s.value == 1000
    assert c1.weight == pytest.approx(500.0 / 1000)
    assert c2.weight == 0


def test_strategybase_tree_allocate_child_from_strategy():
    c1 = SecurityBase("c1")
    c2 = SecurityBase("c2")
    s = StrategyBase("p", [c1, c2])
    c1 = s["c1"]
    c2 = s["c2"]

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100)
    data.loc[dts[1], "c1"] = 105
    data.loc[dts[1], "c2"] = 95

    s.setup(data)

    i = 0
    s.update(dts[i], data.loc[dts[i]])

    s.adjust(1000)
    # since children have w == 0 this should stay in s
    s.allocate(1000)

    assert s.value == 1000
    assert s.capital == 1000
    assert c1.value == 0
    assert c2.value == 0

    # now allocate to c1
    s.allocate(500, "c1")

    assert c1.position == 5
    assert c1.value == 500
    assert s.capital == 1000 - 500
    assert s.value == 1000
    assert c1.weight == pytest.approx(500.0 / 1000)
    assert c2.weight == 0


def test_strategybase_tree_allocate_level2():
    c1 = SecurityBase("c1")
    c12 = copy.deepcopy(c1)
    c2 = SecurityBase("c2")
    c22 = copy.deepcopy(c2)
    s1 = StrategyBase("s1", [c1, c2])
    s2 = StrategyBase("s2", [c12, c22])
    m = StrategyBase("m", [s1, s2])

    s1 = m["s1"]
    s2 = m["s2"]

    c1 = s1["c1"]
    c2 = s1["c2"]
    c12 = s2["c1"]
    c22 = s2["c2"]

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100)
    data.loc[dts[1], "c1"] = 105
    data.loc[dts[1], "c2"] = 95

    m.setup(data)

    i = 0
    m.update(dts[i], data.loc[dts[i]])

    m.adjust(1000)
    # since children have w == 0 this should stay in s
    m.allocate(1000)

    assert m.value == 1000
    assert m.capital == 1000
    assert s1.value == 0
    assert s2.value == 0
    assert c1.value == 0
    assert c2.value == 0

    # now allocate directly to child
    s1.allocate(500)

    assert s1.value == 500
    assert m.capital == 1000 - 500
    assert m.value == 1000
    assert s1.weight == pytest.approx(500.0 / 1000)
    assert s2.weight == 0

    # now allocate directly to child of child
    c1.allocate(200)

    assert s1.value == 500
    assert s1.capital == 500 - 200
    assert c1.value == 200
    assert c1.weight == pytest.approx(200.0 / 500)
    assert c1.position == 2

    assert m.capital == 1000 - 500
    assert m.value == 1000
    assert s1.weight == pytest.approx(500.0 / 1000)
    assert s2.weight == 0

    assert c12.value == 0


def test_strategybase_tree_allocate_long_short():
    c1 = SecurityBase("c1")
    c2 = SecurityBase("c2")
    s = StrategyBase("p", [c1, c2])

    c1 = s["c1"]
    c2 = s["c2"]

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100)
    data.loc[dts[1], "c1"] = 105
    data.loc[dts[1], "c2"] = 95

    s.setup(data)

    i = 0
    s.update(dts[i], data.loc[dts[i]])

    s.adjust(1000)
    c1.allocate(500)

    assert c1.position == 5
    assert c1.value == 500
    assert c1.weight == pytest.approx(500.0 / 1000)
    assert s.capital == 1000 - 500
    assert s.value == 1000

    c1.allocate(-200)

    assert c1.position == 3
    assert c1.value == 300
    assert c1.weight == pytest.approx(300.0 / 1000)
    assert s.capital == 1000 - 500 + 200
    assert s.value == 1000

    c1.allocate(-400)

    assert c1.position == -1
    assert c1.value == -100
    assert c1.weight == pytest.approx(-100.0 / 1000)
    assert s.capital == 1000 - 500 + 200 + 400
    assert s.value == 1000

    # close up
    c1.allocate(-c1.value)

    assert c1.position == 0
    assert c1.value == 0
    assert c1.weight == 0
    assert s.capital == 1000 - 500 + 200 + 400 - 100
    assert s.value == 1000


def test_strategybase_tree_allocate_update():
    c1 = SecurityBase("c1")
    c2 = SecurityBase("c2")
    s = StrategyBase("p", [c1, c2])

    c1 = s["c1"]
    c2 = s["c2"]

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100)
    data.loc[dts[1], "c1"] = 105
    data.loc[dts[1], "c2"] = 95

    s.setup(data)

    i = 0
    s.update(dts[i], data.loc[dts[i]])
    assert s.price == 100

    s.adjust(1000)

    assert s.price == 100
    assert s.value == 1000
    assert s._value == 1000

    c1.allocate(500)

    assert c1.position == 5
    assert c1.value == 500
    assert c1.weight == pytest.approx(500.0 / 1000)
    assert s.capital == 1000 - 500
    assert s.value == 1000
    assert s.price == 100

    i = 1
    s.update(dts[i], data.loc[dts[i]])

    assert c1.position == 5
    assert c1.value == 525
    assert c1.weight == pytest.approx(525.0 / 1025)
    assert s.capital == 1000 - 500
    assert s.value == 1025
    assert np.allclose(s.price, 102.5)


def test_strategybase_universe():
    s = StrategyBase("s")

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100)
    data.loc[dts[0], "c1"] = 105
    data.loc[dts[0], "c2"] = 95

    s.setup(data)

    i = 0
    s.update(dts[i])

    assert len(s.universe) == 1
    assert "c1" in s.universe
    assert "c2" in s.universe
    assert s.universe["c1"][dts[i]] == 105
    assert s.universe["c2"][dts[i]] == 95

    # should not have children unless allocated
    assert len(s.children) == 0


def test_strategybase_allocate():
    s = StrategyBase("s")

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100)
    data.loc[dts[0], "c1"] = 100
    data.loc[dts[0], "c2"] = 95

    s.setup(data)

    i = 0
    s.update(dts[i])

    s.adjust(1000)
    s.allocate(100, "c1")
    c1 = s["c1"]

    assert c1.position == 1
    assert c1.value == 100
    assert s.value == 1000


def test_strategybase_lazy():
    # A mix of test_strategybase_universe and test_strategybase_allocate
    # to make sure that assets with lazy_add work correctly.
    c1 = SecurityBase(
        "c1",
        multiplier=2,
        lazy_add=True,
    )
    c2 = FixedIncomeSecurity("c2", lazy_add=True)
    s = StrategyBase("s", [c1, c2])

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100)
    data.loc[dts[0], "c1"] = 105
    data.loc[dts[0], "c2"] = 95

    s.setup(data)

    i = 0
    s.update(dts[i])

    assert len(s.universe) == 1
    assert "c1" in s.universe
    assert "c2" in s.universe
    assert s.universe["c1"][dts[i]] == 105
    assert s.universe["c2"][dts[i]] == 95

    # should not have children unless allocated
    assert len(s.children) == 0

    s.adjust(1000)
    s.allocate(100, "c1")
    s.allocate(100, "c2")
    c1 = s["c1"]
    c2 = s["c2"]
    assert c1.multiplier == 2
    assert isinstance(c2, FixedIncomeSecurity)


def test_strategybase_close():
    s = StrategyBase("s")

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100)

    s.setup(data)

    i = 0
    s.update(dts[i])

    s.adjust(1000)
    s.allocate(100, "c1")
    c1 = s["c1"]

    assert c1.position == 1
    assert c1.value == 100
    assert s.value == 1000

    s.close("c1")

    assert c1.position == 0
    assert c1.value == 0
    assert s.value == 1000


@pytest.mark.parametrize("operation", ["close", "flatten"])
@pytest.mark.parametrize("amount", [1000.0, -1000.0])
def test_strategybase_closes_zero_price_positions(operation, amount):
    dates = pd.date_range("2010-01-01", periods=2)
    data = pd.DataFrame({"asset": [100.0, 0.0]}, index=dates)
    strategy = StrategyBase("strategy")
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

    # Both public close operations must use the live quantity when value is zero.
    if operation == "close":
        strategy.close("asset")
    else:
        strategy.flatten()
    strategy.update(dates[1])

    transactions = strategy.get_transactions()
    assert security.position == 0.0
    assert security.value == 0.0
    assert strategy.capital == initial_cash
    assert strategy.value == initial_value
    assert transactions.iloc[-1]["quantity"] == -initial_position
    assert transactions.iloc[-1]["price"] == 0.0


def test_strategybase_flatten():
    s = StrategyBase("s")

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100)

    s.setup(data)

    i = 0
    s.update(dts[i])

    s.adjust(1000)
    s.allocate(100, "c1")
    c1 = s["c1"]
    s.allocate(100, "c2")
    c2 = s["c2"]

    assert c1.position == 1
    assert c1.value == 100
    assert c2.position == 1
    assert c2.value == 100
    assert s.value == 1000

    s.flatten()

    assert c1.position == 0
    assert c1.value == 0
    assert s.value == 1000


@pytest.mark.parametrize("commission", [None, lambda q, p: 0.01 * abs(q)], ids=["no_fee", "fee"])
@pytest.mark.parametrize("integer_positions", [True, False])
@pytest.mark.parametrize("operation", ["flatten", "close"])
def test_strategybase_closes_nested_strategy_positions_by_quantity(operation, integer_positions, commission):
    dates = pd.date_range("2010-01-01", periods=2)
    data = pd.DataFrame({"a": 10.0, "b": 10.0}, index=dates)
    # flatten reaches the sleeve as a child; close("mid") reaches it as a grandchild.
    root = StrategyBase("root", children=[StrategyBase("mid", children=[StrategyBase("leaf")])])
    if commission is not None:
        root.set_commissions(commission)
    root.use_integer_positions(integer_positions)
    root.setup(data)
    root.update(dates[0])
    root.adjust(170.0)
    mid = root["mid"]
    leaf = mid["leaf"]
    root.allocate(170.0, "mid")
    mid.allocate(170.0, "leaf")
    # -170 * (30 / 170) rounds to -30.000000000000004, which sells past a 3-share holding.
    leaf.transact(3.0, "a")
    leaf.transact(14.0, "b")
    root.update(dates[0])
    fees = 0.0 if commission is None else 0.01 * 17

    if operation == "flatten":
        root.flatten()
    else:
        root.close("mid")
    root.update(dates[0])

    assert leaf["a"].position == 0.0
    assert leaf["b"].position == 0.0
    assert leaf.value == 0.0
    assert mid.value == 0.0
    assert root.capital == pytest.approx(170.0 - 2 * fees)
    assert root.value == pytest.approx(170.0 - 2 * fees)


@pytest.mark.parametrize("sleeves", [0, 1, 4])
@pytest.mark.parametrize("fee", [0.0, 0.01])
def test_strategybase_flatten_preserves_cash_after_unvalued_trades(sleeves, fee):
    dates = pd.date_range("2024-01-01", periods=2)
    root = StrategyBase("root", children=[StrategyBase(str(i)) for i in range(sleeves)])
    root.set_commissions(lambda q, p: fee * abs(q))
    root.setup(pd.DataFrame({"a": 10.0, "b": 10.0}, index=dates))
    root.update(dates[0])
    capital = 500.0 * max(1, sleeves)
    root.adjust(capital)
    leaves = list(root.children.values()) if sleeves else [root]
    for leaf in leaves:
        if leaf is not root:
            root.allocate(500.0, leaf.name)
        leaf.transact(3.0, "a")
        leaf.transact(14.0, "b")
    root.update(dates[0])
    for leaf in leaves:
        leaf.transact(1.0, "a")

    root.flatten()
    root.update(dates[0])

    assert all(security.position == 0.0 for security in root.securities)
    expected_cash = capital - fee * 36 * len(leaves)
    assert root.capital == pytest.approx(expected_cash)
    assert root.value == pytest.approx(expected_cash)
    assert all(child.capital == 0.0 for child in root.children.values() if not child._issec)
    root.update(dates[1])
    assert root.value == pytest.approx(expected_cash)


def test_strategybase_flatten_without_positions_before_setup():
    root = StrategyBase("root", children=[SecurityBase("a"), StrategyBase("sleeve", children=[SecurityBase("b")])])

    root.flatten()

    assert all(security.position == 0.0 for security in root.securities)


def test_strategybase_flatten_uses_overridden_values():
    reads = []

    class ValuedStrategy(StrategyBase):
        @property
        def value(self):
            reads.append(self.name)
            return super().value

    class ValuedSecurity(SecurityBase):
        @property
        def value(self):
            reads.append(self.name)
            return super().value

    date = pd.Timestamp("2024-01-01")
    root = StrategyBase("root", children=[ValuedStrategy("sleeve", children=[ValuedSecurity("a")])])
    root.setup(pd.DataFrame({"a": [10.0]}, index=[date]))
    root.update(date)
    root.adjust(100.0)
    root.allocate(100.0, "sleeve")
    root["sleeve"].transact(1.0, "a")
    root.update(date)
    reads.clear()

    root.flatten()

    assert {"a", "sleeve"} <= set(reads)
    root.update(date)
    assert root["sleeve"]["a"].position == 0.0
    assert root.capital == 100.0


def test_strategybase_multiple_calls():
    s = StrategyBase("s")

    dts = pd.date_range("2010-01-01", periods=5)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100)

    data.loc[dts[0], 'c2'] = 95
    data.loc[dts[1], 'c1'] = 95
    data.loc[dts[2], 'c2'] = 95
    data.loc[dts[3], 'c2'] = 95
    data.loc[dts[4], 'c2'] = 95
    data.loc[dts[4], 'c1'] = 105

    s.setup(data)

    # define strategy logic
    def algo(target):
        # close out any open positions
        target.flatten()

        # get stock w/ lowest price
        c = target.universe.loc[target.now].idxmin()

        # allocate all capital to that stock
        target.allocate(target.value, c)

    # replace run logic
    s.run = algo

    # start w/ 1000
    s.adjust(1000)

    # loop through dates manually
    i = 0

    # update t0
    s.update(dts[i])

    assert len(s.children) == 0
    assert s.value == 1000

    # run t0
    s.run(s)

    assert len(s.children) == 1
    assert s.value == 1000
    assert s.capital == 50

    c2 = s["c2"]
    assert c2.value == 950
    assert c2.weight == pytest.approx(950.0 / 1000)
    assert c2.price == 95

    # update out t0
    s.update(dts[i])

    c2 = s["c2"]
    assert len(s.children) == 1
    assert s.value == 1000
    assert s.capital == 50

    assert c2.value == 950
    assert c2.weight == pytest.approx(950.0 / 1000)
    assert c2.price == 95

    # update t1
    i = 1
    s.update(dts[i])

    assert s.value == 1050
    assert s.capital == 50
    assert len(s.children) == 1

    assert "c2" in s.children
    c2 = s["c2"]
    assert c2.value == 1000
    assert c2.weight == pytest.approx(1000.0 / 1050.0)
    assert c2.price == 100

    # run t1 - close out c2, open c1
    s.run(s)

    assert len(s.children) == 2
    assert s.value == 1050
    assert s.capital == 5

    c1 = s["c1"]
    assert c1.value == 1045
    assert c1.weight == pytest.approx(1045.0 / 1050)
    assert c1.price == 95

    assert c2.value == 0
    assert c2.weight == 0
    assert c2.price == 100

    # update out t1
    s.update(dts[i])

    assert len(s.children) == 2
    assert s.value == 1050
    assert s.capital == 5

    assert c1 == s["c1"]
    assert c1.value == 1045
    assert c1.weight == pytest.approx(1045.0 / 1050)
    assert c1.price == 95

    assert c2.value == 0
    assert c2.weight == 0
    assert c2.price == 100

    # update t2
    i = 2
    s.update(dts[i])

    assert len(s.children) == 2
    assert s.value == 1105
    assert s.capital == 5

    assert c1.value == 1100
    assert c1.weight == pytest.approx(1100.0 / 1105)
    assert c1.price == 100

    assert c2.value == 0
    assert c2.weight == 0
    assert c2.price == 95

    # run t2
    s.run(s)

    assert len(s.children) == 2
    assert s.value == 1105
    assert s.capital == 60

    assert c1.value == 0
    assert c1.weight == 0
    assert c1.price == 100

    assert c2.value == 1045
    assert c2.weight == pytest.approx(1045.0 / 1105)
    assert c2.price == 95

    # update out t2
    s.update(dts[i])

    assert len(s.children) == 2
    assert s.value == 1105
    assert s.capital == 60

    assert c1.value == 0
    assert c1.weight == 0
    assert c1.price == 100

    assert c2.value == 1045
    assert c2.weight == pytest.approx(1045.0 / 1105)
    assert c2.price == 95

    # update t3
    i = 3
    s.update(dts[i])

    assert len(s.children) == 2
    assert s.value == 1105
    assert s.capital == 60

    assert c1.value == 0
    assert c1.weight == 0
    assert c1.price == 100

    assert c2.value == 1045
    assert c2.weight == pytest.approx(1045.0 / 1105)
    assert c2.price == 95

    # run t3
    s.run(s)

    assert len(s.children) == 2
    assert s.value == 1105
    assert s.capital == 60

    assert c1.value == 0
    assert c1.weight == 0
    assert c1.price == 100

    assert c2.value == 1045
    assert c2.weight == pytest.approx(1045.0 / 1105)
    assert c2.price == 95

    # update out t3
    s.update(dts[i])

    assert len(s.children) == 2
    assert s.value == 1105
    assert s.capital == 60

    assert c1.value == 0
    assert c1.weight == 0
    assert c1.price == 100

    assert c2.value == 1045
    assert c2.weight == pytest.approx(1045.0 / 1105)
    assert c2.price == 95

    # update t4
    i = 4
    s.update(dts[i])

    assert len(s.children) == 2
    assert s.value == 1105
    assert s.capital == 60

    assert c1.value == 0
    assert c1.weight == 0
    # accessing price should refresh - this child has been idle for a while -
    # must make sure we can still have a fresh prices
    assert c1.price == 105
    assert len(c1.prices) == 5

    assert c2.value == 1045
    assert c2.weight == pytest.approx(1045.0 / 1105)
    assert c2.price == 95

    # run t4
    s.run(s)

    assert len(s.children) == 2
    assert s.value == 1105
    assert s.capital == 60

    assert c1.value == 0
    assert c1.weight == 0
    assert c1.price == 105

    assert c2.value == 1045
    assert c2.weight == pytest.approx(1045.0 / 1105)
    assert c2.price == 95

    # update out t4
    s.update(dts[i])

    assert len(s.children) == 2
    assert s.value == 1105
    assert s.capital == 60

    assert c1.value == 0
    assert c1.weight == 0
    assert c1.price == 105

    assert c2.value == 1045
    assert c2.weight == pytest.approx(1045.0 / 1105)
    assert c2.price == 95


def test_strategybase_multiple_calls_preset_secs():
    c1 = SecurityBase("c1")
    c2 = SecurityBase("c2")
    s = StrategyBase("s", [c1, c2])

    c1 = s["c1"]
    c2 = s["c2"]

    dts = pd.date_range("2010-01-01", periods=5)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100)

    data.loc[dts[0], 'c2'] = 95
    data.loc[dts[1], 'c1'] = 95
    data.loc[dts[2], 'c2'] = 95
    data.loc[dts[3], 'c2'] = 95
    data.loc[dts[4], 'c2'] = 95
    data.loc[dts[4], 'c1'] = 105

    s.setup(data)

    # define strategy logic
    def algo(target):
        # close out any open positions
        target.flatten()

        # get stock w/ lowest price
        c = target.universe.loc[target.now].idxmin()

        # allocate all capital to that stock
        target.allocate(target.value, c)

    # replace run logic
    s.run = algo

    # start w/ 1000
    s.adjust(1000)

    # loop through dates manually
    i = 0

    # update t0
    s.update(dts[i])

    assert len(s.children) == 2
    assert s.value == 1000

    # run t0
    s.run(s)

    assert len(s.children) == 2
    assert s.value == 1000
    assert s.capital == 50

    assert c2.value == 950
    assert c2.weight == pytest.approx(950.0 / 1000)
    assert c2.price == 95

    # update out t0
    s.update(dts[i])

    assert len(s.children) == 2
    assert s.value == 1000
    assert s.capital == 50

    assert c2.value == 950
    assert c2.weight == pytest.approx(950.0 / 1000)
    assert c2.price == 95

    # update t1
    i = 1
    s.update(dts[i])

    assert s.value == 1050
    assert s.capital == 50
    assert len(s.children) == 2

    assert c2.value == 1000
    assert c2.weight == pytest.approx(1000.0 / 1050.0)
    assert c2.price == 100

    # run t1 - close out c2, open c1
    s.run(s)

    assert c1.value == 1045
    assert c1.weight == pytest.approx(1045.0 / 1050)
    assert c1.price == 95

    assert c2.value == 0
    assert c2.weight == 0
    assert c2.price == 100

    assert len(s.children) == 2
    assert s.value == 1050
    assert s.capital == 5

    # update out t1
    s.update(dts[i])

    assert len(s.children) == 2
    assert s.value == 1050
    assert s.capital == 5

    assert c1.value == 1045
    assert c1.weight == pytest.approx(1045.0 / 1050)
    assert c1.price == 95

    assert c2.value == 0
    assert c2.weight == 0
    assert c2.price == 100

    # update t2
    i = 2
    s.update(dts[i])

    assert len(s.children) == 2
    assert s.value == 1105
    assert s.capital == 5

    assert c1.value == 1100
    assert c1.weight == pytest.approx(1100.0 / 1105)
    assert c1.price == 100

    assert c2.value == 0
    assert c2.weight == 0
    assert c2.price == 95

    # run t2
    s.run(s)

    assert len(s.children) == 2
    assert s.value == 1105
    assert s.capital == 60

    assert c1.value == 0
    assert c1.weight == 0
    assert c1.price == 100

    assert c2.value == 1045
    assert c2.weight == pytest.approx(1045.0 / 1105)
    assert c2.price == 95

    # update out t2
    s.update(dts[i])

    assert len(s.children) == 2
    assert s.value == 1105
    assert s.capital == 60

    assert c1.value == 0
    assert c1.weight == 0
    assert c1.price == 100

    assert c2.value == 1045
    assert c2.weight == pytest.approx(1045.0 / 1105)
    assert c2.price == 95

    # update t3
    i = 3
    s.update(dts[i])

    assert len(s.children) == 2
    assert s.value == 1105
    assert s.capital == 60

    assert c1.value == 0
    assert c1.weight == 0
    assert c1.price == 100

    assert c2.value == 1045
    assert c2.weight == pytest.approx(1045.0 / 1105)
    assert c2.price == 95

    # run t3
    s.run(s)

    assert len(s.children) == 2
    assert s.value == 1105
    assert s.capital == 60

    assert c1.value == 0
    assert c1.weight == 0
    assert c1.price == 100

    assert c2.value == 1045
    assert c2.weight == pytest.approx(1045.0 / 1105)
    assert c2.price == 95

    # update out t3
    s.update(dts[i])

    assert len(s.children) == 2
    assert s.value == 1105
    assert s.capital == 60

    assert c1.value == 0
    assert c1.weight == 0
    assert c1.price == 100

    assert c2.value == 1045
    assert c2.weight == pytest.approx(1045.0 / 1105)
    assert c2.price == 95

    # update t4
    i = 4
    s.update(dts[i])

    assert len(s.children) == 2
    assert s.value == 1105
    assert s.capital == 60

    assert c1.value == 0
    assert c1.weight == 0
    # accessing price should refresh - this child has been idle for a while -
    # must make sure we can still have a fresh prices
    assert c1.price == 105
    assert len(c1.prices) == 5

    assert c2.value == 1045
    assert c2.weight == pytest.approx(1045.0 / 1105)
    assert c2.price == 95

    # run t4
    s.run(s)

    assert len(s.children) == 2
    assert s.value == 1105
    assert s.capital == 60

    assert c1.value == 0
    assert c1.weight == 0
    assert c1.price == 105

    assert c2.value == 1045
    assert c2.weight == pytest.approx(1045.0 / 1105)
    assert c2.price == 95

    # update out t4
    s.update(dts[i])

    assert len(s.children) == 2
    assert s.value == 1105
    assert s.capital == 60

    assert c1.value == 0
    assert c1.weight == 0
    assert c1.price == 105

    assert c2.value == 1045
    assert c2.weight == pytest.approx(1045.0 / 1105)
    assert c2.price == 95


def test_strategybase_multiple_calls_no_post_update():
    s = StrategyBase("s")
    s.set_commissions(lambda q, p: 1)

    dts = pd.date_range("2010-01-01", periods=5)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100)

    data.loc[dts[0], 'c2'] = 95
    data.loc[dts[1], 'c1'] = 95
    data.loc[dts[2], 'c2'] = 95
    data.loc[dts[3], 'c2'] = 95
    data.loc[dts[4], 'c2'] = 95
    data.loc[dts[4], 'c1'] = 105

    s.setup(data)

    # define strategy logic
    def algo(target):
        # close out any open positions
        target.flatten()

        # get stock w/ lowest price
        c = target.universe.loc[target.now].idxmin()

        # allocate all capital to that stock
        target.allocate(target.value, c)

    # replace run logic
    s.run = algo

    # start w/ 1000
    s.adjust(1000)

    # loop through dates manually
    i = 0

    # update t0
    s.update(dts[i])

    assert len(s.children) == 0
    assert s.value == 1000

    # run t0
    s.run(s)

    assert len(s.children) == 1
    assert s.value == 999
    assert s.capital == 49

    c2 = s["c2"]
    assert c2.value == 950
    assert c2.weight == pytest.approx(950.0 / 999)
    assert c2.price == 95

    # update t1
    i = 1
    s.update(dts[i])

    assert s.value == 1049
    assert s.capital == 49
    assert len(s.children) == 1

    assert "c2" in s.children
    c2 = s["c2"]
    assert c2.value == 1000
    assert c2.weight == pytest.approx(1000.0 / 1049.0)
    assert c2.price == 100

    # run t1 - close out c2, open c1
    s.run(s)

    assert len(s.children) == 2
    assert s.value == 1047
    assert s.capital == 2

    c1 = s["c1"]
    assert c1.value == 1045
    assert c1.weight == pytest.approx(1045.0 / 1047)
    assert c1.price == 95

    assert c2.value == 0
    assert c2.weight == 0
    assert c2.price == 100

    # update t2
    i = 2
    s.update(dts[i])

    assert len(s.children) == 2
    assert s.value == 1102
    assert s.capital == 2

    assert c1.value == 1100
    assert c1.weight == pytest.approx(1100.0 / 1102)
    assert c1.price == 100

    assert c2.value == 0
    assert c2.weight == 0
    assert c2.price == 95

    # run t2
    s.run(s)

    assert len(s.children) == 2
    assert s.value == 1100
    assert s.capital == 55

    assert c1.value == 0
    assert c1.weight == 0
    assert c1.price == 100

    assert c2.value == 1045
    assert c2.weight == pytest.approx(1045.0 / 1100)
    assert c2.price == 95

    # update t3
    i = 3
    s.update(dts[i])

    assert len(s.children) == 2
    assert s.value == 1100
    assert s.capital == 55

    assert c1.value == 0
    assert c1.weight == 0
    assert c1.price == 100

    assert c2.value == 1045
    assert c2.weight == pytest.approx(1045.0 / 1100)
    assert c2.price == 95

    # run t3
    s.run(s)

    assert len(s.children) == 2
    assert s.value == 1098
    assert s.capital == 53

    assert c1.value == 0
    assert c1.weight == 0
    assert c1.price == 100

    assert c2.value == 1045
    assert c2.weight == pytest.approx(1045.0 / 1098)
    assert c2.price == 95

    # update t4
    i = 4
    s.update(dts[i])

    assert len(s.children) == 2
    assert s.value == 1098
    assert s.capital == 53

    assert c1.value == 0
    assert c1.weight == 0
    # accessing price should refresh - this child has been idle for a while -
    # must make sure we can still have a fresh prices
    assert c1.price == 105
    assert len(c1.prices) == 5

    assert c2.value == 1045
    assert c2.weight == pytest.approx(1045.0 / 1098)
    assert c2.price == 95

    # run t4
    s.run(s)

    assert len(s.children) == 2
    assert s.value == 1096
    assert s.capital == 51

    assert c1.value == 0
    assert c1.weight == 0
    assert c1.price == 105

    assert c2.value == 1045
    assert c2.weight == pytest.approx(1045.0 / 1096)
    assert c2.price == 95


def test_strategybase_prices():
    dts = pd.date_range("2010-01-01", periods=21)
    rawd = [
        13.555,
        13.75,
        14.16,
        13.915,
        13.655,
        13.765,
        14.02,
        13.465,
        13.32,
        14.65,
        14.59,
        14.175,
        13.865,
        13.865,
        13.89,
        13.85,
        13.565,
        13.47,
        13.225,
        13.385,
        12.89,
    ]
    data = pd.DataFrame(index=dts, data=rawd, columns=["a"])

    s = StrategyBase("s")
    s.set_commissions(lambda q, p: 1)
    s.setup(data)

    # buy 100 shares on day 1 - hold until end
    # just enough to buy 100 shares + 1$ commission
    s.adjust(1356.50)

    s.update(dts[0])
    # allocate all capital to child a
    # a should be dynamically created and should have
    # 100 shares allocated. s.capital should be 0
    s.allocate(s.value, "a")

    assert s.capital == 0
    assert s.value == pytest.approx(1355.50)
    assert len(s.children) == 1
    assert s.price == pytest.approx(99.92628, 5)

    a = s["a"]
    assert a.position == 100
    assert a.value == pytest.approx(1355.50)
    assert a.weight == 1
    assert a.price == pytest.approx(13.555)
    assert len(a.prices) == 1

    # update through all dates and make sure price is ok
    s.update(dts[1])
    assert s.price == pytest.approx(101.3638, 4)

    s.update(dts[2])
    assert s.price == pytest.approx(104.3863, 4)

    s.update(dts[3])
    assert s.price == pytest.approx(102.5802, 4)

    # finish updates and make sure ok at end
    for i in range(4, 21):
        s.update(dts[i])

    assert len(s.prices) == 21
    assert s.prices.iloc[-1] == pytest.approx(95.02396, 5)
    assert s.prices.iloc[-2] == pytest.approx(98.67306, 5)


def test_fail_if_root_value_negative():
    s = StrategyBase("s")
    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100)
    data.loc[dts[0], "c1"] = 100
    data.loc[dts[0], "c2"] = 95
    s.setup(data)

    s.adjust(-100)
    # trigger update
    s.update(dts[0])

    assert s.bankrupt

    # make sure only triggered if root negative
    c1 = StrategyBase("c1")
    s = StrategyBase("s", children=[c1])
    c1 = s["c1"]

    s.setup(data)

    s.adjust(1000)
    c1.adjust(-100)
    s.update(dts[0])

    # now make it trigger
    c1.adjust(-1000)
    # trigger update
    s.update(dts[0])

    assert s.bankrupt


def test_fail_if_0_base_in_return_calc():
    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100)
    data.loc[dts[0], "c1"] = 100
    data.loc[dts[0], "c2"] = 95

    # must setup tree because if not negative root error pops up first
    c1 = StrategyBase("c1")
    s = StrategyBase("s", children=[c1])
    c1 = s["c1"]
    s.setup(data)

    s.adjust(1000)
    c1.adjust(100)
    s.update(dts[0])

    c1.adjust(-100)
    s.update(dts[1])
    s.update(dts[2])

    # c1 has no value left to measure a return on.
    try:
        c1.adjust(-100, flow=False)
        s.update(dts[2])
        assert False
    except ZeroDivisionError as e:
        if "Could not update" not in str(e):
            assert False


def test_strategybase_tree_rebalance():
    c1 = SecurityBase("c1")
    c2 = SecurityBase("c2")
    s = StrategyBase("p", [c1, c2])
    s.set_commissions(lambda q, p: 1)

    c1 = s["c1"]
    c2 = s["c2"]

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100)
    data.loc[dts[1], "c1"] = 105
    data.loc[dts[1], "c2"] = 95

    s.setup(data)

    i = 0
    s.update(dts[i], data.loc[dts[i]])

    s.adjust(1000)

    assert s.value == 1000
    assert s.capital == 1000
    assert c1.value == 0
    assert c2.value == 0

    # now rebalance c1
    s.rebalance(0.5, "c1", update=True)
    assert s.root.stale == True

    assert c1.position == 4
    assert c1.value == 400
    assert s.capital == 1000 - 401
    assert s.value == 999
    assert c1.weight == pytest.approx(400.0 / 999)
    assert c2.weight == 0

    # Check that rebalance with update=False
    # does not mark the node as stale
    s.rebalance(0.6, "c1", update=False)
    assert s.root.stale == False


def test_strategybase_tree_decimal_position_rebalance():
    c1 = SecurityBase("c1")
    c2 = SecurityBase("c2")
    s = StrategyBase("p", [c1, c2])
    s.use_integer_positions(False)

    c1 = s["c1"]
    c2 = s["c2"]

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100)

    s.setup(data)

    i = 0
    s.update(dts[i], data.loc[dts[i]])

    s.adjust(1000.2)
    s.rebalance(0.42, "c1")
    s.rebalance(0.58, "c2")

    assert c1.value == pytest.approx(420.084)
    assert c2.value == pytest.approx(580.116)
    assert c1.value + c2.value == pytest.approx(1000.2)


def test_rebalance_child_not_in_tree():
    s = StrategyBase("p")

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100)
    data.loc[dts[1], "c1"] = 105
    data.loc[dts[1], "c2"] = 95

    s.setup(data)

    i = 0
    s.update(dts[i])
    s.adjust(1000)

    # rebalance to 0 w/ child that is not present - should ignore
    s.rebalance(0, "c2")

    assert s.value == 1000
    assert s.capital == 1000
    assert len(s.children) == 0


def test_strategybase_tree_rebalance_to_0():
    c1 = SecurityBase("c1")
    c2 = SecurityBase("c2")
    s = StrategyBase("p", [c1, c2])

    c1 = s["c1"]
    c2 = s["c2"]

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100)
    data.loc[dts[1], "c1"] = 105
    data.loc[dts[1], "c2"] = 95

    s.setup(data)

    i = 0
    s.update(dts[i], data.loc[dts[i]])

    s.adjust(1000)

    assert s.value == 1000
    assert s.capital == 1000
    assert c1.value == 0
    assert c2.value == 0

    # now rebalance c1
    s.rebalance(0.5, "c1")

    assert c1.position == 5
    assert c1.value == 500
    assert s.capital == 1000 - 500
    assert s.value == 1000
    assert c1.weight == pytest.approx(500.0 / 1000)
    assert c2.weight == 0

    # now rebalance c1
    s.rebalance(0, "c1")

    assert c1.position == 0
    assert c1.value == 0
    assert s.capital == 1000
    assert s.value == 1000
    assert c1.weight == 0
    assert c2.weight == 0


def test_strategybase_tree_rebalance_level2():
    c1 = SecurityBase("c1")
    c12 = copy.deepcopy(c1)
    c2 = SecurityBase("c2")
    c22 = copy.deepcopy(c2)
    s1 = StrategyBase("s1", [c1, c2])
    s2 = StrategyBase("s2", [c12, c22])
    m = StrategyBase("m", [s1, s2])

    s1 = m["s1"]
    s2 = m["s2"]

    c1 = s1["c1"]
    c2 = s1["c2"]

    c12 = s2["c1"]
    c22 = s2["c2"]

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100)
    data.loc[dts[1], "c1"] = 105
    data.loc[dts[1], "c2"] = 95

    m.setup(data)

    i = 0
    m.update(dts[i], data.loc[dts[i]])

    m.adjust(1000)

    assert m.value == 1000
    assert m.capital == 1000
    assert s1.value == 0
    assert s2.value == 0
    assert c1.value == 0
    assert c2.value == 0

    # now rebalance child s1 - since its children are 0, no waterfall alloc
    m.rebalance(0.5, "s1")

    assert s1.value == 500
    assert m.capital == 1000 - 500
    assert m.value == 1000
    assert s1.weight == pytest.approx(500.0 / 1000)
    assert s2.weight == 0

    # now allocate directly to child of child
    s1.rebalance(0.4, "c1")

    assert s1.value == 500
    assert s1.capital == 500 - 200
    assert c1.value == 200
    assert c1.weight == pytest.approx(200.0 / 500)
    assert c1.position == 2

    assert m.capital == 1000 - 500
    assert m.value == 1000
    assert s1.weight == pytest.approx(500.0 / 1000)
    assert s2.weight == 0

    assert c12.value == 0

    # now rebalance child s1 again and make sure c1 also gets proportional
    # increase
    m.rebalance(0.8, "s1")
    assert s1.value == 800
    assert m.capital == pytest.approx(200, 1)
    assert m.value == 1000
    assert s1.weight == 800 / 1000
    assert s2.weight == 0
    assert c1.value == pytest.approx(300.0)
    assert c1.weight == pytest.approx(300.0 / 800)
    assert c1.position == 3

    # now rebalance child s1 to 0 - should close out s1 and c1 as well
    m.rebalance(0, "s1")

    assert s1.value == 0
    assert m.capital == 1000
    assert m.value == 1000
    assert s1.weight == 0
    assert s2.weight == 0
    assert c1.weight == 0


def test_strategybase_tree_rebalance_base():
    c1 = SecurityBase("c1")
    c2 = SecurityBase("c2")
    s = StrategyBase("p", [c1, c2])
    s.set_commissions(lambda q, p: 1)

    c1 = s["c1"]
    c2 = s["c2"]

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100)
    data.loc[dts[1], "c1"] = 105
    data.loc[dts[1], "c2"] = 95

    s.setup(data)

    i = 0
    s.update(dts[i], data.loc[dts[i]])

    s.adjust(1000)

    assert s.value == 1000
    assert s.capital == 1000
    assert c1.value == 0
    assert c2.value == 0

    # check that 2 rebalances of equal weight lead to two different allocs
    # since value changes after first call
    s.rebalance(0.5, "c1")

    assert c1.position == 4
    assert c1.value == 400
    assert s.capital == 1000 - 401
    assert s.value == 999
    assert c1.weight == pytest.approx(400.0 / 999)
    assert c2.weight == 0

    s.rebalance(0.5, "c2")

    assert c2.position == 4
    assert c2.value == 400
    assert s.capital == 1000 - 401 - 401
    assert s.value == 998
    assert c2.weight == pytest.approx(400.0 / 998)
    assert c1.weight == pytest.approx(400.0 / 998)

    # close out everything
    s.flatten()

    # adjust to get back to 1000
    s.adjust(4)

    assert s.value == 1000
    assert s.capital == 1000
    assert c1.value == 0
    assert c2.value == 0

    # now rebalance but set fixed base
    base = s.value
    s.rebalance(0.5, "c1", base=base)

    assert c1.position == 4
    assert c1.value == 400
    assert s.capital == 1000 - 401
    assert s.value == 999
    assert c1.weight == pytest.approx(400.0 / 999)
    assert c2.weight == 0

    s.rebalance(0.5, "c2", base=base)

    assert c2.position == 4
    assert c2.value == 400
    assert s.capital == 1000 - 401 - 401
    assert s.value == 998
    assert c2.weight == pytest.approx(400.0 / 998)
    assert c1.weight == pytest.approx(400.0 / 998)


def test_algo_stack():
    a1 = mock.MagicMock(return_value=True)
    a2 = mock.MagicMock(return_value=False)
    a3 = mock.MagicMock(return_value=True)

    # no run_always for now
    del a1.run_always
    del a2.run_always
    del a3.run_always

    stack = AlgoStack(a1, a2, a3)
    target = mock.MagicMock()
    assert not stack(target)
    assert a1.called
    assert a2.called
    assert not a3.called

    # now test that run_always marked are run

    a1 = mock.MagicMock(return_value=True)
    a2 = mock.MagicMock(return_value=False)
    a3 = mock.MagicMock(return_value=True)

    # a3 will have run_always
    del a1.run_always
    del a2.run_always

    stack = AlgoStack(a1, a2, a3)
    target = mock.MagicMock()
    assert not stack(target)
    assert a1.called
    assert a2.called
    assert a3.called


def test_set_commissions():
    s = StrategyBase("s")

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100)

    s.set_commissions(lambda x, y: 1.0)
    s.setup(data)
    s.update(dts[0])
    s.adjust(1000)

    s.allocate(500, "c1")
    assert s.capital == 599

    s.set_commissions(lambda x, y: 0.0)
    s.allocate(-400, "c1")
    assert s.capital == 999


def test_dynamic_strategy_inherits_legacy_commissions():
    def inherited_commission(quantity, price):
        return 7.0

    def child_commission(quantity, price):
        return 3.0

    parent = Strategy("parent")
    parent.set_commissions(inherited_commission)

    # Attachment inherits through the complete preconstructed subtree.
    child = Strategy(
        "child",
        children=[Strategy("nested", children=["asset"])],
        parent=parent,
    )
    nested = child["nested"]
    assert child.commission_fn is inherited_commission
    assert nested.commission_fn is inherited_commission

    # A child override made after attachment remains authoritative through setup.
    child.set_commissions(child_commission)
    prices = pd.DataFrame(
        {"asset": [100.0]},
        index=pd.date_range("2020-01-01", periods=1),
    )
    parent.setup(prices)
    assert child.commission_fn is child_commission
    assert child._paper.commission_fn is child_commission
    assert nested.commission_fn is child_commission

    # With a default parent, each dynamic child retains its own bound default.
    default_parent = Strategy("default_parent")
    default_child = Strategy("default_child", parent=default_parent)
    assert default_child.commission_fn.__func__ is StrategyBase._dflt_comm_fn
    assert default_child.commission_fn.__self__ is default_child


def test_dynamic_fixed_income_strategy():
    dates = pd.date_range("2024-01-01", periods=3)
    prices = pd.DataFrame({"bond": [1.0, 1.0, 1.1]}, index=dates)

    def add_child(target):
        if target.now == dates[1]:
            child = FixedIncomeStrategy("child", children=[FixedIncomeSecurity("bond")], parent=target)
            child.setup_from_parent()
            target.root.update(target.now)
            child.transact(100.0, "bond")
        return True

    backtest = bt.Backtest(FixedIncomeStrategy("parent", [add_child]), prices, initial_capital=0.0)
    backtest.run()

    parent = backtest.strategy
    child = parent["child"]
    assert child.parent is parent
    assert child.fixed_income
    assert child.positions.loc[dates, "bond"].tolist() == [0.0, 100.0, 100.0]
    assert parent.notional_values.loc[dates].tolist() == [0.0, 100.0, 100.0]
    np.testing.assert_allclose(parent.values.loc[dates], [0.0, 0.0, 10.0], atol=1e-12)


def test_strategy_tree_proper_return_calcs():
    s1 = StrategyBase("s1")
    s2 = StrategyBase("s2")
    m = StrategyBase("m", [s1, s2])

    s1 = m["s1"]
    s2 = m["s2"]

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100)
    data.loc["c1", dts[1]] = 105
    data.loc["c2", dts[1]] = 95

    m.setup(data)

    i = 0
    m.update(dts[i], data.loc[dts[i]])

    m.adjust(1000)
    # since children have w == 0 this should stay in s
    m.allocate(1000)

    assert m.value == 1000
    assert m.capital == 1000
    assert m.price == 100
    assert s1.value == 0
    assert s2.value == 0
    assert m.flows.loc[dts[0]] == 1000

    # now allocate directly to child
    s1.allocate(500)

    assert m.capital == 500
    assert m.value == 1000
    assert m.price == 100
    assert s1.value == 500
    assert s1.weight == pytest.approx(500.0 / 1000)
    assert s1.price == 100
    assert s2.weight == 0
    assert m.flows.loc[dts[0]] == 1000
    assert s1.flows.loc[dts[0]] == 500

    # allocate to child2 via parent method
    m.allocate(500, "s2")

    assert m.capital == 0
    assert m.value == 1000
    assert m.price == 100
    assert s1.value == 500
    assert s1.weight == pytest.approx(500.0 / 1000)
    assert s1.price == 100
    assert s2.value == 500
    assert s2.weight == pytest.approx(500.0 / 1000)
    assert s2.price == 100
    assert m.flows.loc[dts[0]] == 1000
    assert s2.flows.loc[dts[0]] == 500

    # now allocate and incur commission fee
    s1.allocate(500, "c1")

    assert m.capital == 0
    assert m.value == 1000
    assert m.price == 100
    assert s1.value == 500
    assert s1.weight == pytest.approx(500.0 / 1000)
    assert s1.price == 100
    assert s2.value == 500
    assert s2.weight == pytest.approx(500.0 / 1000.0)
    assert s2.price == 100


def test_strategy_tree_proper_universes():
    def do_nothing(x):
        return True

    child1 = Strategy("c1", [do_nothing], ["b", "c"])
    parent = Strategy("m", [do_nothing], [child1, "a"])

    child1 = parent["c1"]

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(
        {
            "a": pd.Series(data=1, index=dts, name="a"),
            "b": pd.Series(data=2, index=dts, name="b"),
            "c": pd.Series(data=3, index=dts, name="c"),
        }
    )

    parent.setup(data, test_data1="test1")

    assert len(parent.children) == 1
    assert "c1" in parent.children
    assert len(parent._universe.columns) == 2
    assert "c1" in parent._universe.columns
    assert "a" in parent._universe.columns

    assert len(child1._universe.columns) == 2
    assert "b" in child1._universe.columns
    assert "c" in child1._universe.columns

    assert parent._has_strat_children
    assert len(parent._strat_children) == 1

    assert parent.get_data("test_data1") == "test1"

    # New child strategy with parent (and using dictionary notation}
    child2 = Strategy(
        "c2", [do_nothing], {"a": SecurityBase(""), "b": ""}, parent=parent
    )
    # Setup the child from the parent, but pass in some additional data
    child2.setup_from_parent(test_data2="test2")
    assert "a" in child2._universe.columns
    assert "b" in child2._universe.columns
    assert "c2" in parent._universe.columns
    # Make sure child has data from the parent and the additional data
    assert child2.get_data("test_data1") == "test1"
    assert child2.get_data("test_data2") == "test2"

    assert len(parent._strat_children) == 2


@pytest.mark.parametrize("children, columns", [(None, ["a", "b", "c"]), ([], ["a", "b", "c"]), (["b", "a", "missing"], ["a", "b"]), (["missing"], [])])
def test_strategy_setup_owns_retained_universe(children, columns):
    dates = pd.date_range("2020-01-01", periods=2, name="date")
    data = pd.DataFrame({"a": [100.0, np.nan], "b": pd.array([2, None], dtype="Int64"), "c": [True, False]}, index=dates)
    data.columns.name = "asset"
    strategy = Strategy("strategy", children=children)
    strategy.setup(data)
    expected = data[columns].copy()

    pd.testing.assert_frame_equal(strategy._universe, expected)
    # Keep the intentional reconstruction reference while isolating retained prices and axes.
    assert strategy._original_data is data
    data.iloc[0, 0] = 999.0
    data.index.name = "changed date"
    data.columns.name = "changed asset"
    pd.testing.assert_frame_equal(strategy._universe, expected)

    # Isolation must also hold in the other direction, including the no-filter path.
    changed_source = data.copy()
    if "a" in columns:
        strategy._universe.iloc[0, 0] = 123.0
    strategy._universe.index.name = "owned date"
    strategy._universe.columns.name = "owned asset"
    pd.testing.assert_frame_equal(data, changed_source)


def test_nested_and_dynamic_setup_own_real_and_paper_universes():
    dates = pd.date_range("2020-01-01", periods=2)
    data = pd.DataFrame({"a": [100.0, 101.0], "b": [200.0, 202.0]}, index=dates)
    parent = Strategy("parent", children=[Strategy("initial", children=["b"])])
    parent.setup(data)
    dynamic = Strategy("dynamic", children=["a"], parent=parent)
    dynamic.setup_from_parent()
    initial = parent["initial"]
    nodes = [initial, initial._paper, dynamic, dynamic._paper]
    expected = [data[[name]].copy() for name in ["b", "b", "a", "a"]]

    data.iloc[0] = [-1.0, -2.0]
    for node, frame in zip(nodes, expected):
        pd.testing.assert_frame_equal(node._universe, frame)
        assert node._original_data is data

    # A real sleeve's mutation must not leak into its independently rooted paper portfolio.
    initial._universe.iloc[0, 0] = 777.0
    dynamic._universe.iloc[0, 0] = 888.0
    pd.testing.assert_frame_equal(initial._paper._universe, expected[1])
    pd.testing.assert_frame_equal(dynamic._paper._universe, expected[3])
    assert parent._universe.columns.tolist() == ["initial", "dynamic"]
    assert parent._universe.isna().all().all()


def test_explicit_children_preserve_universe_order_for_seeded_results():
    """Keep seeded selection and results stable after restricting the universe."""

    dates = pd.date_range("2020-01-01", periods=2)
    tickers = [DeterministicHashString(name) for name in "ABCDE"]
    prices = pd.DataFrame(
        [[100.0] * 5, [110.0, 120.0, 130.0, 140.0, 150.0]],
        index=dates,
        columns=pd.Index(tickers, dtype=object),
    )
    children = list(reversed(tickers)) + [DeterministicHashString("Z")]
    strategy = Strategy(
        "seeded",
        [
            bt.algos.RunOnce(),
            bt.algos.SelectAll(),
            bt.algos.SelectRandomly(n=2),
            bt.algos.WeighEqually(),
            bt.algos.Rebalance(),
        ],
        children=children,
    )
    backtest = bt.Backtest(
        strategy,
        prices,
        initial_capital=1000.0,
        integer_positions=False,
        progress_bar=False,
    )

    # Preserve the global generator for other tests while exercising the documented seed path.
    random_state = random.getstate()
    random.seed(271828)
    try:
        backtest.run()
    finally:
        random.setstate(random_state)

    strategy = backtest.strategy
    # B and A return 20% and 10%, so their equal-weighted index must finish at 115.
    assert strategy.prices.iloc[-1] == pytest.approx(115.0)
    assert strategy._universe.columns.tolist() == tickers


def test_explicit_children_preserve_universe_order_with_strategy_child():
    """Append Strategy children after source-ordered security columns."""

    tickers = [DeterministicHashString(name) for name in "ABCDE"]
    data = pd.DataFrame(
        [[1.0] * 5],
        index=pd.date_range("2020-01-01", periods=1),
        columns=pd.Index(tickers, dtype=object),
    )
    child = Strategy("child")
    parent = Strategy(
        "parent",
        children=[tickers[4], child, tickers[2], tickers[0], DeterministicHashString("Z")],
    )

    parent.setup(data)

    assert parent._universe.columns.tolist() == [tickers[0], tickers[2], tickers[4], "child"]


@pytest.mark.parametrize("restore", [lambda node: node, copy.deepcopy, lambda node: pickle.loads(pickle.dumps(node))], ids=["original", "deepcopy", "pickle"])
def test_strategy_tree_paper(restore):
    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["a"], data=100.0)
    data.loc[dts[1], "a"] = 101
    data.loc[dts[2], "a"] = 102

    s = Strategy(
        "s",
        [
            bt.algos.SelectWhere(data > 100),
            bt.algos.WeighEqually(),
            bt.algos.Rebalance(),
        ],
    )

    m = Strategy("m", [], [s])
    s = m["s"]

    m.setup(data)
    m.update(dts[0])
    m.run()
    m = restore(m)
    s = m["s"]

    assert m.price == 100
    assert s.price == 100
    assert s._paper_trade
    assert s._paper.price == 100

    s.update(dts[1])
    m.run()

    assert m.price == 100
    assert m.value == 0
    assert s.value == 0
    assert s.price == 100

    s.update(dts[2])
    m.run()

    assert m.price == 100
    assert m.value == 0
    assert s.value == 0
    assert np.allclose(s.price, 100.0 * (102 / 101.0))
    assert s.prices.iloc[-1] == s.price
    assert s._paper.prices.iloc[-1] == s._paper.price


@pytest.mark.parametrize("missing_first_price", [False, True])
def test_direct_first_update_runs_paper_algos(missing_first_price):
    dates = pd.date_range("2024-01-01", periods=2)
    prices = pd.DataFrame({"a": [np.nan if missing_first_price else 100.0, 110.0]}, index=dates)
    child = Strategy("child", [bt.algos.RunOnce()])
    parent = Strategy("parent", children=[child])
    parent.setup(prices)
    parent.update(dates[0])
    # Core cannot infer Backtest's reference row from position or missingness.
    assert parent["child"]._paper.stack.algos[0].has_run


def test_paper_bootstrap_marker_clears_after_update_failure():
    dates = pd.date_range("2024-01-01", periods=2)
    parent = Strategy("parent", children=[Strategy("child")])
    parent.setup(pd.DataFrame({"a": 100.0}, index=dates))
    parent._in_bootstrap = True
    paper = parent["child"]._paper
    with (
        mock.patch.object(paper, "update", side_effect=ValueError("paper update failed")),
        pytest.raises(ValueError, match="paper update failed"),
    ):
        parent.update(dates[0])
    assert paper._in_bootstrap is False


@pytest.mark.parametrize("nested", [False, True])
def test_paper_descendants_share_their_own_root(nested):
    child = Strategy("child", children=[bt.Security("a")])
    if nested:
        child = Strategy("sleeve", children=[child])
    parent = Strategy("parent", children=[child])
    parent.setup(pd.DataFrame({"a": [100.0, 110.0]}, index=pd.date_range("2024-01-01", periods=2)))

    def check_roots(tree):
        # Correct values alone can hide descendants rooted in a copied ancestor.
        assert all(node.root is tree for node in tree.members)
        for node in tree.members:
            if isinstance(node, StrategyBase) and node._paper_trade:
                check_roots(node._paper)

    check_roots(parent)


@pytest.mark.parametrize("existing_column", [False, True], ids=["new-column", "existing-column"])
def test_dynamic_strategy_universe_cache(existing_column):
    dates = pd.date_range("2020-01-01", periods=3)
    data = pd.DataFrame({"a": [100.0, 100.0, 105.0]}, index=dates)
    if existing_column:
        data["sleeve"] = 37.0
    original = data.copy()
    parent = Strategy("parent")
    parent.setup(data)
    parent.adjust(10000.0)
    parent.update(dates[1])
    cached = parent.universe

    sleeve = Strategy("sleeve", children=["a"], parent=parent)
    sleeve.setup_from_parent()
    expected = data.loc[: dates[1]].copy()
    if not existing_column:
        expected["sleeve"] = np.nan
    # A read between registration and pricing must not leave a stale placeholder.
    registered = parent.universe
    pd.testing.assert_frame_equal(registered, expected)
    if existing_column:
        assert registered is cached
    bt.algos.SelectAll()(parent)
    assert parent.temp["selected"] == (["a", "sleeve"] if existing_column else ["a"])

    sleeve.update(parent.now)
    parent.allocate(1000.0, "sleeve")
    parent.update(parent.now)
    expected.loc[dates[1], "sleeve"] = 100.0
    pd.testing.assert_frame_equal(parent.universe, expected)
    bt.algos.SelectAll()(parent)
    assert parent.temp["selected"] == ["a", "sleeve"]
    assert parent.universe is parent.universe
    assert parent.capital == 9000.0
    assert sleeve.value == 1000.0
    assert parent.value == parent.capital + sleeve.value == 10000.0

    parent.update(dates[2])
    assert parent.universe.index.equals(dates)
    assert parent.universe.columns.tolist() == ["a", "sleeve"]
    pd.testing.assert_frame_equal(data, original)


def test_strategy_universe_cache_between_price_publications():
    class ObservingStrategy(Strategy):
        @property
        def price(self):
            if getattr(self, "observations", None) is not None:
                self.observations.append(self.parent.universe.loc[self.now].tolist())
            return super().price

    dates = pd.date_range("2020-01-01", periods=3)
    data = pd.DataFrame({"a": 100.0}, index=dates)
    original = data.copy()
    parent = Strategy("parent", children=[Strategy("first"), ObservingStrategy("second")])
    parent.setup(data)
    parent.adjust(10000.0)
    parent.update(dates[1])
    first, second = parent["first"], parent["second"]
    assert parent.universe.loc[dates[1]].tolist() == [100.0, 100.0]

    # Non-flow losses on the million-unit paper portfolios imply prices 99 and 98.
    first._paper.adjust(-10000.0, flow=False)
    second._paper.adjust(-20000.0, flow=False)
    first._paper.update(dates[1])
    second._paper.update(dates[1])
    second.observations = []
    parent.update(dates[1])

    # Publication is sequential: the getter sees the first write before the second.
    assert second.observations == [[99.0, 100.0]]
    expected = pd.DataFrame({"first": [np.nan, 99.0], "second": [np.nan, 98.0]}, index=dates[:2])
    pd.testing.assert_frame_equal(parent.universe, expected)
    assert parent.universe is parent.universe
    assert parent.value == parent.capital == 10000.0
    pd.testing.assert_frame_equal(data, original)


@pytest.mark.parametrize("dtype", ["float64", "float32", "Float64", "object"])
@pytest.mark.parametrize("price", [99.0, 1e100])
def test_strategy_price_publication_preserves_native_assignment(dtype, price):
    class PricedStrategy(Strategy):
        @property
        def price(self):
            return getattr(self, "published_price", super().price)

    dates = pd.date_range("2020-01-01", periods=3)
    data = pd.DataFrame({"a": 100.0}, index=dates)
    original = data.copy()
    parent = Strategy("parent", children=[PricedStrategy("sleeve")])
    parent.setup(data)
    parent.adjust(10000.0)
    parent.update(dates[1])
    parent._universe["sleeve"] = parent._universe["sleeve"].astype(dtype)
    parent["sleeve"].published_price = price
    expected = parent._universe.copy()
    # Native assignment owns casting and warnings, including float32 overflow.
    native_error = None
    with warnings.catch_warnings(record=True) as native:
        warnings.simplefilter("always")
        try:
            expected.loc[dates[1], "sleeve"] = price
        except TypeError as error:
            native_error = error
    with warnings.catch_warnings(record=True) as actual:
        warnings.simplefilter("always")
        if native_error is None:
            parent.update(dates[1])
        else:
            with pytest.raises(TypeError) as error:
                parent.update(dates[1])
            assert str(error.value) == str(native_error)

    pd.testing.assert_frame_equal(parent._universe, expected, check_exact=True)
    assert [(w.category, str(w.message)) for w in actual] == [(w.category, str(w.message)) for w in native]
    pd.testing.assert_frame_equal(parent.universe, expected.loc[: dates[1]], check_exact=True)
    assert parent.value == parent.capital == 10000.0
    pd.testing.assert_frame_equal(data, original)


def test_strategy_price_getter_changes_next_column_dtype():
    class SwitchingStrategy(Strategy):
        @property
        def price(self):
            if getattr(self, "switch_column", False):
                self.parent._universe["second"] = self.parent._universe["second"].astype("float32")
                self.switch_column = False
            return super().price

    dates = pd.date_range("2020-01-01", periods=3)
    data = pd.DataFrame({"a": 100.0}, index=dates)
    original = data.copy()
    parent = Strategy("parent", children=[SwitchingStrategy("first"), Strategy("second")])
    parent.setup(data)
    parent.adjust(10000.0)
    parent.update(dates[1])
    first, second = parent["first"], parent["second"]
    first._paper.adjust(-10000.0, flow=False)
    second._paper.adjust(1e104, flow=False)
    first._paper.update(dates[1])
    second._paper.update(dates[1])
    expected = parent._universe.copy()
    expected["second"] = expected["second"].astype("float32")
    expected.loc[dates[1], "first"] = 99.0
    # The real child takes its paper price during the parent's update, not before it.
    second_price = float(100.0 * ((1_000_000.0 + 1e104) / 1_000_000.0))
    native_error = None
    with warnings.catch_warnings(record=True) as native:
        warnings.simplefilter("always")
        try:
            expected.loc[dates[1], "second"] = second_price
        except TypeError as error:
            native_error = error
    first.switch_column = True
    # A dtype captured before the first getter would bypass native overflow behavior.
    with warnings.catch_warnings(record=True) as actual:
        warnings.simplefilter("always")
        if native_error is None:
            parent.update(dates[1])
        else:
            with pytest.raises(TypeError) as error:
                parent.update(dates[1])
            assert str(error.value) == str(native_error)

    pd.testing.assert_frame_equal(parent._universe, expected, check_exact=True)
    assert [(w.category, str(w.message)) for w in actual] == [(w.category, str(w.message)) for w in native]
    assert parent.universe.loc[dates[1], "first"] == 99.0
    pd.testing.assert_frame_equal(parent.universe, expected.loc[: dates[1]], check_exact=True)
    assert parent.value == parent.capital == 10000.0
    pd.testing.assert_frame_equal(data, original)


def test_dynamic_strategy():
    def do_nothing(x):
        return True

    # Start with an empty parent
    parent = Strategy("p", [do_nothing], [])
    dts = pd.date_range("2010-01-01", periods=4)
    data = pd.DataFrame(index=dts, columns=["c1", "c2", "c3"], data=100.0)
    data.loc[dts[2], "c1"] = 105.0
    data.loc[dts[2], "c2"] = 95.0

    parent.setup(data)

    # NOTE: Price of the sub-strategy won't be correct in this example because
    # we are not using the algo stack to impact weights, and so the paper
    # trading strategy does not see the same actions as we are doing.
    i = 0
    parent.adjust(1e6)
    parent.update(dts[i])
    assert parent.price == pytest.approx(100.0)
    assert parent.value == 1e6

    i = 1
    parent.update(dts[i])
    # On this step, we decide to put a trade on c1 vs c2 and track it as a strategy
    trade = Strategy("c1_vs_c2", [], children=["c1", "c2"], parent=parent)
    trade.setup_from_parent()
    trade.update(parent.now)

    assert trade.price == pytest.approx(100.0)
    assert trade.value == 0

    # Allocate capital to the trade
    parent.allocate(1e5, trade.name)
    assert trade.value == 1e5
    assert trade.price == pytest.approx(100.0)

    # Go long 'c1' and short 'c2'
    trade.rebalance(1.0, "c1")
    trade.rebalance(-1.0, "c2")

    assert parent.universe[trade.name][dts[i]] == pytest.approx(100.0)
    assert parent.positions["c1"][dts[i]] == 1e3
    assert parent.positions["c2"][dts[i]] == -1e3

    i = 2
    parent.update(dts[i])
    assert trade.value == 1e5 + 10 * 1e3
    assert parent.value == 1e6 + 10 * 1e3

    # On this step, we close the trade, and allocate capital back to the parent
    trade.flatten()
    trade.update(trade.now)  # Need to update after flattening (for now)
    parent.allocate(-trade.capital, trade.name)
    assert trade.value == 0
    assert trade.capital == 0
    assert parent.value == 1e6 + 10 * 1e3
    assert parent.capital == parent.value
    assert parent.positions["c1"][dts[i]] == pytest.approx(0.0)
    assert parent.positions["c2"][dts[i]] == pytest.approx(0.0)

    i = 3
    parent.update(dts[i])
    # Just make sure we can update one step beyond closing

    # Note that "trade" is still a child of parent, and it also has children,
    # so it will keep getting updated (and paper trading will still happen).
    assert trade.value == 0
    assert trade.capital == 0
    assert trade.values[dts[i]] == pytest.approx(0.0)


def test_dynamic_strategy2():

    # Start with an empty parent
    parent = Strategy("p", [], [])

    dts = pd.date_range("2010-01-01", periods=4)
    data = pd.DataFrame(index=dts, columns=["c1", "c2", "c3"], data=100.0)
    data.loc[dts[2], "c1"] = 105.0
    data.loc[dts[2], "c2"] = 95.0
    data.loc[dts[3], "c1"] = 101.0
    data.loc[dts[3], "c2"] = 99.0
    parent.setup(data)

    i = 0
    parent.adjust(1e6)
    parent.update(dts[i])
    assert parent.price == pytest.approx(100.0)
    assert parent.value == 1e6

    i = 1
    parent.update(dts[i])
    # On this step, we decide to put a trade on c1 vs c2 and track it as a strategy
    def trade_c1_vs_c2(strategy):
        if strategy.now == dts[1]:
            strategy.rebalance(1.0, "c1")
            strategy.rebalance(-1.0, "c2")

    trade = Strategy("c1_vs_c2", [trade_c1_vs_c2], children=["c1", "c2"], parent=parent)
    trade.setup_from_parent()
    trade.update(parent.now)

    assert trade.price == pytest.approx(100.0)
    assert trade.value == 0

    # Allocate capital to the trade
    parent.allocate(1e5, trade.name)
    assert trade.value == 1e5
    assert trade.price == pytest.approx(100.0)

    # Run the strategy for the timestep
    parent.run()

    assert parent.universe[trade.name][dts[i]] == pytest.approx(100.0)
    assert np.isnan(parent.universe[trade.name][dts[0]])
    assert parent.positions["c1"][dts[i]] == 1e3
    assert parent.positions["c2"][dts[i]] == -1e3

    i = 2
    parent.update(dts[i])
    trade = parent[trade.name]
    assert trade.value == 1e5 + 10 * 1e3
    assert parent.value == 1e6 + 10 * 1e3
    assert trade.price == pytest.approx(110.0)

    # Next we close the trade by flattening positions
    trade.flatten()
    trade.update(trade.now)  # Need to update after flattening (for now)
    assert trade.price == pytest.approx(110.0)

    # Finally we allocate capital back to the parent to be re-deployed
    parent.allocate(-trade.capital, trade.name)
    assert trade.value == 0
    assert trade.capital == 0

    assert trade.price == pytest.approx(
        110.0
    )  # Price stays the same even after capital de-allocated
    assert parent.value == 1e6 + 10 * 1e3
    assert parent.capital == parent.value
    assert parent.positions["c1"][dts[i]] == pytest.approx(0.0)
    assert parent.positions["c2"][dts[i]] == pytest.approx(0.0)

    i = 3
    parent.update(dts[i])
    # Just make sure we can update one step beyond closing

    assert parent.value == 1e6 + 10 * 1e3

    # Note that "trade" is still a child of parent, and it also has children,
    # so it will keep getting updated (and paper trading will still happen).
    assert trade.value == 0
    assert trade.capital == 0
    assert trade.values[dts[i]] == pytest.approx(0.0)

    # Paper trading price, as asset prices have moved, paper trading price
    # keeps updating. Note that if the flattening of the position was part
    # of the definition of trade_c1_vs_c2, then the paper trading price
    # would be fixed after flattening, as it would apply to both real and paper.
    assert trade.price == pytest.approx(102.0)
    assert parent.universe[trade.name][dts[i]] == pytest.approx(102.0)


def test_outlays():
    c1 = SecurityBase("c1")
    c2 = SecurityBase("c2")
    s = StrategyBase("p", [c1, c2])

    c1 = s["c1"]
    c2 = s["c2"]

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100)
    data.loc[dts[0], "c1"] = 105
    data.loc[dts[0], "c2"] = 95

    s.setup(data)

    i = 0
    s.update(dts[i], data.loc[dts[i]])

    # allocate 1000 to strategy
    s.adjust(1000)

    # now let's see what happens when we allocate 500 to each child
    c1.allocate(500)
    c2.allocate(500)

    # calling outlays should automatically update the strategy, since stale
    assert c1.outlays[dts[0]] == (4 * 105)
    assert c2.outlays[dts[0]] == (5 * 95)

    assert c1.data["outlay"][dts[0]] == (4 * 105)
    assert c2.data["outlay"][dts[0]] == (5 * 95)

    i = 1
    s.update(dts[i], data.loc[dts[i]])

    c1.allocate(-400)
    c2.allocate(100)

    # out update
    assert c1.outlays[dts[1]] == (-4 * 100)
    assert c2.outlays[dts[1]] == 100

    assert c1.data["outlay"][dts[1]] == (-4 * 100)
    assert c2.data["outlay"][dts[1]] == 100


@pytest.mark.parametrize("strategy_type,security_type", [(Strategy, bt.Security), (FixedIncomeStrategy, FixedIncomeSecurity)])
@pytest.mark.parametrize("spread", [0.0, 2.0])
def test_security_history_aggregation_preserves_nested_trades(strategy_type, security_type, spread):
    dates = pd.date_range("2020-01-01", periods=3)
    prices = pd.DataFrame({"a": [100.0, 110.0, 120.0]}, index=dates)
    root = strategy_type("root", children=[strategy_type("left", children=[security_type("a")]), strategy_type("right", children=[security_type("a")])])
    root.setup(prices, bidoffer=prices * 0 + spread)
    root.adjust(1000)
    root.update(dates[0])
    root.allocate(600, "left")
    root.allocate(400, "right")
    for date, quantities in zip(dates, [(5, -2), (4, -1), (0, 0)]):
        root.update(date)
        for sleeve, quantity in zip(["left", "right"], quantities):
            security = root[sleeve]["a"]
            security.transact(quantity - security.position)
        root.update(date)
    # Same-name sleeves net quantities, while outlays include each execution's spread.
    expected_positions = pd.DataFrame({"a": [3.0, 3.0, 0.0]}, index=dates)
    expected_outlays = pd.DataFrame({"a": [300 + 3.5 * spread, spread, -360 + 2.5 * spread]}, index=dates)
    pd.testing.assert_frame_equal(root.positions, expected_positions)
    pd.testing.assert_frame_equal(root.outlays, expected_outlays)
    transactions = root.get_transactions()
    expected = pd.DataFrame(
        {"price": [100 + 7 * spread / 6, 120 - 5 * spread / 6], "quantity": [3.0, -3.0]}, index=pd.MultiIndex.from_tuples([(dates[0], "a"), (dates[2], "a")], names=["Date", "Security"])
    )
    # Both sleeves pay half-spread on 7 opening and 5 closing units; net quantities remain +/-3.
    # The middle net-zero trade is still absent from this bar-based report.
    pd.testing.assert_frame_equal(transactions, expected)
    assert root.value == pytest.approx(1060 - 7 * spread)


@pytest.mark.parametrize("dtype", ["float64", "Float64", "Int64"])
@pytest.mark.parametrize("field", ["positions", "outlays"])
def test_security_history_aggregation_preserves_ragged_ownership(dtype, field):
    dates = pd.date_range("2020-01-01", periods=3, tz="UTC", name="observation")
    missing = np.nan if dtype == "float64" else pd.NA
    trace = []
    copy_challenge = False

    class HistorySecurity(SecurityBase):
        def __init__(self, name, history, price, parent):
            super().__init__(name)
            self.history = history
            self.history_price = pd.Series(price, index=dates)
            parent._add_children([self], dc=False)

        def _read_history(self, field):
            trace.append((self.name, field))
            if copy_challenge and self is a2:
                a1.history.iloc[-1] = 99
            return self.history

        @property
        def positions(self):
            return self._read_history("positions")

        @property
        def outlays(self):
            return self._read_history("outlays")

        @property
        def prices(self):
            trace.append((self.name, "prices"))
            return self.history_price

    root = StrategyBase("root")
    left = StrategyBase("left", parent=root)
    right = StrategyBase("right", parent=root)
    a1 = HistorySecurity("a", pd.Series([missing, 7], index=dates[[0, 2]], dtype=dtype), 90.0, left)
    a2 = HistorySecurity("a", pd.Series([-3, missing], index=dates[[1, 2]], dtype=dtype), 100.0, right)
    b = HistorySecurity("b", pd.Series([0, 2, 2], index=dates, dtype=dtype), 50.0, right)
    original = [leaf.history.copy(deep=True) for leaf in [a1, a2, b]]
    result = getattr(root, field)
    expected = pd.DataFrame({"a": pd.Series([missing, -3, 7], index=dates, dtype=dtype), "b": pd.Series([0, 2, 2], index=dates, dtype=dtype)})
    # Native ragged alignment does not retain a regular frequency marker.
    expected.index = pd.DatetimeIndex(list(dates), name=dates.name)
    pd.testing.assert_frame_equal(result, expected)
    assert trace == [("a", field), ("a", field), ("b", field)]
    if field == "positions":
        pd.testing.assert_frame_equal(root._positions, expected.fillna(0.0))
    # Both mutation directions protect snapshots, not just initial numerical equality.
    result.loc[dates[1], "b"] = 99
    result.index.name = "changed"
    for leaf, snapshot in zip([a1, a2, b], original):
        pd.testing.assert_series_equal(leaf.history, snapshot)
    earlier = getattr(root, field)
    b.history.iloc[1] = 42
    pd.testing.assert_frame_equal(earlier, expected)
    b.history.iloc[1] = 2
    trace.clear()
    trades = root.get_transactions()
    # Prices are all read first; repeated-name prices intentionally use the last provider.
    assert trace == [("a", "prices"), ("a", "prices"), ("b", "prices"), ("a", "positions"), ("a", "positions"), ("b", "positions")]
    index = pd.MultiIndex.from_tuples([(dates[1], "b"), (dates[2], "a")], names=["Date", "Security"])
    expected_trades = pd.DataFrame({"price": [50.0, 100.0], "quantity": pd.Series([2, 10], index=index, dtype=dtype)}, index=index)
    pd.testing.assert_frame_equal(trades, expected_trades)

    # A later provider can mutate an earlier source before aggregation finishes.
    # The first copied history must still represent its value at the original read.
    copy_challenge = True
    pd.testing.assert_frame_equal(getattr(root, field), expected)
    assert a1.history.iloc[-1] == 99


def test_child_weight_above_1():
    # check for child weights not exceeding 1
    s = StrategyBase("s")

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(np.random.randn(3, 2) + 100, index=dts, columns=["c1", "c2"])
    s.setup(data)

    i = 0
    s.update(dts[i])

    s.adjust(1e6)
    s.allocate(1e6, "c1")
    c1 = s["c1"]

    assert c1.weight <= 1


def test_fixed_commissions():
    c1 = SecurityBase("c1")
    c2 = SecurityBase("c2")
    s = StrategyBase("p", [c1, c2])
    # fixed $1 commission per transaction
    s.set_commissions(lambda q, p: 1)

    c1 = s["c1"]
    c2 = s["c2"]

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100)

    s.setup(data)

    i = 0
    s.update(dts[i], data.loc[dts[i]])

    # allocate 1000 to strategy
    s.adjust(1000)

    # now let's see what happens when we allocate 500 to each child
    c1.allocate(500)
    c2.allocate(500)

    # out update
    s.update(dts[i])

    assert c1.value == 400
    assert c2.value == 400
    assert s.capital == 198

    # de-alloc 100 from c1. This should force c1 to sell 2 units to raise at
    # least 100 (because of commissions)
    c1.allocate(-100)
    s.update(dts[i])

    assert c1.value == 200
    assert s.capital == 198 + 199

    # allocate 100 to c2. This should leave things unchaged, since c2 cannot
    # buy one unit since the commission will cause total outlay to exceed
    # allocation
    c2.allocate(100)
    s.update(dts[i])

    assert c2.value == 400
    assert s.capital == 198 + 199

    # ok try again w/ 101 allocation. This time, it should work
    c2.allocate(101)
    s.update(dts[i])

    assert c2.value == 500
    assert s.capital == 198 + 199 - 101

    # ok now let's close the whole position. Since we are closing, we expect
    # the allocation to go through, even though the outlay > amount
    c2.allocate(-500)
    s.update(dts[i])

    assert c2.value == 0
    assert s.capital == 198 + 199 - 101 + 499

    # now we are going to go short c2
    # we want to 'raise' 100 dollars. Since we need at a minimum 100, but we
    # also have commissions, we will actually short 2 units in order to raise
    # at least 100
    c2.allocate(-100)
    s.update(dts[i])

    assert c2.value == -200
    assert s.capital == 198 + 199 - 101 + 499 + 199


@pytest.mark.parametrize("integer_positions", [True, False])
@pytest.mark.parametrize("position", [0, 3, -3])
def test_positive_allocation_does_not_sell_to_pay_commission(integer_positions, position):
    strategy = StrategyBase("s", [SecurityBase("asset")])
    strategy.use_integer_positions(integer_positions)
    dates = pd.date_range("2020-01-01", periods=2)
    prices = pd.DataFrame({"asset": [1.0, 1.0]}, index=dates)
    strategy.setup(prices)
    strategy.update(dates[0])
    strategy.adjust(1000)
    security = strategy["asset"]
    security.transact(position)
    strategy.update(dates[0])
    strategy.set_commissions(lambda q, p: 2.0)
    before = (security.position, strategy.capital, strategy.value, strategy.fees.sum(), security.outlays.sum())

    security.allocate(1)
    strategy.update(dates[0])

    assert (security.position, strategy.capital, strategy.value, strategy.fees.sum(), security.outlays.sum()) == before


@pytest.mark.parametrize("integer_positions, amount, affordable_quantity", [(True, 5.0, 1.0), (False, 1.0, 1.0 / 3.0)])
def test_positive_allocation_can_remain_unfilled_after_cost_search(integer_positions, amount, affordable_quantity):
    strategy = StrategyBase("s", [SecurityBase("asset")])
    strategy.use_integer_positions(integer_positions)
    dates = pd.date_range("2020-01-01", periods=2)
    prices = pd.DataFrame({"asset": [1.0, 1.0]}, index=dates)
    strategy.setup(prices)
    strategy.update(dates[0])
    strategy.adjust(1000)
    strategy.set_commissions(lambda q, p: 2.0 * abs(q))

    # A failed search is not proof of unaffordability: principal plus fees is 3q.
    # The conservative fallback leaves cash untouched instead of retrying the search.
    assert 3.0 * affordable_quantity <= amount
    security = strategy["asset"]
    security.allocate(amount)
    strategy.update(dates[0])

    assert security.position == 0
    assert strategy.capital == strategy.value == 1000
    assert strategy.fees.sum() == security.outlays.sum() == 0


@pytest.mark.parametrize("integer_positions, expected_a, expected_cash", [(True, 9.0, 98.0), (False, 9.97, 1.0)])
def test_long_only_backtest_does_not_short_to_pay_commission(integer_positions, expected_a, expected_cash):
    dates = pd.date_range("2020-01-01", periods=3)
    prices = pd.DataFrame({"A": [100.0] * 3, "B": [1.0] * 3}, index=dates)
    strategy = Strategy("long-only", [bt.algos.RunOnce(), bt.algos.WeighSpecified(A=0.999, B=0.001), bt.algos.Rebalance()])
    backtest = bt.Backtest(strategy, prices, initial_capital=1000, integer_positions=integer_positions, commissions=lambda q, p: 2.0, progress_bar=False)
    backtest.run()

    # Only A trades: its two-unit fee leaves 998 in cash plus holdings.
    np.testing.assert_allclose(backtest.strategy.positions["A"].iloc[1:], expected_a, rtol=0, atol=1e-12)
    assert backtest.strategy.positions["B"].eq(0).all()
    assert backtest.strategy.capital == pytest.approx(expected_cash, rel=0, abs=1e-10)
    assert backtest.strategy.value == 998
    assert backtest.strategy.fees.sum() == 2


def test_integer_positions_with_nonlinear_commissions():
    c = SecurityBase("c")
    s = StrategyBase("s", [c])

    def commissions(q, p):
        return max(0.35, min(abs(q) * 0.0035, abs(q) * p * 0.01))

    s.set_commissions(commissions)
    c = s["c"]

    dts = pd.date_range("2010-01-01", periods=1)
    data = pd.DataFrame(index=dts, columns=["c"], data=1.0)
    s.setup(data)
    s.update(dts[0], data.loc[dts[0]])
    s.adjust(1000)

    # Rebalancing from a short position used to skip the affordable quantity
    # of 285 and raise a "commission fn is not smooth" RuntimeError.
    c._position = -100
    c.update(dts[0], data.loc[dts[0]])
    c.allocate(286)

    assert c.position == 185
    assert s.capital == pytest.approx(1000 - 285.9975)


def _security_with_stepped_commissions(price, capital, position, big_fee):
    """A whole-share security whose fee jumps from 1 to big_fee at 100 shares."""
    c = SecurityBase("c")
    s = StrategyBase("s", [c])
    s.set_commissions(lambda q, p: 1.0 if abs(q) < 100 else big_fee)
    c = s["c"]

    dts = pd.date_range("2010-01-01", periods=1)
    data = pd.DataFrame(index=dts, columns=["c"], data=price)
    s.setup(data)
    s.update(dts[0], data.loc[dts[0]])
    s.adjust(capital)
    c._position = position
    c.update(dts[0], data.loc[dts[0]])
    return s, c


def test_integer_positions_buy_below_a_commission_step():
    s, c = _security_with_stepped_commissions(price=1.0, capital=1000, position=0, big_fee=5.0)

    # 100 shares cost 100 + 5 and do not fit in 103; 99 shares cost 99 + 1 and do.
    # The search used to bounce between 99 and 102 shares and raise a
    # "commission fn is not smooth" RuntimeError.
    c.allocate(103)

    assert c.position == 99
    assert s.capital == pytest.approx(1000 - 100)


def test_integer_positions_sell_past_a_commission_step():
    s, c = _security_with_stepped_commissions(price=1.0, capital=1000, position=500, big_fee=50.0)

    # 99 shares raise 99 - 1 and 100 shares raise 100 - 50, both short of 99. The
    # fewest that raise it is 149, for 149 - 50. No quantity the search tried
    # raised enough, so it used to raise the same RuntimeError.
    c.allocate(-99)

    assert c.position == 351
    assert s.capital == pytest.approx(1000 + 99)


def test_integer_positions_search_does_not_cycle_at_a_commission_step():
    s, c = _security_with_stepped_commissions(price=0.06, capital=3720.88, position=-10699, big_fee=5.0)

    # 99 shares cost 5.94 + 1 and fit in 7.56; 100 shares cost 6 + 5 and do not.
    # The search used to alternate between 43 and 109 shares, each as far from
    # the amount as the other, until it gave up as a "potentially infinite loop".
    c.allocate(7.56)

    assert c.position == -10600
    assert s.capital == pytest.approx(3720.88 - 6.94)


def test_integer_positions_commission_search_rejects_unrepresentable_midpoint():
    s, c = _security_with_stepped_commissions(price=1e-8, capital=1e9, position=0, big_fee=5.0)
    s.set_commissions(lambda q, p: 1.0 if abs(q) < 1e16 else 5.0)

    # At this size, adjacent representable quantities differ by two shares.
    # Rounding the midpoint to an endpoint must not leave bisection looping.
    with pytest.raises(RuntimeError, match="floating-point precision"):
        c.allocate(100_000_003.0)

    assert c.position == 0
    assert s.capital == 1e9


@pytest.mark.parametrize("price", [1.0, -1.0])
def test_fractional_positions_buy_below_a_commission_step(price):
    s, c = _security_with_stepped_commissions(price=price, capital=1000, position=0, big_fee=5.0)
    s.use_integer_positions(False)

    # Just under 100 shares cost 100 + 1 and 100 shares cost 100 + 5, so no
    # quantity costs 103. The search used to alternate between 98 and 102 shares
    # until it gave up as a "potentially infinite loop".
    c.allocate(103)

    assert c.position == price * np.nextafter(100, 0)
    assert s.capital == pytest.approx(1000 - 101)


def test_fractional_positions_sell_past_a_commission_step():
    s, c = _security_with_stepped_commissions(price=1.0, capital=1000, position=500, big_fee=50.0)
    s.use_integer_positions(False)

    # Fewer than 100 shares raise less than 99 and 100 shares raise 100 - 50.
    # The fewest that raise 99.5 is 149.5, for 149.5 - 50. The search used to stop
    # at 100.5 shares with a "commission fn is not smooth" RuntimeError.
    c.allocate(-99.5)

    assert c.position == pytest.approx(350.5)
    assert s.capital == pytest.approx(1000 + 99.5)


def test_fractional_positions_commission_rounded_to_cents():
    s, c = _security_with_stepped_commissions(price=40.0, capital=10000, position=0, big_fee=5.0)
    s.use_integer_positions(False)
    s.set_commissions(lambda q, p: round(abs(q) * p * 0.003, 2))

    # The fee goes from 3.00 to 3.01 for an order of 1001.6666..., which takes the
    # outlay from 1004.6666... to 1004.6766... and past 1004.67.
    c.allocate(1004.67)

    assert c.position == pytest.approx(3.005 / 0.003 / 40)
    assert s.capital == pytest.approx(10000 - 3.005 / 0.003 - 3)
    assert c.outlay(np.nextafter(c.position, np.inf))[0] > 1004.67


def test_set_commissions_after_setup_updates_paper_portfolio():
    dates = pd.bdate_range("2020-01-01", periods=3)
    prices = pd.DataFrame({"a": [100.0, 102.0, 104.0]}, index=dates)
    leaf = bt.Strategy(
        "leaf",
        algos=[bt.algos.RunOnDate(dates[1]), bt.algos.SelectAll(), bt.algos.WeighEqually(), bt.algos.Rebalance()],
        children=["a"],
    )
    root = bt.Strategy("root", children=[leaf])
    root.setup(prices)

    def commission(q, p):
        return 10.0 if q else 0.0

    root.set_commissions(commission)
    for date in dates:
        root.update(date)

    child = root["leaf"]
    assert child._paper.fees.loc[dates[1]] == pytest.approx(10.0)
    assert child.prices.loc[dates[1]] < child.prices.loc[dates[0]]


@pytest.mark.parametrize("before_setup", [True, False])
def test_paper_portfolio_applies_commission_override_once(before_setup):
    class DoubledCommission(bt.Strategy):
        def set_commissions(self, fn):
            super().set_commissions(lambda q, p: 2 * fn(q, p))

    dates = pd.date_range("2020-01-01", periods=2)
    prices = pd.DataFrame({"a": [100.0, 102.0]}, index=dates)
    trade = [bt.algos.RunOnDate(dates[1]), bt.algos.WeighSpecified(a=1.0), bt.algos.Rebalance()]
    root = bt.Strategy("root", children=[DoubledCommission("leaf", trade, ["a"])])

    def commission(q, p):
        return 10.0 if q else 0.0

    if before_setup:
        root.set_commissions(commission)
    root.setup(prices)
    if not before_setup:
        root.set_commissions(commission)

    root.adjust(1000.0)
    root.update(dates[0])
    root.allocate(500.0, child="leaf")
    root.update(dates[0])
    root.update(dates[1])
    root.run()
    root.update(dates[1])

    child = root["leaf"]
    assert child.fees.loc[dates[1]] == 20.0
    assert child._paper.fees.loc[dates[1]] == 20.0


def test_commission_fn_gets_signed_and_trial_quantities():
    c = SecurityBase("c")
    s = StrategyBase("s", [c])

    calls = []

    def commissions(q, p):
        calls.append(q)
        # $0.01 per share, regardless of the price
        return abs(q) * 0.01

    s.set_commissions(commissions)
    c = s["c"]

    dts = pd.date_range("2010-01-01", periods=1)
    data = pd.DataFrame(index=dts, columns=["c"], data=10.0)
    s.setup(data)
    s.update(dts[0], data.loc[dts[0]])
    s.adjust(1000)

    # buying passes a positive quantity
    c.allocate(500)
    # the commission is paid out of the allocated amount: 49 * 10 + 0.49 = 490.49 fits
    # in 500 but 50 * 10 + 0.50 = 500.50 does not
    assert c.position == 49
    assert s.capital == pytest.approx(1000 - 490.49)
    # the function is also called with the trial quantity of 50 that was never executed
    assert 50 in calls and 49 in calls
    assert calls and all(q > 0 for q in calls)

    # selling passes a negative quantity
    del calls[:]
    c.allocate(-100)
    assert c.position < 49
    assert calls and all(q < 0 for q in calls)


def test_degenerate_shorting():
    # can have situation where you short infinitely if commission/share > share
    # price
    c1 = SecurityBase("c1")
    s = StrategyBase("p", [c1])
    # $1/share commission
    s.set_commissions(lambda q, p: abs(q) * 1)

    c1 = s["c1"]

    dts = pd.date_range("2010-01-01", periods=3)
    # c1 trades at 0.01
    data = pd.DataFrame(index=dts, columns=["c1"], data=0.01)

    s.setup(data)

    i = 0
    s.update(dts[i], data.loc[dts[i]])

    s.adjust(1000)

    try:
        c1.allocate(-10)
        assert False
    except Exception as e:
        assert "full_outlay should always be approaching amount" in str(e)


def test_securitybase_allocate():
    c1 = SecurityBase("c1")
    s = StrategyBase("p", [c1])

    c1 = s["c1"]

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1"], data=100.0)
    # set the price
    data.loc[dts[0], "c1"] = 91.40246706608193
    s.setup(data)

    i = 0
    s.update(dts[i], data.loc[dts[i]])

    # allocate 100000 to strategy
    original_capital = 100000.0
    s.adjust(original_capital)
    # not integer positions
    c1.integer_positions = False
    # set the full_outlay and amount
    full_outlay = 1999.693706988672
    amount = 1999.6937069886717

    c1.allocate(amount)

    # the results that we want to be true
    assert np.isclose(full_outlay, amount, rtol=0.0)

    # check that the quantity wasn't decreased and the full_outlay == amount
    # we can get the full_outlay that was calculated by
    # original capital - current capital
    assert np.isclose(full_outlay, original_capital - s._capital, rtol=0.0)


@pytest.mark.parametrize("amount", [1e9, -1e9], ids=["buy", "sell"])
def test_securitybase_allocate_large_fractional_amount(amount):
    # No float64 quantity puts the outlay of 1e9 at 90 within 1e-8 + 1e-16 * 1e9:
    # the closest ones are an ulp of 1e9 (1.19e-7) away on either side.
    c1 = SecurityBase("c1")
    s = StrategyBase("p", [c1])

    c1 = s["c1"]

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1"], data=90.0)
    s.setup(data)
    s.update(dts[0])

    original_capital = 1e10
    s.adjust(original_capital)
    c1.integer_positions = False
    # start long so that the sale reduces a position instead of opening a short
    c1.transact(2e7)
    capital = s._capital

    c1.allocate(amount)

    assert c1.position == pytest.approx(2e7 + amount / 90.0, rel=1e-15)
    assert capital - s._capital == pytest.approx(amount, rel=1e-15)


@pytest.mark.parametrize("integer, position, fee, shares", [(True, 0, 0.0, 9765624), (True, -9765625, 20.0, 9765624), (False, -9765625, 20.0, 9765625)])
def test_securitybase_allocate_large_amount_at_whole_share_boundary(integer, position, fee, shares):
    # 7e8 / 71.68 is exactly 9765625 shares, but that outlay rounds to an ulp above 7e8
    c1 = SecurityBase("c1")
    s = StrategyBase("p", [c1])

    c1 = s["c1"]
    s.use_integer_positions(integer)

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1"], data=71.68)
    s.setup(data)
    s.update(dts[0])

    s.adjust(7e8)
    c1.transact(position)
    s.update(dts[0])
    s.set_commissions(lambda q, p: fee)
    cash = s.capital
    c1.allocate(7e8)

    # Fractional sizing preserves an exactly offsetting quotient as a full close.
    assert c1.position == position + shares
    assert cash - s.capital == pytest.approx(shares * 71.68 + fee, rel=0, abs=2e-7)
    assert s._capital >= 0


def test_securitybase_allocate_commisions():

    date_span = pd.date_range(start="10/1/2017", end="10/11/2017", freq="B")
    numper = len(date_span.values)
    comms = 0.01

    data = [
        [10, 15, 20, 25, 30, 35, 40, 45],
        [10, 10, 10, 10, 20, 20, 20, 20],
        [20, 20, 20, 30, 30, 30, 40, 40],
        [20, 10, 20, 10, 20, 10, 20, 10],
    ]
    data = [[row[i] for row in data] for i in range(len(data[0]))]  # Transpose
    price = pd.DataFrame(data=data, index=date_span)
    price.columns = ["a", "b", "c", "d"]
    # price = price[['a', 'b']]

    sig1 = pd.DataFrame(price["a"] >= price["b"] + 10, columns=["a"])
    sig2 = pd.DataFrame(price["a"] < price["b"] + 10, columns=["b"])
    signal = sig1.join(sig2)

    signal1 = price.diff(1) > 0
    signal2 = price.diff(1) < 0

    tw = price.copy()
    tw.loc[:, :] = 0  # Initialize Set everything to 0

    tw[signal1] = -1.0
    tw[signal2] = 1.0

    s1 = bt.Strategy(
        "long_short",
        [bt.algos.WeighTarget(tw), bt.algos.RunDaily(), bt.algos.Rebalance()],
    )

    ####now we create the Backtest , commissions=(lambda q, p: abs(p * q) * comms)
    t = bt.Backtest(
        s1,
        price,
        initial_capital=1000000,
        commissions=(lambda q, p: abs(p * q) * comms),
        progress_bar=False,
    )

    ####and let's run it!
    res = bt.run(t)
    ########################


def test_strategybase_tree_transact():
    c1 = SecurityBase("c1")
    c2 = SecurityBase("c2")
    s = StrategyBase("p", [c1, c2])

    c1 = s["c1"]
    c2 = s["c2"]

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100)

    s.setup(data)

    i = 0
    s.update(dts[i], data.loc[dts[i]])

    s.adjust(1000)
    # since children have w == 0 this should stay in s
    s.transact(1)

    assert s.value == 1000
    assert s.capital == 1000
    assert c1.value == 0
    assert c2.value == 0

    # now allocate directly to child
    c1.transact(5)

    assert c1.position == 5
    assert c1.value == 500
    assert s.capital == 1000 - 500
    assert s.value == 1000
    assert c1.weight == pytest.approx(500.0 / 1000)
    assert c2.weight == 0

    # now transact the parent since weights are nonzero
    s.transact(2)

    assert c1.position == 6
    assert c1.value == 600
    assert s.capital == 1000 - 600
    assert s.value == 1000
    assert c1.weight == pytest.approx(600.0 / 1000)
    assert c2.weight == 0


def test_strategybase_tree_transact_child_from_strategy():
    c1 = SecurityBase("c1")
    c2 = SecurityBase("c2")
    s = StrategyBase("p", [c1, c2])
    c1 = s["c1"]
    c2 = s["c2"]

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100)

    s.setup(data)

    i = 0
    s.update(dts[i], data.loc[dts[i]])

    s.adjust(1000)
    # since children have w == 0 this should stay in s
    s.transact(1)

    assert s.value == 1000
    assert s.capital == 1000
    assert c1.value == 0
    assert c2.value == 0

    # now transact in c1
    s.transact(5, "c1")

    assert c1.position == 5
    assert c1.value == 500
    assert s.capital == 1000 - 500
    assert s.value == 1000
    assert c1.weight == pytest.approx(500.0 / 1000)
    assert c2.weight == 0


def test_strategybase_tree_transact_level2():
    c1 = SecurityBase("c1")
    c12 = copy.deepcopy(c1)
    c2 = SecurityBase("c2")
    c22 = copy.deepcopy(c2)
    s1 = StrategyBase("s1", [c1, c2])
    s2 = StrategyBase("s2", [c12, c22])
    m = StrategyBase("m", [s1, s2])

    s1 = m["s1"]
    s2 = m["s2"]

    c1 = s1["c1"]
    c2 = s1["c2"]
    c12 = s2["c1"]
    c22 = s2["c2"]

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100)

    m.setup(data)

    i = 0
    m.update(dts[i], data.loc[dts[i]])

    m.adjust(1000)
    # since children have w == 0 this should stay in s
    m.transact(1)

    assert m.value == 1000
    assert m.capital == 1000
    assert s1.value == 0
    assert s2.value == 0
    assert c1.value == 0
    assert c2.value == 0

    # now transact directly in child. No weights, so nothing happens
    s1.transact(1)

    assert m.value == 1000
    assert m.capital == 1000
    assert s1.value == 0
    assert s2.value == 0
    assert c1.value == 0
    assert c2.value == 0

    # now transact directly in child of child
    s1.allocate(500)
    c1.transact(2)

    assert s1.value == 500
    assert s1.capital == 500 - 200
    assert c1.value == 200
    assert c1.weight == pytest.approx(200.0 / 500)
    assert c1.position == 2

    assert m.capital == 1000 - 500
    assert m.value == 1000
    assert s1.weight == pytest.approx(500.0 / 1000)
    assert s2.weight == 0

    assert c12.value == 0

    # now transact directly in child again
    s1.transact(5)

    assert s1.value == 500
    assert s1.capital == 500 - 400
    assert c1.value == 400
    assert c1.weight == pytest.approx(400.0 / 500)
    assert c1.position == 4

    assert m.capital == 1000 - 500
    assert m.value == 1000
    assert s1.weight == pytest.approx(500.0 / 1000)
    assert s2.weight == 0

    assert c12.value == 0


def test_strategybase_precision():
    c1 = SecurityBase("c1")
    c2 = SecurityBase("c2")
    c3 = SecurityBase("c3")
    s = StrategyBase("p", [c1, c2, c3])
    s.use_integer_positions(False)

    c1 = s["c1"]
    c2 = s["c2"]
    c3 = s["c3"]

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2", "c3"], data=1.0)

    s.setup(data)

    i = 0
    s.update(dts[i])

    s.adjust(1.0)
    s.rebalance(0.1, "c1")
    s.rebalance(0.1, "c2")
    s.rebalance(0.1, "c3")
    s.adjust(-0.7)

    assert s.capital == pytest.approx(0.0)
    assert s.value == pytest.approx(0.3)
    assert s.price == pytest.approx(100.0)

    assert s.capital != 0  # Due to numerical precision
    assert s.value != 0.3  # Created non-zero value out of numerical precision errors
    assert s.price != 100.0

    # Make sure we can still update and calculate return
    i = 1
    s.update(dts[i])

    assert s.price == pytest.approx(100.0)
    assert s.value == pytest.approx(0.3)

    assert s.price != 100.0
    assert s.value != 0.3


def test_securitybase_transact():
    c1 = SecurityBase("c1")
    s = StrategyBase("p", [c1])

    c1 = s["c1"]

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1"], data=100.0)
    # set the price
    price = 91.40246706608193
    data.loc[dts[0], "c1"] = 91.40246706608193
    s.setup(data)

    i = 0
    s.update(dts[i])

    # allocate 100000 to strategy
    original_capital = 100000.0
    s.adjust(original_capital)
    # not integer positions
    c1.integer_positions = False
    # set the full_outlay and amount
    q = 1000.0
    amount = q * price

    c1.transact(q)

    assert np.isclose(c1.value, amount, rtol=0.0)
    assert np.isclose(c1.weight, amount / original_capital, rtol=0.0)
    assert c1.position == q
    assert np.isclose(c1.outlays.iloc[0], amount, rtol=0.0)

    assert np.isclose(s.capital, (original_capital - amount))
    assert s.weight == 1
    assert s.value == original_capital
    assert np.isclose(s.outlays[c1.name].iloc[0], amount, rtol=0.0)

    # Call again on the same step (and again) to make sure all updates are working
    c1.transact(q)
    c1.transact(q)
    assert c1.position == 3 * q
    assert np.isclose(c1.outlays.iloc[0], 3 * amount, rtol=0.0)
    assert np.isclose(c1.value, 3 * amount, rtol=0.0)

    assert np.isclose(s.capital, (original_capital - 3 * amount))
    assert s.weight == 1
    assert s.value == original_capital
    assert np.isclose(s.outlays[c1.name].iloc[0], 3 * amount, rtol=0.0)


def test_securitybase_transaction_accepts_finite_cost_components():
    dates = pd.date_range("2026-01-01", periods=1)
    security = SecurityBase("asset")
    strategy = StrategyBase("strategy", [security])
    strategy.setup(pd.DataFrame({"asset": [100.0]}, index=dates), bidoffer=pd.DataFrame({"asset": [0.0]}, index=dates))
    strategy.set_commissions(lambda quantity, price: 1.0)
    strategy.update(dates[0])
    strategy.adjust(1_000.0)
    security = strategy["asset"]

    security.transact(1.0)

    assert security.position == 1.0
    assert security._outlay == 100.0
    assert security._bidoffer_paid == 0.0
    assert strategy.capital == 899.0
    assert strategy._last_fee == 1.0


@pytest.mark.parametrize(
    ("commission", "bidoffer", "trade_price", "quantity"),
    [
        pytest.param(np.nan, 0.0, None, 1.0, id="nan-commission"),
        pytest.param(0.0, np.inf, None, 1.0, id="infinite-bidoffer"),
        pytest.param(0.0, 0.0, np.inf, 1.0, id="infinite-custom-price"),
        pytest.param(
            np.finfo(float).max,
            0.0,
            None,
            np.finfo(float).max / 100.0,
            id="finite-component-overflow",
        ),
    ],
)
def test_securitybase_transaction_rejects_nonfinite_cost_before_state_mutation(
    commission,
    bidoffer,
    trade_price,
    quantity,
):
    dates = pd.date_range("2026-01-01", periods=1)
    security = SecurityBase("asset")
    strategy = StrategyBase("strategy", [security])
    strategy.setup(
        pd.DataFrame({"asset": [100.0]}, index=dates),
        bidoffer=pd.DataFrame({"asset": [bidoffer]}, index=dates),
    )
    strategy.set_commissions(lambda q, p: commission)
    strategy.update(dates[0])
    strategy.adjust(1_000.0)
    strategy.stale = False
    security = strategy["asset"]
    state = (
        security._position,
        security._outlay,
        security._bidoffer_paid,
        security._needupdate,
        strategy._capital,
        strategy._last_fee,
        strategy._net_flows,
        strategy.stale,
        security.data.copy(deep=True),
        strategy.data.copy(deep=True),
    )

    # The leaf owns every mutation below; rejection must preserve all of them.
    with pytest.raises(ValueError, match="Transaction outlay and costs must be finite"), np.errstate(all="ignore"):
        security.transact(quantity, price=trade_price)

    assert security._position == state[0]
    assert security._outlay == state[1]
    assert security._bidoffer_paid == state[2]
    assert security._needupdate == state[3]
    assert strategy._capital == state[4]
    assert strategy._last_fee == state[5]
    assert strategy._net_flows == state[6]
    assert strategy.stale is state[7]
    pd.testing.assert_frame_equal(security.data, state[8])
    pd.testing.assert_frame_equal(strategy.data, state[9])


def test_security_setup_positions():
    c1 = SecurityBase("c1")
    c2 = SecurityBase("c2")
    s = StrategyBase("p", [c1, c2])

    c1 = s["c1"]
    c2 = s["c2"]

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100)

    s.setup(data)

    i = 0
    s.update(dts[i])

    assert c1.position == 0
    assert len(c1.positions) == 1
    assert c1.positions.iloc[0] == 0

    assert c2.position == 0
    assert len(c2.positions) == 1
    assert c2.positions.iloc[0] == 0


def test_couponpayingsecurity_setup():
    c1 = CouponPayingSecurity("c1")
    c2 = SecurityBase("c2")
    s = StrategyBase("p", [c1, c2])

    c1 = s["c1"]
    c2 = s["c2"]

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100)
    data.loc[dts[0], "c1"] = 105
    data.loc[dts[0], "c2"] = 95

    coupons = pd.DataFrame(index=dts, columns=["c1"], data=0.1)

    s.setup(data, coupons=coupons)

    i = 0
    s.update(dts[i])

    assert "coupon" in c1.data
    assert c1.coupon == pytest.approx(0.0)
    assert len(c1.coupons) == 1
    assert c1.coupons.iloc[0] == pytest.approx(0.0)

    assert "holding_cost" in c1.data
    assert c1.holding_cost == pytest.approx(0.0)
    assert len(c1.holding_costs) == 1
    assert c1.holding_costs.iloc[0] == pytest.approx(0.0)

    assert c1.price == 105
    assert len(c1.prices) == 1
    assert c1.prices.iloc[0] == 105

    assert c2.price == 95
    assert len(c2.prices) == 1
    assert c2.prices.iloc[0] == 95


def test_couponpayingsecurity_setup_costs():
    c1 = CouponPayingSecurity("c1")
    c2 = SecurityBase("c2")
    s = StrategyBase("p", [c1, c2])

    c1 = s["c1"]
    c2 = s["c2"]

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100)
    data.loc[dts[0], "c1"] = 105
    data.loc[dts[0], "c2"] = 95

    coupons = pd.DataFrame(index=dts, columns=["c1"], data=0.0)
    cost_long = pd.DataFrame(index=dts, columns=["c1"], data=0.01)
    cost_short = pd.DataFrame(index=dts, columns=["c1"], data=0.05)

    s.setup(data, coupons=coupons, cost_long=cost_long, cost_short=cost_short)

    i = 0
    s.update(dts[i])

    assert "coupon" in c1.data
    assert c1.coupon == pytest.approx(0.0)
    assert len(c1.coupons) == 1
    assert c1.coupons.iloc[0] == pytest.approx(0.0)

    assert "holding_cost" in c1.data
    assert c1.holding_cost == pytest.approx(0.0)
    assert len(c1.holding_costs) == 1
    assert c1.holding_costs.iloc[0] == pytest.approx(0.0)

    assert c1.price == 105
    assert len(c1.prices) == 1
    assert c1.prices.iloc[0] == 105

    assert c2.price == 95
    assert len(c2.prices) == 1
    assert c2.prices.iloc[0] == 95


@pytest.mark.parametrize("cost_name", ["cost_long", "cost_short"])
@pytest.mark.parametrize("preconfigured", [False, True], ids=["fresh", "configured"])
def test_couponpayingsecurity_rejects_misaligned_holding_cost_index(cost_name: str, preconfigured: bool):
    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1"], data=100.0)
    coupons = pd.DataFrame(index=dts, columns=["c1"], data=0.0)
    aligned_cost = pd.DataFrame(index=dts, columns=["c1"], data=1.0)

    # Keep both cost inputs present while reversing only the branch under test.
    reversed_cost = pd.DataFrame(index=dts[::-1], columns=["c1"], data=[23.0, 7.0, 1.0])
    costs = {"cost_long": aligned_cost, "cost_short": aligned_cost}
    costs[cost_name] = reversed_cost
    security = CouponPayingSecurity("c1")
    if preconfigured:
        security.setup(
            data,
            coupons=coupons,
            cost_long=aligned_cost,
            cost_short=aligned_cost,
        )
    state_before_setup = security.__dict__.copy()

    # Either cost input must be rejected before setup installs any partial state.
    with pytest.raises(ValueError, match=f"Index of {cost_name} must match universe data"):
        security.setup(data, coupons=coupons, **costs)

    assert security.__dict__ == state_before_setup


def test_couponpayingsecurity_carry():
    c1 = CouponPayingSecurity("c1")
    s = StrategyBase("p", [c1])

    c1 = s["c1"]

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1"], data=1.0)

    coupons = pd.DataFrame(index=dts, columns=["c1"], data=0.0)
    coupons.loc[dts[0], "c1"] = 0.1
    cost_long = pd.DataFrame(index=dts, columns=["c1"], data=0.0)
    cost_long.loc[dts[0], "c1"] = 0.01
    cost_short = pd.DataFrame(index=dts, columns=["c1"], data=0.05)

    s.setup(data, coupons=coupons, cost_long=cost_long, cost_short=cost_short)

    i = 0
    s.update(dts[i])

    # allocate 1000 to strategy
    original_capital = 1000.0
    s.adjust(original_capital)
    # set the full_outlay and amount
    q = 1000.0
    c1.transact(q)

    assert c1.coupon == pytest.approx(100.0)
    assert len(c1.coupons) == 1
    assert c1.coupons.iloc[0] == pytest.approx(100.0)
    assert c1.holding_cost == pytest.approx(10.0)
    assert len(c1.holding_costs) == 1
    assert c1.holding_costs.iloc[0] == pytest.approx(10.0)

    assert s.capital == pytest.approx(0.0)
    assert s.cash.iloc[0] == pytest.approx(0.0)

    # On this step, the coupon/costs will be accounted for from the last holding
    i = 1
    s.update(dts[i])

    assert c1.coupon == pytest.approx(0.0)
    assert len(c1.coupons) == 2
    assert c1.coupons.iloc[1] == pytest.approx(0.0)
    assert c1.holding_cost == pytest.approx(0.0)
    assert len(c1.holding_costs) == 2
    assert c1.holding_costs.iloc[1] == pytest.approx(0.0)

    assert s.capital == pytest.approx(100.0 - 10.0)
    assert s.cash.iloc[0] == pytest.approx(0.0)
    assert s.cash.iloc[1] == pytest.approx(100.0 - 10.0)

    # Go short q
    c1.transact(-2 * q)
    # Note cost is positive even though we are short.
    assert c1.holding_cost == pytest.approx(50.0)
    assert len(c1.holding_costs) == 2
    assert c1.holding_costs.iloc[1] == pytest.approx(50.0)


@pytest.mark.parametrize("dtype", ["float64", "Float64", "Int64", object])
@pytest.mark.parametrize("position", [2.0, -2.0])
def test_couponpayingsecurity_scalar_carry_observations(dtype, position):
    dates = pd.date_range("2024-01-01", periods=2)
    prices = pd.DataFrame({"asset": 100.0}, index=dates)
    strategy = StrategyBase("s", [CouponPayingSecurity("asset")])
    strategy.setup(
        prices,
        coupons=pd.DataFrame({"asset": [0, 2]}, index=dates).astype(dtype),
        cost_long=pd.DataFrame({"asset": [0, 3]}, index=dates).astype(dtype),
        cost_short=pd.DataFrame({"asset": [0, 4]}, index=dates).astype(dtype),
    )
    strategy.update(dates[0])
    strategy.adjust(1000.0)
    security = strategy["asset"]
    security.transact(position)
    strategy.update(dates[0])
    strategy.update(dates[1])

    # Coupons retain signed quantity; either holding-cost side uses its magnitude.
    assert security.coupons.loc[dates[1]] == pytest.approx(position * 2)
    assert security.holding_costs.loc[dates[1]] == pytest.approx(abs(position) * (3 if position > 0 else 4))


@pytest.mark.parametrize(
    ("multiplier", "position", "coupon", "holding_cost"),
    [(1.0, 1000.0, 50.0, 10.0), (100.0, 10.0, 50.0, 10.0), (100.0, -10.0, -50.0, 20.0)],
)
def test_couponpayingsecurity_carry_respects_multiplier(multiplier, position, coupon, holding_cost):
    # The clean price falls by the coupon, so the coupon must offset the loss whether
    # 1,000 units are held directly or as 10 contracts of 100 units.
    dates = pd.date_range("2024-01-01", periods=3)
    prices = pd.DataFrame({"asset": [1.0, 0.95, 0.95]}, index=dates)
    strategy = StrategyBase("s", [CouponPayingSecurity("asset", multiplier=multiplier)])
    strategy.setup(
        prices,
        coupons=pd.DataFrame({"asset": [0.0, 0.05, 0.0]}, index=dates),
        cost_long=pd.DataFrame({"asset": [0.0, 0.01, 0.0]}, index=dates),
        cost_short=pd.DataFrame({"asset": [0.0, 0.02, 0.0]}, index=dates),
    )
    strategy.update(dates[0])
    strategy.adjust(10_000.0)
    security = strategy["asset"]
    security.transact(position)
    strategy.update(dates[0])
    value = strategy.value

    strategy.update(dates[1])
    assert security.coupons.loc[dates[1]] == pytest.approx(coupon)
    assert security.holding_costs.loc[dates[1]] == pytest.approx(holding_cost)

    # The carry reaches cash on the next date: the coupon offsets the price drop.
    strategy.update(dates[2])
    assert strategy.value == pytest.approx(value - holding_cost)


class ObservedCarrySeries(pd.Series):
    @property
    def iloc(self):
        return self.attrs["reader"]


@pytest.mark.parametrize("position, cost_field", [(2.0, "_cost_long"), (-2.0, "_cost_short")])
def test_couponpayingsecurity_rereads_custom_carry_after_preflight(position, cost_field):
    dates = pd.date_range("2024-01-01", periods=2)
    prices = pd.DataFrame({"asset": 100.0}, index=dates)
    strategy = StrategyBase("s", [CouponPayingSecurity("asset")])
    strategy.setup(prices, coupons=prices * 0.0)
    strategy.update(dates[0])
    strategy.adjust(1000.0)
    security = strategy["asset"]
    security.transact(position)
    strategy.update(dates[0])
    readers = []
    for field, values in [("_coupons", [2.0, 3.0]), (cost_field, [4.0, 5.0])]:
        observations = ObservedCarrySeries([0.0, 0.0], index=dates)
        reader = mock.MagicMock()
        reader.__getitem__.side_effect = values
        observations.attrs["reader"] = reader
        setattr(security, field, observations)
        readers.append(reader)

    strategy.update(dates[1])

    # Preflight must not cache a custom observation: payment uses the later read.
    assert security.coupon == pytest.approx(position * 3.0)
    assert security.holding_cost == pytest.approx(abs(position) * 5.0)
    for reader in readers:
        assert reader.__getitem__.call_args_list == [mock.call(1), mock.call(1)]


@pytest.mark.parametrize("index_type", [int, np.int64, np.uint64])
@pytest.mark.parametrize("position", [2.0, -2.0])
def test_couponpayingsecurity_preserves_custom_index_comparisons(index_type, position):
    comparisons = []

    class Position(index_type):
        def __ge__(self, other):
            comparisons.append(("ge", other))
            if other < 0:
                raise RuntimeError("custom index lower-bound comparison")
            return super().__ge__(other)

        def __lt__(self, other):
            comparisons.append(("lt", other))
            return super().__lt__(other)

    dates, _, security = _coupon_update_case(position, 2.0)
    security._cost_long = pd.Series([0.0, 3.0, 0.0], index=dates)
    security._cost_short = pd.Series([0.0, 4.0, 0.0], index=dates)

    security.update(dates[1], inow=Position(1))

    # Native iloc checks the upper bound first; custom indices own those comparisons.
    assert comparisons == [("ge", 3), ("lt", -3)] * 2
    assert security._coupon == pytest.approx(position * 2.0)
    assert security._holding_cost == pytest.approx(abs(position) * (3.0 if position > 0 else 4.0))


def _coupon_update_case(position, coupon, nested=False, price=100.0):
    """Build a coupon security with one prospective coupon observation."""
    dates = pd.date_range("2010-01-01", periods=3)
    prices = pd.DataFrame({"c1": [price, price + 1.0, price + 2.0]}, index=dates)
    coupons = pd.DataFrame({"c1": [0.0, coupon, 0.0]}, index=dates)
    security = CouponPayingSecurity("c1")
    if nested:
        strategy = StrategyBase("p", [StrategyBase("child", [security])])
    else:
        strategy = StrategyBase("p", [security])
    strategy.setup(prices, coupons=coupons)
    strategy.update(dates[0])
    strategy.adjust(1_000.0)
    if nested:
        strategy.allocate(1_000.0, child="child")
    security = strategy.securities[0]
    security.transact(position)
    strategy.update(dates[0])
    return dates, strategy, security


@pytest.mark.parametrize(
    ("position", "coupon", "price"),
    [
        pytest.param(2.0, np.nan, 100.0, id="long-nan"),
        pytest.param(-2.0, np.inf, 100.0, id="short-infinity"),
        pytest.param(2.0, pd.NA, 100.0, id="long-nullable"),
        pytest.param(1e308, 1e308, 0.0, id="finite-overflow"),
    ],
)
def test_couponpayingsecurity_rejects_nonfinite_coupon_before_state_mutation(position, coupon, price):
    dates, _, security = _coupon_update_case(position, coupon, price=price)

    # Snapshot every surface owned by the first-mutation operation.
    state = (
        security.now,
        security._price,
        security._value,
        security._notl_value,
        security._last_pos,
        security._needupdate,
        security._coupon,
        security._holding_cost,
        security._capital,
        security.data.copy(deep=True),
        security._prices.copy(deep=True),
    )

    with pytest.raises(ValueError, match="Coupon payment must be finite"), np.errstate(all="raise"):
        security.update(dates[1])

    assert security.now == state[0]
    assert security._price == state[1]
    assert security._value == state[2]
    assert security._notl_value == state[3]
    assert security._last_pos == state[4]
    assert security._needupdate == state[5]
    assert security._coupon == state[6]
    assert security._holding_cost == state[7]
    assert security._capital == state[8]
    pd.testing.assert_frame_equal(security.data, state[9])
    pd.testing.assert_series_equal(security._prices, state[10])


@pytest.mark.parametrize("nested", [False, True], ids=["flat", "nested"])
def test_strategy_update_rejects_nonfinite_coupon_without_contamination(nested):
    dates, strategy, security = _coupon_update_case(2.0, np.nan, nested=nested)
    strategy_nodes = [node for node in strategy.members if isinstance(node, StrategyBase)]
    strategy.stale = True
    root_stale = strategy.stale
    strategy_state = [
        (
            node.now,
            node._value,
            node._price,
            node._last_value,
            node._last_price,
            node._last_notl_value,
            node._net_flows,
            node._last_fee,
            node._capital,
            node.data.copy(deep=True),
        )
        for node in strategy_nodes
    ]
    security_data = security.data.copy(deep=True)

    # The caller must reject before either its own or the Security's clock advances.
    with pytest.raises(ValueError, match="Coupon payment must be finite"), np.errstate(all="raise"):
        strategy.update(dates[1])

    assert strategy.stale is root_stale
    for node, state in zip(strategy_nodes, strategy_state, strict=True):
        assert node.now == state[0]
        assert node._value == state[1]
        assert node._price == state[2]
        assert node._last_value == state[3]
        assert node._last_price == state[4]
        assert node._last_notl_value == state[5]
        assert node._net_flows == state[6]
        assert node._last_fee == state[7]
        assert node._capital == state[8]
        pd.testing.assert_frame_equal(node.data, state[9])
    pd.testing.assert_frame_equal(security.data, security_data)

    # Correcting the same observation must permit a retry with the original position.
    security._coupons.loc[dates[1]] = 1.0
    strategy.update(dates[1])
    assert security.coupon == pytest.approx(2.0)
    assert np.isfinite(security.data.loc[dates[1]]).all()
    assert np.isfinite(strategy.data.loc[dates[1]]).all()

    strategy.update(dates[2])
    assert np.isfinite(strategy.prices).all()
    assert np.isfinite(strategy.prices.pct_change().dropna()).all()


def test_strategy_update_preflights_coupon_on_paper_portfolio():
    dates = pd.date_range("2010-01-01", periods=3)
    prices = pd.DataFrame({"asset": 100.0}, index=dates)
    coupons = pd.DataFrame({"asset": [0.0, np.nan, 0.0]}, index=dates)
    child = Strategy(
        "child",
        [bt.algos.RunOnce(), bt.algos.WeighSpecified(asset=1.0), bt.algos.Rebalance()],
        children=[CouponPayingSecurity("asset", fixed_income=False)],
    )
    root = Strategy("root", children=[child])
    root.setup(prices, coupons=coupons)
    root.adjust(1_000.0)
    root.update(dates[0])
    child = root["child"]
    nodes = root.members + child._paper.members
    state = [(node.now, node._capital, node._value, node.data.copy(deep=True)) for node in nodes]

    # The paper position is the only active consumer of the missing coupon.
    assert child["asset"].position == 0.0
    assert child._paper["asset"].position > 0.0
    with pytest.raises(ValueError, match="Coupon payment must be finite"):
        root.update(dates[1])

    for node, previous in zip(nodes, state, strict=True):
        assert (node.now, node._capital, node._value) == previous[:3]
        pd.testing.assert_frame_equal(node.data, previous[3])

    child._paper["asset"]._coupons.loc[dates[1]] = 0.25
    root.update(dates[1])
    assert child._paper["asset"].coupon == pytest.approx(child._paper["asset"].position * 0.25)
    assert np.isfinite(root.data.loc[dates[1]]).all()


def test_strategy_update_preflights_all_coupons_before_updating_a_sibling():
    dates = pd.date_range("2010-01-01", periods=2)
    prices = pd.DataFrame({"first": 100.0, "second": 100.0}, index=dates)
    coupons = pd.DataFrame({"first": [0.0, 0.25], "second": [0.0, np.nan]}, index=dates)
    strategy = StrategyBase(
        "p",
        [CouponPayingSecurity("first"), CouponPayingSecurity("second")],
    )
    strategy.setup(prices, coupons=coupons)
    strategy.update(dates[0])
    strategy.adjust(1_000.0)
    for security in strategy.securities:
        security.transact(1.0)
    strategy.update(dates[0])
    state = [(node.now, node._capital, node.data.copy(deep=True)) for node in strategy.members]

    # A bad later sibling must be found before the valid first child pays its coupon.
    with pytest.raises(ValueError, match="Coupon payment must be finite"), np.errstate(all="raise"):
        strategy.update(dates[1])

    for node, previous in zip(strategy.members, state, strict=True):
        assert node.now == previous[0]
        assert node._capital == previous[1]
        pd.testing.assert_frame_equal(node.data, previous[2])

    strategy["second"]._coupons.loc[dates[1]] = 0.5
    strategy.update(dates[1])
    assert strategy["first"].coupon == pytest.approx(0.25)
    assert strategy["second"].coupon == pytest.approx(0.5)


@pytest.mark.parametrize("coupon", [np.nan, pd.NA, np.inf, -np.inf])
def test_couponpayingsecurity_ignores_unapplied_nonfinite_coupon(coupon):
    dates, _, security = _coupon_update_case(0.0, coupon)

    # With no position, no coupon arithmetic should consume the observation.
    with np.errstate(all="raise"):
        security.update(dates[1])

    assert security.coupon == pytest.approx(0.0)
    assert security.coupons.loc[dates[1]] == pytest.approx(0.0)
    assert security._capital == pytest.approx(0.0)


@pytest.mark.parametrize("direction", [1.0, -1.0], ids=["long", "short"])
@pytest.mark.parametrize("coupon", [1e17, -1e17], ids=["positive-coupon", "negative-coupon"])
def test_couponpayingsecurity_preserves_finite_coupon_on_small_position(direction, coupon):
    dates = pd.date_range("2010-01-01", periods=3)
    prices = pd.DataFrame({"asset": 1e17}, index=dates)
    coupons = pd.DataFrame({"asset": [0.0, coupon, 0.0]}, index=dates)
    strategy = StrategyBase("p", [CouponPayingSecurity("asset", fixed_income=False)])
    strategy.setup(prices, coupons=coupons)
    strategy.adjust(1000.0)
    strategy.update(dates[0])
    security = strategy["asset"]

    # Two actionable trades can leave a nonzero position below the zero tolerance.
    security.transact(direction * 1e-15)
    strategy.update(dates[0])
    security.transact(direction * -9.5e-16)
    strategy.update(dates[0])
    assert 0.0 < abs(security.position) < 1e-16
    expected_payment = security.position * coupon
    before_capital = strategy.capital

    strategy.update(dates[1])
    assert security.coupon == expected_payment
    assert security.coupons.loc[dates[1]] == expected_payment
    assert security._capital == expected_payment
    strategy.update(dates[2])
    assert strategy.capital == before_capital + expected_payment


def _holding_cost_update_case(position, cost_long, cost_short, price=100.0, nested=False):
    """Build an open coupon security with a prospective carrying-cost observation."""
    dates = pd.date_range("2010-01-01", periods=3)
    prices = pd.DataFrame({"c1": [price, price, price]}, index=dates)
    coupons = pd.DataFrame({"c1": [0.0, 0.0, 0.0]}, index=dates)
    costs = {
        "cost_long": pd.DataFrame({"c1": [0.0, cost_long, 0.0]}, index=dates),
        "cost_short": pd.DataFrame({"c1": [0.0, cost_short, 0.0]}, index=dates),
    }
    security = CouponPayingSecurity("c1")
    if nested:
        strategy = StrategyBase("p", [StrategyBase("child", [security])])
    else:
        strategy = StrategyBase("p", [security])
    strategy.setup(prices, coupons=coupons, **costs)
    strategy.update(dates[0])
    strategy.adjust(1_000.0)
    if nested:
        strategy.allocate(1_000.0, child="child")
    security = strategy.securities[0]
    security.transact(position)
    strategy.update(dates[0])
    return dates, strategy, security


@pytest.mark.parametrize(
    ("position", "cost_long", "cost_short", "price"),
    [
        pytest.param(5.0, np.nan, 0.0, 100.0, id="long-nan"),
        pytest.param(-5.0, 0.0, np.inf, 100.0, id="short-infinity"),
        pytest.param(5.0, pd.NA, 0.0, 100.0, id="long-nullable"),
        pytest.param(1e308, 1e308, 0.0, 0.0, id="finite-overflow"),
        pytest.param(np.float64(1e308), 1e308, 0.0, 0.0, id="numpy-overflow"),
    ],
)
def test_couponpayingsecurity_rejects_nonfinite_holding_cost_before_state_mutation(
    position,
    cost_long,
    cost_short,
    price,
):
    dates, _, security = _holding_cost_update_case(position, cost_long, cost_short, price)

    # Snapshot every surface owned by the first-mutation operation.
    state = (
        security.now,
        security._price,
        security._value,
        security._notl_value,
        security._last_pos,
        security._needupdate,
        security._coupon,
        security._holding_cost,
        security._capital,
        security.data.copy(deep=True),
        security._prices.copy(deep=True),
    )

    with pytest.raises(ValueError, match="Holding cost must be finite"), np.errstate(all="raise"):
        security.update(dates[1])

    assert security.now == state[0]
    assert security._price == state[1]
    assert security._value == state[2]
    assert security._notl_value == state[3]
    assert security._last_pos == state[4]
    assert security._needupdate == state[5]
    assert security._coupon == state[6]
    assert security._holding_cost == state[7]
    assert security._capital == state[8]
    pd.testing.assert_frame_equal(security.data, state[9])
    pd.testing.assert_series_equal(security._prices, state[10])


@pytest.mark.parametrize("nested", [False, True], ids=["flat", "nested"])
def test_strategy_update_rejects_nonfinite_holding_cost_without_contamination(nested):
    dates, strategy, security = _holding_cost_update_case(5.0, np.nan, 0.0, nested=nested)
    strategy_nodes = [node for node in strategy.members if isinstance(node, StrategyBase)]
    strategy.stale = True
    root_stale = strategy.stale
    strategy_state = [
        (
            node.now,
            node._value,
            node._price,
            node._last_value,
            node._last_price,
            node._last_notl_value,
            node._net_flows,
            node._last_fee,
            node._capital,
            node.data.copy(deep=True),
        )
        for node in strategy_nodes
    ]
    security_data = security.data.copy(deep=True)

    # The root must preflight every descendant before any Strategy mutates.
    with pytest.raises(ValueError, match="Holding cost must be finite"), np.errstate(all="raise"):
        strategy.update(dates[1])

    assert strategy.stale is root_stale
    for node, state in zip(strategy_nodes, strategy_state, strict=True):
        assert node.now == state[0]
        assert node._value == state[1]
        assert node._price == state[2]
        assert node._last_value == state[3]
        assert node._last_price == state[4]
        assert node._last_notl_value == state[5]
        assert node._net_flows == state[6]
        assert node._last_fee == state[7]
        assert node._capital == state[8]
        pd.testing.assert_frame_equal(node.data, state[9])
    pd.testing.assert_frame_equal(security.data, security_data)

    # Correcting the public input permits a same-date retry with finite history.
    security._cost_long.loc[dates[1]] = 0.25
    strategy.update(dates[1])
    assert security.holding_cost == pytest.approx(1.25)
    assert np.isfinite(security.data.loc[dates[1]]).all()
    assert np.isfinite(strategy.data.loc[dates[1]]).all()

    strategy.update(dates[2])
    assert np.isfinite(strategy.prices).all()
    assert np.isfinite(strategy.prices.pct_change().dropna()).all()


@pytest.mark.parametrize("update_child", [False, True], ids=["root-update", "child-update"])
@pytest.mark.parametrize("paper_only", [False, True], ids=["child-specific-costs", "paper-position"])
def test_nested_holding_cost_rejection_preserves_calling_strategies(update_child, paper_only):
    dates = pd.date_range("2010-01-01", periods=3)
    prices = pd.DataFrame({"asset": 100.0}, index=dates)
    coupons = prices * 0.0
    costs = pd.DataFrame({"asset": [0.0, np.nan, 0.0]}, index=dates)
    root = Strategy("root")
    if paper_only:
        child = Strategy(
            "child",
            [bt.algos.RunOnce(), bt.algos.WeighSpecified(asset=1.0), bt.algos.Rebalance()],
            children=[CouponPayingSecurity("asset", fixed_income=False)],
        )
        root = Strategy("root", children=[child])
        root.setup(prices, coupons=coupons, cost_long=costs)
    else:
        root.setup(prices, coupons=coupons)
        child = StrategyBase("child", parent=root, children=[CouponPayingSecurity("asset")])
        child.setup_from_parent(cost_long=costs)
    root.adjust(1000.0)
    root.update(dates[0])
    child = root["child"]
    if not paper_only:
        child.allocate(1000.0)
        child["asset"].transact(5.0)
        root.update(dates[0])
    else:
        assert child["asset"].position == 0.0
        assert child._paper["asset"].position > 0.0

    nodes = root.members + child._paper.members
    state = [(node.now, node._capital, node._value, node._price, node.data.copy()) for node in nodes]
    root.stale = True
    target = child if update_child else root
    with pytest.raises(ValueError, match="Holding cost must be finite"):
        target.update(dates[1])

    assert root.stale
    for node, previous in zip(nodes, state):
        assert (node.now, node._capital, node._value, node._price) == previous[:4]
        pd.testing.assert_frame_equal(node.data, previous[4])

    for strategy in (child, child._paper):
        strategy["asset"]._cost_long.loc[dates[1]] = 0.25
    root.update(dates[1])
    root.update(dates[2])
    assert np.isfinite(root.prices).all()
    assert np.isfinite(child.prices).all()
    assert np.isfinite(child._paper.prices).all()


def test_strategy_update_preflights_all_holding_costs_before_updating_a_sibling():
    dates = pd.date_range("2010-01-01", periods=2)
    prices = pd.DataFrame({"first": 100.0, "second": 100.0}, index=dates)
    coupons = pd.DataFrame({"first": 0.0, "second": 0.0}, index=dates)
    cost_long = pd.DataFrame({"first": [0.0, 0.25], "second": [0.0, np.nan]}, index=dates)
    strategy = StrategyBase(
        "p",
        [CouponPayingSecurity("first"), CouponPayingSecurity("second")],
    )
    strategy.setup(prices, coupons=coupons, cost_long=cost_long)
    strategy.update(dates[0])
    strategy.adjust(1_000.0)
    for security in strategy.securities:
        security.transact(1.0)
    strategy.update(dates[0])
    state = [(node.now, node._capital, node.data.copy(deep=True)) for node in strategy.members]

    # The invalid later sibling must be found before the valid first child runs.
    with pytest.raises(ValueError, match="Holding cost must be finite"), np.errstate(all="raise"):
        strategy.update(dates[1])

    for node, previous in zip(strategy.members, state, strict=True):
        assert node.now == previous[0]
        assert node._capital == previous[1]
        pd.testing.assert_frame_equal(node.data, previous[2])

    strategy["second"]._cost_long.loc[dates[1]] = 0.5
    strategy.update(dates[1])
    assert strategy["first"].holding_cost == pytest.approx(0.25)
    assert strategy["second"].holding_cost == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("position", "cost_long", "cost_short", "expected"),
    [
        pytest.param(0.0, pd.NA, np.inf, 0.0, id="closed"),
        pytest.param(5.0, 0.25, pd.NA, 1.25, id="long-ignores-short"),
        pytest.param(-5.0, np.nan, 0.25, 1.25, id="short-ignores-long"),
    ],
)
def test_couponpayingsecurity_ignores_unapplied_nonfinite_holding_cost(
    position,
    cost_long,
    cost_short,
    expected,
):
    dates, _, security = _holding_cost_update_case(position, cost_long, cost_short)

    security.update(dates[1])

    assert security.holding_cost == pytest.approx(expected)
    assert security.holding_costs.loc[dates[1]] == pytest.approx(expected)


def test_couponpayingsecurity_transact():
    c1 = CouponPayingSecurity("c1")
    s = StrategyBase("p", [c1])

    c1 = s["c1"]

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1"], data=100.0)
    # set the price
    price = 91.40246706608193
    data.loc[dts[0], "c1"] = 91.40246706608193
    data.loc[dts[1], "c1"] = 91.40246706608193

    coupon = 0.1
    coupons = pd.DataFrame(index=dts, columns=["c1"], data=0.0)
    coupons.loc[dts[0], "c1"] = coupon

    s.setup(data, coupons=coupons)

    i = 0
    s.update(dts[i])

    # allocate 100000 to strategy
    original_capital = 100000.0
    s.adjust(original_capital)
    # set the full_outlay and amount
    q = 1000.0
    amount = q * price
    c1.transact(q)

    # The coupon is nonzero, but will only be counted in "value" the next day
    assert c1.coupon == coupon * q
    assert len(c1.coupons) == 1
    assert c1.coupons.iloc[0] == coupon * q

    assert np.isclose(c1.value, amount, rtol=0.0)
    assert np.isclose(c1.weight, amount / original_capital, rtol=0.0)
    assert c1.position == q

    assert s.capital == (original_capital - amount)
    assert s.cash.iloc[0] == (original_capital - amount)
    assert s.weight == 1
    assert s.value == original_capital

    assert c1._capital == coupon * q

    # On this step, the coupon will be paid
    i = 1
    s.update(dts[i])
    new_capital = original_capital + coupon * q
    assert c1.coupon == 0
    assert len(c1.coupons) == 2
    assert c1.coupons.iloc[0] == coupon * q
    assert c1.coupons.iloc[1] == 0

    assert np.isclose(c1.value, amount, rtol=0.0)
    assert np.isclose(c1.weight, amount / new_capital, rtol=0.0)
    assert c1.position == q

    assert s.capital == (new_capital - amount)
    assert s.weight == 1
    assert s.value == new_capital
    assert s.cash.iloc[0] == (original_capital - amount)
    assert s.cash.iloc[1] == (new_capital - amount)

    assert c1._capital == 0

    # Close the position
    c1.transact(-q)

    assert c1.coupon == 0
    assert len(c1.coupons) == 2
    assert c1.coupons.iloc[0] == coupon * q
    assert c1.coupons.iloc[1] == 0

    assert np.isclose(c1.value, 0.0, rtol=0.0)
    assert np.isclose(c1.weight, 0.0 / new_capital, rtol=0.0)
    assert c1.position == 0

    assert s.capital == new_capital
    assert s.weight == 1
    assert s.value == new_capital
    assert s.cash.iloc[0] == (original_capital - amount)
    assert s.cash.iloc[1] == new_capital

    assert c1._capital == 0


def test_bidoffer():
    c1 = SecurityBase("c1")
    c2 = SecurityBase("c2")
    s = StrategyBase("p", [c1, c2])

    c1 = s["c1"]
    c2 = s["c2"]

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100)
    data.loc[dts[0], "c1"] = 105
    data.loc[dts[0], "c2"] = 95

    bidoffer = pd.DataFrame(index=dts, columns=["c1", "c2"], data=1.0)
    bidoffer.loc[dts[0], "c1"] = 2
    bidoffer.loc[dts[0], "c2"] = 1.5

    s.setup(data, bidoffer=bidoffer)
    s.adjust(100000)
    i = 0
    s.update(dts[i])

    assert c1.bidoffer == 2
    assert len(c1.bidoffers) == 1
    assert c1.bidoffers.iloc[0] == 2

    assert c2.bidoffer == pytest.approx(1.5)
    assert len(c2.bidoffers) == 1
    assert c2.bidoffers.iloc[0] == pytest.approx(1.5)

    # Check the outlays are adjusted for bid/offer
    s.set_commissions(lambda q, p: 0.1)

    total, outlay, fee, bidoffer = c1.outlay(100)
    assert bidoffer == 100 * 1
    assert fee == pytest.approx(0.1)
    assert outlay == 100 * (105 + 1)
    assert total == outlay + fee

    total, outlay, fee, bidoffer = c1.outlay(-100)
    assert bidoffer == 100 * 1
    assert fee == pytest.approx(0.1)
    assert outlay == -100 * (105 - 1)
    assert total == outlay + fee

    total, outlay, fee, bidoffer = c2.outlay(100)
    assert bidoffer == pytest.approx(100 * 0.75)
    assert fee == pytest.approx(0.1)
    assert outlay == pytest.approx(100 * (95 + 0.75))
    assert total == outlay + fee

    total, outlay, fee, bidoffer = c2.outlay(-100)
    assert bidoffer == pytest.approx(100 * 0.75)
    assert fee == pytest.approx(0.1)
    assert outlay == pytest.approx(-100 * (95 - 0.75))
    assert total == outlay + fee

    # Do some transactions, and check that bidoffer_paid is updated
    c1.transact(100)
    assert c1.bidoffer_paid == 100 * 1
    assert c1.bidoffers_paid.iloc[i] == c1.bidoffer_paid
    c1.transact(100)
    assert c1.bidoffer_paid == 200 * 1
    assert c1.bidoffers_paid.iloc[i] == c1.bidoffer_paid

    c2.transact(-100)
    assert c2.bidoffer_paid == pytest.approx(100 * 0.75)
    assert c2.bidoffers_paid.iloc[i] == c2.bidoffer_paid
    assert s.bidoffer_paid == pytest.approx(100 * 0.75 + 200 * 1)
    assert s.bidoffers_paid.iloc[i] == s.bidoffer_paid

    assert s.fees.iloc[i] == pytest.approx(3 * 0.1)

    i = 1
    s.update(dts[i])
    assert c1.bidoffer_paid == pytest.approx(0.0)
    assert c1.bidoffers_paid.iloc[i] == c1.bidoffer_paid
    assert c2.bidoffer_paid == pytest.approx(0.0)
    assert c2.bidoffers_paid.iloc[i] == c2.bidoffer_paid
    assert s.bidoffer_paid == pytest.approx(0.0)
    assert s.bidoffers_paid.iloc[i] == s.bidoffer_paid
    assert s.fees.iloc[i] == pytest.approx(0.0)


def test_outlay_custom():
    c1 = SecurityBase("c1")
    c2 = SecurityBase("c2")
    s = StrategyBase("p", [c1, c2])

    c1 = s["c1"]
    c2 = s["c2"]

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100)
    data.loc[dts[0], "c1"] = 105

    s.setup(data)
    s.adjust(100000)
    i = 0
    s.update(dts[i])

    # Check the outlays are adjusted for custom prices
    s.set_commissions(lambda q, p: 0.1 * p)

    total, outlay, fee, bidoffer = c1.outlay(100, 106)
    assert bidoffer == 100 * 1
    assert fee == pytest.approx(0.1 * 106)
    assert outlay == 100 * (106)
    assert total == outlay + fee

    total, outlay, fee, bidoffer = c1.outlay(-100, 106)
    assert bidoffer == -100 * 1
    assert fee == pytest.approx(0.1 * 106)
    assert outlay == -100 * 106
    assert total == outlay + fee


def test_bidoffer_custom():
    c1 = SecurityBase("c1")
    c2 = SecurityBase("c2")
    s = StrategyBase("p", [c1, c2])

    c1 = s["c1"]
    c2 = s["c2"]

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100)
    data.loc[dts[0], "c1"] = 105

    # Note: In order to access bidoffer_paid,
    # need to pass bidoffer kwarg during setup
    s.setup(data, bidoffer={})
    s.adjust(100000)
    i = 0
    s.update(dts[i])

    c1.transact(100, price=106)
    assert c1.bidoffer_paid == 100 * 1
    assert s.bidoffer_paid == c1.bidoffer_paid
    assert s.capital == 100000 - 100 * 106
    assert c1.bidoffers_paid.iloc[i] == c1.bidoffer_paid
    assert s.bidoffers_paid.iloc[i] == s.bidoffer_paid

    c1.transact(100, price=106)
    assert c1.bidoffer_paid == 200 * 1
    assert s.bidoffer_paid == c1.bidoffer_paid
    assert s.capital == 100000 - 100 * 106 - 100 * 106
    assert c1.bidoffers_paid.iloc[i] == c1.bidoffer_paid
    assert s.bidoffers_paid.iloc[i] == s.bidoffer_paid

    c1.transact(-100, price=107)
    assert c1.bidoffer_paid == 0
    assert s.bidoffer_paid == c1.bidoffer_paid
    assert s.capital == 100000 - 100 * 106 - 100 * 106 + 100 * 107
    assert c1.bidoffers_paid.iloc[i] == c1.bidoffer_paid
    assert s.bidoffers_paid.iloc[i] == s.bidoffer_paid


@pytest.mark.parametrize("with_spread", [False, True])
@pytest.mark.parametrize("september", [("ES", "Sep"), ("ES", "Sep", "Call")])
def test_transactions_keep_tuple_security_names(september, with_spread):
    dates = pd.date_range("2024-01-02", periods=2)
    june = ("ES", "Jun")
    columns = pd.Index([june, september], tupleize_cols=len(june) == len(september))
    prices = pd.DataFrame([[100.0, 105.0], [110.0, 115.0]], index=dates, columns=columns)
    strategy = Strategy("roll")
    if with_spread:
        strategy.setup(prices, bidoffer=prices * 0 + 2.0)
    else:
        strategy.setup(prices)
    strategy.adjust(1000)
    strategy.update(dates[0])
    strategy.transact(2, june)
    strategy.update(dates[0])
    strategy.update(dates[1])
    strategy.transact(-2, june)
    strategy.transact(2, september)
    strategy.update(dates[1])

    fills = [101.0, 109.0, 116.0] if with_spread else [100.0, 110.0, 115.0]
    index = pd.MultiIndex.from_tuples([(dates[0], june), (dates[1], june), (dates[1], september)], names=["Date", "Security"])
    expected = pd.DataFrame({"price": fills, "quantity": [2.0, -2.0, 2.0]}, index=index)
    pd.testing.assert_frame_equal(strategy.get_transactions(), expected)


@pytest.mark.parametrize(("multiplier", "quantity"), [(1, 2), (10, 2), (10, -2), (-2, 2), (0, 2)])
@pytest.mark.parametrize("custom_price", [False, True])
def test_transaction_prices_use_per_unit_bidoffer(multiplier, quantity, custom_price):
    dates = pd.date_range("2024-01-02", periods=3)
    data = pd.DataFrame({"asset": 100.0}, index=dates)
    strategy = StrategyBase("strategy", children=[SecurityBase("asset", multiplier=multiplier)])
    strategy.setup(data, bidoffer={} if custom_price else data * 0.02)
    strategy.set_commissions(lambda q, p: 2.0)
    strategy.adjust(10000)
    strategy.update(dates[0])
    security = strategy["asset"]
    security.transact(quantity, price=103.0 if custom_price else None)
    strategy.update(dates[0])

    fill = 103.0 if custom_price else (101.0 if quantity > 0 else 99.0)
    # A zero multiplier records no currency cost, so its historical report stays at the quote.
    reported_price = fill if multiplier != 0 else 100.0
    expected = pd.DataFrame(
        {"price": [reported_price], "quantity": [float(quantity)]},
        index=pd.MultiIndex.from_tuples([(dates[0], "asset")], names=["Date", "Security"]),
    )
    paid = security.bidoffers_paid.copy()
    pd.testing.assert_frame_equal(strategy.get_transactions(), expected)
    pd.testing.assert_series_equal(security.bidoffers_paid, paid)
    # The report excludes fees and must not change the actual cash or marked position value.
    assert strategy.capital == pytest.approx(10000 - quantity * fill * multiplier - 2)
    assert strategy.value == pytest.approx(10000 + quantity * (100 - fill) * multiplier - 2)


@pytest.mark.parametrize("multipliers", [(1, 1), (10, 10), (10, -2), (0, 10)])
def test_transaction_prices_combine_same_named_securities(multipliers):
    dates = pd.date_range("2024-01-02", periods=3)
    data = pd.DataFrame({"asset": 100.0}, index=dates)
    strategy = StrategyBase(
        "root",
        children=[StrategyBase(name, children=[SecurityBase("asset", multiplier=m)]) for name, m in zip(["left", "right"], multipliers)],
    )
    strategy.setup(data, bidoffer={})
    strategy.set_commissions(lambda q, p: 2.0)
    strategy.adjust(40000)
    strategy.update(dates[0])
    for name, quantity, fill in [("left", 2, 101.0), ("right", 1, 103.0)]:
        strategy.allocate(10000, name)
        strategy[name]["asset"].transact(quantity, price=fill)
    strategy.update(dates[0])

    # Weight literal per-unit fills by signed quantity, not multiplier-scaled currency costs.
    first_price = 101.0 if multipliers[0] != 0 else 100.0
    expected_price = (2 * first_price + 103.0) / 3
    transactions = strategy.get_transactions()
    assert transactions.index.names == ["Date", "Security"]
    assert list(transactions.columns) == ["price", "quantity"]
    assert list(transactions.index) == [(dates[0], "asset")]
    assert transactions.loc[(dates[0], "asset"), "quantity"] == 3
    assert transactions.loc[(dates[0], "asset"), "price"] == pytest.approx(expected_price)
    assert strategy.value == pytest.approx(40000 - 2 * multipliers[0] - 3 * multipliers[1] - 4)


def test_security_notional_value():
    c1 = SecurityBase("c1")
    c2 = CouponPayingSecurity("c2")
    c3 = HedgeSecurity("c3")
    c4 = CouponPayingHedgeSecurity("c4")
    c5 = FixedIncomeSecurity("c5")

    s = StrategyBase("p", children=[c1, c2, c3, c4, c5])

    c1 = s["c1"]
    c2 = s["c2"]
    c3 = s["c3"]
    c4 = s["c4"]
    c5 = s["c5"]

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2", "c3", "c4", "c5"], data=100.0)
    coupons = pd.DataFrame(index=dts, columns=["c2", "c4"], data=0.0)
    s.setup(data, coupons=coupons)

    i = 0
    s.update(dts[i])

    c1.transact(1000)
    c2.transact(1000)
    c3.transact(1000)
    c4.transact(1000)
    c5.transact(1000)
    for c in [c1, c2, c3, c4, c5]:
        assert c.position == 1000
        assert c.price == 100
    assert c1.notional_value == pytest.approx(1000 * 100.0)
    assert c2.notional_value == 1000
    assert c3.notional_value == 0
    assert c4.notional_value == 0
    assert c5.notional_value == 1000
    for c in [c1, c2, c3, c4, c5]:
        assert len(c.notional_values) == 1
        assert c.notional_values[dts[i]] == c.notional_value
    assert (
        s.notional_value == 2000 + 1000 * 100
    )  # Strategy notional value always positive

    i = 1
    s.update(dts[i])

    c1.transact(-3000)
    c2.transact(-3000)
    c3.transact(-3000)
    c4.transact(-3000)
    c5.transact(-3000)
    for c in [c1, c2, c3, c4, c5]:
        assert c.position == -2000
        assert c.price == 100
    assert c1.notional_value == pytest.approx(-2000 * 100.0)
    assert c2.notional_value == -2000
    assert c3.notional_value == 0
    assert c4.notional_value == 0
    assert c5.notional_value == -2000
    for c in [c1, c2, c3, c4, c5]:
        assert len(c.notional_values) == 2
        assert c.notional_values[dts[i]] == c.notional_value
    assert (
        s.notional_value == 2000 * 100 + 4000
    )  # Strategy notional value always positive


# FixedIncomeStrategy Tests


def test_fi_strategy_flag():
    s1 = SecurityBase("s1")
    s2 = SecurityBase("s2")
    s = StrategyBase("p", children=[s1, s2])
    assert s.fixed_income == False

    s = FixedIncomeStrategy("p", [s1, s2])
    assert s.fixed_income == True


def test_fi_strategy_no_bankruptcy():
    c1 = SecurityBase("c1")
    c2 = SecurityBase("c2")
    s = FixedIncomeStrategy("p", children=[c1, c2])

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100)
    data.loc[dts[1], "c1"] = 105
    data.loc[dts[1], "c2"] = 95

    s.setup(data)

    i = 0
    s.update(dts[i], data.loc[dts[i]])
    s.transact(10, "c2")
    assert s.value == pytest.approx(0.0)
    assert s.capital == -10 * 100

    i = 1
    s.update(dts[i], data.loc[dts[i]])
    assert s.value == -5 * 10
    assert s.capital == -10 * 100
    assert s.bankrupt == False


def test_fi_strategy_tree_adjust():
    c1 = SecurityBase("c1")
    c2 = SecurityBase("c2")
    s = FixedIncomeStrategy("p", children=[c1, c2])

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100)
    data.loc[dts[1], "c1"] = 105
    data.loc[dts[1], "c2"] = 95

    s.setup(data)

    # Basic setup works with no adjustment
    assert s.value == 0
    assert c1.value == 0
    assert c2.value == 0
    assert c1.weight == 0
    assert c2.weight == 0
    assert c1.notional_value == 0
    assert c2.notional_value == 0

    # Positive or negative capital adjustments are fine
    s.adjust(1000)
    assert s.capital == 1000
    assert s.value == 1000

    s.adjust(-2000)
    assert s.capital == -1000
    assert s.value == -1000


def test_fi_strategy_tree_update():
    c1 = SecurityBase("c1")
    c2 = SecurityBase("c2")
    s = FixedIncomeStrategy("p", children=[c1, c2])
    c1 = s["c1"]
    c2 = s["c2"]

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100)
    data.loc[dts[1], "c1"] = 105
    data.loc[dts[1], "c2"] = -5  # Test negative prices
    data.loc[dts[2], "c2"] = 0  # Test zero price

    s.setup(data)

    i = 0
    s.update(dts[i], data.loc[dts[i]])

    assert c1.price == 100
    assert c2.price == 100

    i = 1
    s.update(dts[i], data.loc[dts[i]])

    assert c1.price == 105
    assert c2.price == -5

    i = 2
    s.update(dts[i], data.loc[dts[i]])

    assert c1.price == 100
    assert c2.price == 0


def test_fi_strategy_tree_allocate():
    c1 = SecurityBase("c1")
    c2 = SecurityBase("c2")
    s = FixedIncomeStrategy("p", children=[c1, c2])

    c1 = s["c1"]
    c2 = s["c2"]

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100)
    data.loc[dts[1], "c1"] = 105
    data.loc[dts[1], "c2"] = 95

    s.setup(data)

    i = 0
    s.update(dts[i], data.loc[dts[i]])

    s.adjust(1000)
    # since children have w == 0 this should stay in s
    s.allocate(1000)

    assert s.value == 1000
    assert s.capital == 1000
    assert c1.value == 0
    assert c2.value == 0

    # now allocate directly to child
    c1.allocate(500)

    assert c1.position == 5
    assert c1.value == 500
    assert c1.notional_value == 500
    assert s.capital == 1000 - 500
    assert s.value == 1000
    assert s.notional_value == 500  # Capital does not count towards notl
    assert c1.weight == pytest.approx(1.0)
    assert c2.weight == 0


def test_fi_strategy_tree_allocate_child_from_strategy():
    c1 = SecurityBase("c1")
    c2 = SecurityBase("c2")
    s = FixedIncomeStrategy("p", children=[c1, c2])
    c1 = s["c1"]
    c2 = s["c2"]

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100)
    data.loc[dts[1], "c1"] = 105
    data.loc[dts[1], "c2"] = 95

    s.setup(data)

    i = 0
    s.update(dts[i], data.loc[dts[i]])

    s.adjust(1000)
    # since children have w == 0 this should stay in s
    s.allocate(1000)

    assert s.value == 1000
    assert s.capital == 1000
    assert c1.value == 0
    assert c2.value == 0

    # now allocate to c1
    s.allocate(500, "c1")

    assert c1.position == 5
    assert c1.value == 500
    assert s.capital == 1000 - 500
    assert s.value == 1000
    assert c1.weight == pytest.approx(1.0)
    assert c2.weight == 0


def test_fi_strategy_close():
    c1 = SecurityBase("c1")
    c2 = CouponPayingSecurity("c2")
    c3 = HedgeSecurity("c3")
    c4 = CouponPayingHedgeSecurity("c4")

    s = FixedIncomeStrategy("p", children=[c1, c2, c3, c4])

    c1 = s["c1"]
    c2 = s["c2"]
    c3 = s["c3"]
    c4 = s["c4"]

    dts = pd.date_range("2010-01-01", periods=3)
    # Price
    data = pd.DataFrame(index=dts, columns=["c1", "c2", "c3", "c4"], data=100.0)
    coupons = pd.DataFrame(index=dts, columns=["c2", "c4"], data=0.0)
    s.setup(data, coupons=coupons)

    i = 0
    s.update(dts[i])

    for c in [c1, c2, c3, c4]:
        s.transact(10, c.name)

        assert c.position == 10
        assert c.value == 1000
        assert s.capital == -1000
        assert s.value == 0

        s.close(c.name)

        assert c.position == 0
        assert c.value == 0
        assert s.capital == 0
        assert s.value == 0

        s.transact(-10, c.name)
        assert c.position == -10
        assert c.value == -1000
        assert s.capital == 1000
        assert s.value == 0

        s.close(c.name)

        assert c.position == 0
        assert c.value == 0
        assert s.capital == 0
        assert s.value == 0


def test_fi_strategy_close_zero_price():
    c1 = SecurityBase("c1")
    c2 = CouponPayingSecurity("c2")
    c3 = HedgeSecurity("c3")
    c4 = CouponPayingHedgeSecurity("c4")

    s = FixedIncomeStrategy("p", children=[c1, c2, c3, c4])

    c1 = s["c1"]
    c2 = s["c2"]
    c3 = s["c3"]
    c4 = s["c4"]

    dts = pd.date_range("2010-01-01", periods=3)
    # Zero prices are OK in fixed income space (i.e. swaps)
    data = pd.DataFrame(index=dts, columns=["c1", "c2", "c3", "c4"], data=0.0)
    coupons = pd.DataFrame(index=dts, columns=["c2", "c4"], data=0.0)
    s.setup(data, coupons=coupons)

    i = 0
    s.update(dts[i])

    for c in [c1, c2, c3, c4]:
        s.transact(10, c.name)
        assert c.position == 10
        assert c.value == 0
        s.close(c.name)
        assert c.position == 0
        assert c.value == 0

        s.transact(-10, c.name)
        assert c.position == -10
        assert c.value == 0
        s.close(c.name)
        assert c.position == 0
        assert c.value == 0


def test_fi_strategy_flatten():
    c1 = SecurityBase("c1")
    c2 = CouponPayingSecurity("c2")
    c3 = HedgeSecurity("c3")
    c4 = CouponPayingHedgeSecurity("c4")

    s = FixedIncomeStrategy("p", children=[c1, c2, c3, c4])

    c1 = s["c1"]
    c2 = s["c2"]
    c3 = s["c3"]
    c4 = s["c4"]

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2", "c3", "c4"], data=100.0)
    coupons = pd.DataFrame(index=dts, columns=["c2", "c4"], data=0.0)
    s.setup(data, coupons=coupons)

    i = 0
    s.update(dts[i])

    for c in [c1, c2, c3, c4]:
        s.transact(10, c.name)

    for c in [c1, c2, c3, c4]:
        assert c.position == 10
        assert c.value == 1000

    s.flatten()

    for c in [c1, c2, c3, c4]:
        assert c.position == 0
        assert c.value == 0


@pytest.mark.parametrize("operation", ["close", "flatten"])
def test_fi_strategy_closes_nested_positions(operation):
    dates = pd.date_range("2024-01-01", periods=1)
    data = pd.DataFrame(
        {"direct_asset": [100.0], "nested_asset": [100.0]},
        index=dates,
    )
    strategy = FixedIncomeStrategy(
        "strategy",
        children=[
            SecurityBase("direct_asset"),
            FixedIncomeStrategy("nested", children=[SecurityBase("nested_asset")]),
        ],
    )
    strategy.setup(data)
    strategy.update(dates[0])
    nested = strategy["nested"]
    direct_asset = strategy["direct_asset"]
    nested_asset = nested["nested_asset"]
    strategy.transact(5.0, "direct_asset")
    nested.transact(10.0, "nested_asset")
    strategy.update(dates[0])

    if operation == "close":
        strategy.close("nested")
        expected_direct_position = 5.0
    else:
        strategy.flatten()
        expected_direct_position = 0.0
    strategy.update(dates[0])

    # Reconstruct notionals from the surviving leaf positions after recursion.
    assert direct_asset.position == expected_direct_position
    assert nested_asset.position == 0.0
    assert nested.notional_value == 0.0
    assert strategy.notional_value == abs(expected_direct_position * 100.0)
    assert strategy.value == 0.0


def test_fi_strategy_prices():
    c1 = CouponPayingSecurity("c1")
    s = FixedIncomeStrategy("s", children=[c1])
    c1 = s["c1"]

    dts = pd.date_range("2010-01-01", periods=4)
    rawd = [2, -3, 0, 1]
    data = pd.DataFrame(index=dts, data=rawd, columns=["c1"])

    coupons = pd.DataFrame(index=dts, columns=["c1"], data=[1, 2, 3, 4])
    s.setup(data, coupons=coupons)

    i = 0
    s.update(dts[i])

    s.transact(10, "c1")
    assert c1.coupon == 10 * 1
    assert s.capital == -10 * 2
    assert s.value == 0
    assert len(s.children) == 1
    assert s.price == 100
    assert s.notional_value == 10
    last_coupon = c1.coupon
    last_value = s.value
    last_notional_value = s.notional_value
    last_price = 100.0

    i = 1
    s.update(dts[i])
    cpn = last_coupon
    assert c1.coupon == 10 * 2
    assert s.capital == -10 * 2 + cpn
    assert s.value == -5 * 10 + cpn  # MTM + coupon
    assert s.notional_value == 10
    assert s.price == last_price + 100 * (s.value - last_value) / last_notional_value
    last_value = s.value
    last_notional_value = s.notional_value
    last_price = s.price
    last_coupon = c1.coupon

    i = 2
    s.update(dts[i])
    cpn += last_coupon
    assert c1.coupon == 10 * 3
    assert s.capital == -10 * 2 + cpn
    assert s.value == -2 * 10 + cpn  # MTM + coupon
    assert s.notional_value == 10
    assert s.price == last_price + 100 * (s.value - last_value) / last_notional_value
    last_value = s.value
    last_notional_value = s.notional_value
    last_price = s.price
    last_coupon = c1.coupon

    i = 3
    s.update(dts[i])
    s.transact(10, "c1")
    # Coupon still from previous period - not affected by new transaction
    cpn += last_coupon
    assert c1.coupon == 20 * 4
    assert s.capital == -10 * 2 - 10 * 1 + cpn
    assert s.value == -1 * 10 + 0 + cpn  # MTM + coupon
    assert s.notional_value == 20
    assert s.price == last_price + 100 * (s.value - last_value) / last_notional_value


def test_fi_fail_if_0_base_in_return_calc():
    c1 = HedgeSecurity("c1")
    s = FixedIncomeStrategy("s", children=[c1])
    c1 = s["c1"]

    dts = pd.date_range("2010-01-01", periods=4)
    rawd = [2, -3, 0, 1]
    data = pd.DataFrame(index=dts, data=rawd, columns=["c1"])

    s.setup(data)

    i = 0
    s.update(dts[i])

    assert s.notional_value == 0
    # Hedge security has no notional value, so strategy doesn't either
    # and thus shouldn't be making PNL.

    i = 1
    try:
        s.update(dts[i])
    except ZeroDivisionError as e:
        if "Could not update" not in str(e):
            assert False


def test_fi_strategy_tree_rebalance():
    c1 = SecurityBase("c1")
    c2 = CouponPayingSecurity("c2")
    c3 = HedgeSecurity("c3")
    c4 = CouponPayingHedgeSecurity("c4")

    s = FixedIncomeStrategy("p", children=[c1, c2, c3, c4])

    c1 = s["c1"]
    c2 = s["c2"]
    c3 = s["c3"]
    c4 = s["c4"]

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2", "c3", "c4"], data=50.0)
    coupons = pd.DataFrame(index=dts, columns=["c2", "c4"], data=0.0)
    s.setup(data, coupons=coupons)

    i = 0
    s.update(dts[i], data.loc[dts[i]])

    assert s.value == 0
    assert s.capital == 0
    assert c1.value == 0
    assert c2.value == 0

    # now rebalance c1
    s.rebalance(0.5, "c1", base=1000)

    assert c1.position == 10
    assert c1.value == 500
    assert c1.notional_value == 500
    assert s.capital == -500
    assert s.value == 0
    assert s.notional_value == 500
    assert c1.weight == pytest.approx(1.0)
    assert c2.weight == 0

    assert c2.notional_value == 0

    # Now rebalance to s2, with no base weight.
    # It takes base weight from strategy weight (500)
    s.rebalance(0.5, "c2")
    assert c1.position == 10
    assert c1.notional_value == 500
    assert c2.position == 250
    assert c2.notional_value == 250

    assert s.notional_value == c1.notional_value + c2.notional_value

    assert c1.weight == pytest.approx(2.0 / 3.0)
    assert c2.weight == pytest.approx(1.0 / 3.0)

    assert s.value == 0

    i = 1
    s.update(dts[i], data.loc[dts[i]])
    # Now rebalance to a new, higher base with given target weights (including negative)
    s.rebalance(0.5, "c1", 1000, update=False)
    s.rebalance(-0.5, "c2", 1000)

    assert c1.weight == pytest.approx(0.5)
    assert c2.weight == pytest.approx(-0.5)
    assert c1.position == 10
    assert c1.notional_value == 500
    assert c2.position == -500
    assert c2.notional_value == -500


@pytest.mark.parametrize(
    ("fixed_income", "expected_position"),
    [
        pytest.param(True, 1000.0, id="quantity-notional"),
        pytest.param(False, 5.0, id="market-value-notional"),
    ],
)
def test_fi_strategy_rebalance_respects_coupon_security_mode(
    fixed_income,
    expected_position,
):
    date = pd.Timestamp("2020-01-01")
    prices = pd.DataFrame({"bond": [100.0]}, index=[date])
    security = CouponPayingSecurity(
        "bond",
        multiplier=2,
        fixed_income=fixed_income,
    )
    strategy = FixedIncomeStrategy("strategy", children=[security])
    strategy.use_integer_positions(False)
    strategy.setup(prices, coupons=prices * 0.0)
    strategy.update(date)
    security = strategy["bond"]

    # The mode selects quantity or market value as the common 1000 notional target.
    strategy.rebalance(1.0, "bond", base=1000.0)
    assert security.fixed_income is fixed_income
    assert security.position == pytest.approx(expected_position)
    assert security.notional_value == pytest.approx(1000.0)

    # Repeating an unchanged target must not trade or alter accounting state.
    outlays = security.outlays.copy()
    state = (
        security.position,
        strategy.capital,
        strategy.value,
        strategy.notional_value,
    )
    strategy.rebalance(1.0, "bond", base=1000.0)
    assert (
        security.position,
        strategy.capital,
        strategy.value,
        strategy.notional_value,
    ) == pytest.approx(state)
    pd.testing.assert_series_equal(security.outlays, outlays)


def test_fi_strategy_tree_rebalance_nested():
    c1 = CouponPayingSecurity("c1")
    c2 = CouponPayingSecurity("c2")

    s1 = FixedIncomeStrategy("s1", children=[c1, c2])
    s2 = FixedIncomeStrategy("s2", children=[c1, c2])
    s = FixedIncomeStrategy("s", children=[s1, s2])
    p = FixedIncomeStrategy("p", children=[c1, c2])

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=50.0)
    coupons = pd.DataFrame(index=dts, columns=["c1", "c2"], data=0.0)
    s.setup(data, coupons=coupons)
    p.setup(data, coupons=coupons)

    i = 0
    s.update(dts[i])
    p.update(dts[i])

    s["s1"].transact(100, "c1")
    s["s2"].transact(100, "c2")
    p.transact(100, "c1")
    p.transact(100, "c2")

    assert s["s1"]["c1"].position == 100
    assert s["s2"]["c2"].position == 100
    assert p["c1"].position == 100
    assert p["c2"].position == 100
    s.update(dts[i])  # Force update to be safe

    base = s.notional_value
    s.rebalance(0.5, "s1", base * 10, update=False)
    s.rebalance(-0.5, "s2", base * 10)
    p.rebalance(5, "c1", update=False)
    p.rebalance(-5, "c2")

    s.update(dts[i])  # Force update to be safe
    assert s["s1"]["c1"].position == 1000
    assert s["s2"]["c2"].position == -1000
    assert s["s1"]["c1"].weight == pytest.approx(1.0)
    assert s["s2"]["c2"].weight == -1
    assert p["c1"].position == 1000
    assert p["c2"].position == -1000

    # Note that even though the security weights are signed,
    # the strategy weights are all positive (and hence not equal)
    # to the weight passed in to the rebalance call
    assert s["s1"].weight == pytest.approx(0.5)
    assert s["s2"].weight == pytest.approx(0.5)

    assert s.value == pytest.approx(0.0)
    assert p.value == pytest.approx(0.0)
    assert s.capital == 0
    assert p.capital == 0


@pytest.mark.parametrize(
    ("make_security", "position"),
    [
        pytest.param(lambda: SecurityBase("c1"), 20.0, id="security-base"),
        pytest.param(lambda: bt.Security("c1"), 20.0, id="security"),
        pytest.param(lambda: CouponPayingSecurity("c1", fixed_income=False), 20.0, id="coupon-market-value"),
        pytest.param(lambda: FixedIncomeSecurity("c1"), 1000.0, id="quantity-notional"),
    ],
)
def test_fi_strategy_transact_pushes_notional_to_children(make_security, position):
    s = FixedIncomeStrategy("s", children=[make_security(), FixedIncomeSecurity("c2")])

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=50.0)
    coupons = pd.DataFrame(index=dts, columns=["c1", "c2"], data=0.0)
    s.setup(data, coupons=coupons)
    s.update(dts[0])

    c1 = s["c1"]
    c2 = s["c2"]
    c1.transact(position / 2)
    c2.transact(500)
    assert c1.notional_value == pytest.approx(500.0)
    assert s.notional_value == pytest.approx(1000.0)

    # Each child takes its weight's share of the notional, whatever its notional type.
    s.transact(1000)

    assert c1.position == pytest.approx(position)
    assert c1.notional_value == pytest.approx(1000.0)
    assert c2.position == pytest.approx(1000.0)
    assert s.notional_value == pytest.approx(2000.0)
    assert s.value == pytest.approx(0.0)


@pytest.mark.parametrize("security_type", [SecurityBase, bt.Security])
def test_fi_strategy_rebalance_nested_market_value_notional(security_type):
    sleeve = FixedIncomeStrategy("sleeve", children=[security_type("c1")])
    s = FixedIncomeStrategy("s", children=[sleeve])

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1"], data=50.0)
    s.setup(data)
    s.update(dts[0])

    sleeve = s["sleeve"]
    sleeve.transact(20, "c1")
    assert sleeve.notional_value == pytest.approx(1000.0)

    # Doubling the sleeve's notional target doubles its market value holding.
    s.rebalance(1.0, "sleeve", base=2000.0)

    assert sleeve["c1"].position == 40
    assert sleeve.notional_value == pytest.approx(2000.0)
    assert s.notional_value == pytest.approx(2000.0)
    assert s.value == pytest.approx(0.0)

    # Repeating the target trades nothing.
    s.rebalance(1.0, "sleeve", base=2000.0)
    assert sleeve["c1"].position == 40


def test_fi_strategy_precision():
    N = 100
    children = [SecurityBase("c%i" % i) for i in range(N)]
    s = FixedIncomeStrategy("p", children=children)
    children = [s[c.name] for c in children]

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=[c.name for c in children], data=1.0)

    s.setup(data)

    i = 0
    s.update(dts[i])

    for c in children:
        c.transact(0.1)

    # Even within tolerance, value is nonzero
    assert s.value == pytest.approx(0, 14)
    assert not is_zero(s.value)
    # Notional value not quite equal to N * 0.1
    assert s.notional_value == pytest.approx(sum(0.1 for _ in range(N)))
    assert s.notional_value != N * 0.1
    assert s.price == pytest.approx(100.0)

    old_value = s.value
    old_notional_value = s.notional_value

    # Still make sure we can update - PNL nonzero, and last notional value is zero
    i = 1
    s.update(dts[i])
    assert s.price == pytest.approx(100.0)
    # Even within tolerance, value is nonzero
    assert s.value == old_value
    assert s.notional_value == old_notional_value

    # The weights also have numerical precision issues
    assert children[0].weight == pytest.approx(1 / float(N), 16)
    assert children[0].weight != 1 / float(N)

    # Now rebalance "out" of an asset with the almost zero weight
    new_weight = children[0].weight - 1 / float(N)
    s.rebalance(new_weight, children[0].name)

    # Check that the position is still closed completely
    assert children[0].position == 0


def test_fi_strategy_bidoffer():
    c1 = SecurityBase("c1")
    c2 = SecurityBase("c2")
    s = FixedIncomeStrategy("p", children=[c1, c2])

    c1 = s["c1"]
    c2 = s["c2"]

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100)
    data.loc[dts[0], "c1"] = 105
    data.loc[dts[0], "c2"] = 95

    bidoffer = pd.DataFrame(index=dts, columns=["c1", "c2"], data=1.0)
    bidoffer.loc[dts[0], "c1"] = 2
    bidoffer.loc[dts[0], "c2"] = 1.5

    s.setup(data, bidoffer=bidoffer)
    i = 0
    s.update(dts[i])
    assert s.value == pytest.approx(0.0)
    assert s.price == pytest.approx(100.0)

    # Do some transactions, and check that bidoffer_paid is updated
    c1.transact(100)
    assert c1.bidoffer_paid == 100 * 1
    assert c1.bidoffers_paid.iloc[i] == c1.bidoffer_paid
    c1.transact(100)
    assert c1.bidoffer_paid == 200 * 1
    assert c1.bidoffers_paid.iloc[i] == c1.bidoffer_paid

    c2.transact(-100)
    assert c2.bidoffer_paid == pytest.approx(100 * 0.75)
    assert c2.bidoffers_paid.iloc[i] == c2.bidoffer_paid

    s.update(dts[i])
    assert s.bidoffer_paid == pytest.approx(275.0)
    assert s.bidoffers_paid.iloc[i] == s.bidoffer_paid
    assert s.value == pytest.approx(-275.0)
    assert s.notional_value == 105 * 200 + 95 * 100
    assert s.price == pytest.approx(100 * (1.0 - 275.0 / (105 * 200 + 95 * 100)))

    old_notional = s.notional_value
    old_value = s.value
    old_price = s.price

    i = 1
    s.update(dts[i])
    assert s.bidoffer_paid == pytest.approx(0.0)
    assert s.bidoffers_paid.iloc[i] == s.bidoffer_paid
    assert s.value == pytest.approx(-275.0 - 200 * 5 - 100 * 5)  # Bid-offer paid
    assert s.notional_value == 100 * 200 + 100 * 100
    new_value = s.value
    assert s.price == old_price + 100 * (new_value - old_value) / old_notional


@pytest.mark.parametrize("hedge_type", [HedgeSecurity, CouponPayingHedgeSecurity])
def test_fi_strategy_bidoffer_paid_includes_closed_hedge(hedge_type):
    s = FixedIncomeStrategy("s", children=[FixedIncomeSecurity("b"), hedge_type("h")])

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["b", "h"], data=100.0)
    bidoffer = pd.DataFrame(index=dts, columns=["b", "h"], data=1.0)
    coupons = pd.DataFrame(index=dts, columns=["b", "h"], data=0.0)
    s.setup(data, bidoffer=bidoffer, coupons=coupons)
    s.update(dts[0])

    b = s["b"]
    h = s["h"]
    b.transact(100)
    h.transact(-100)
    s.update(dts[1])

    # Close the hedge and value the strategy, then trade again in the same step.
    s.close("h")
    assert s.bidoffer_paid == pytest.approx(50.0)
    b.transact(100)

    assert h.bidoffer_paid == pytest.approx(50.0)
    assert b.bidoffer_paid == pytest.approx(50.0)
    assert s.bidoffer_paid == pytest.approx(100.0)
    assert s.bidoffers_paid.iloc[1] == pytest.approx(100.0)
    assert s.value == pytest.approx(-200.0)

    s.update(dts[2])
    assert s.bidoffer_paid == pytest.approx(0.0)
    assert h.bidoffers_paid.iloc[2] == pytest.approx(0.0)


def test_strategy_bidoffer_paid_includes_same_step_round_trip():
    s = Strategy("s", children=["a", "b"])

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["a", "b"], data=100.0)
    bidoffer = pd.DataFrame(index=dts, columns=["a", "b"], data=1.0)
    s.setup(data, bidoffer=bidoffer)
    s.adjust(1000)
    s.update(dts[0])

    # A round trip leaves no position but pays the spread on 20 units.
    s.transact(10, "a")
    s.transact(-10, "a")
    assert s.bidoffer_paid == pytest.approx(10.0)
    s.transact(5, "b")

    assert s["a"].bidoffer_paid == pytest.approx(10.0)
    assert s.bidoffer_paid == pytest.approx(12.5)
    assert s.bidoffers_paid.iloc[0] == pytest.approx(12.5)
    assert s.value == pytest.approx(1000 - 12.5)


def test_same_bar_deferred_round_trip_backtest_turnover():
    dates = pd.bdate_range("2020-01-01", periods=3)
    prices = pd.DataFrame({"a": [100.0, 100.0, 100.0], "b": [100.0, 100.0, 100.0]}, index=dates)
    bidoffer = pd.DataFrame({"a": [2.0, 2.0, 2.0], "b": [0.0, 0.0, 0.0]}, index=dates)

    class CappedRoundTrip(bt.Algo):
        def __call__(self, target):
            if target.now == dates[0]:
                target.transact(10.0, "a")
                target.transact(10.0, "b")
            if target.now == dates[1]:
                target["a"].transact(5.0, update=False, update_self=False)
                target["a"].transact(-5.0, update=False, update_self=False)
                target["b"].transact(-5.0, update=False, update_self=False, price=100.5)
                target["b"].transact(5.0, update=False, update_self=False, price=99.5)
            return True

    strat = bt.Strategy("s", algos=[CappedRoundTrip()], children=[bt.Security("a"), bt.Security("b")])
    bt_res = bt.Backtest(strat, prices, initial_capital=10_000.0, additional_data={"bidoffer": bidoffer})
    bt_res.run()

    assert bt_res.strategy["a"].outlays.loc[dates[1]] == pytest.approx(10.0)
    assert bt_res.strategy["a"].outlays.loc[dates[2]] == pytest.approx(0.0)
    assert bt_res.strategy["b"].outlays.loc[dates[1]] == pytest.approx(-5.0)
    assert bt_res.strategy["b"].outlays.loc[dates[2]] == pytest.approx(0.0)
    assert bt_res.strategy["a"].bidoffers_paid.loc[dates[1]] == pytest.approx(10.0)
    assert bt_res.strategy["b"].bidoffers_paid.loc[dates[1]] == pytest.approx(-5.0)
    assert bt_res.strategy.bidoffers_paid.loc[dates[1]] == pytest.approx(5.0)
    assert bt_res.strategy.values.loc[dates[1]] == pytest.approx(9_985.0)
    assert bt_res.turnover.loc[dates[1]] == pytest.approx(5.0 / 9_985.0)
    assert bt_res.turnover.loc[dates[2]] == pytest.approx(0.0)


def test_same_bar_round_trip_spread_offset_by_fees():
    dates = pd.bdate_range("2020-01-01", periods=2)
    prices = pd.DataFrame({"a": [100.0, 100.0]}, index=dates)
    s = bt.Strategy("s", children=[bt.Security("a")])
    s.set_commissions(lambda q, p: 0.5 * abs(q))
    s.setup(prices, bidoffer=prices * 0)
    s.adjust(10_000.0)
    s.update(dates[0])
    sec = s["a"]
    sec.transact(1, price=100, update=False, update_self=False)
    sec.transact(-1, price=101, update=False, update_self=False)
    for _ in range(2):
        s.update(dates[0])
        assert s.value == pytest.approx(10_000.0)
        assert s.fees.loc[dates[0]] == pytest.approx(1.0)
        assert sec.outlays.loc[dates[0]] == pytest.approx(-1.0)
        assert s.bidoffers_paid.loc[dates[0]] == pytest.approx(-1.0)


def test_repeated_same_bar_update_preserves_small_spread_cost():
    date = pd.Timestamp("2020-01-01")
    prices = pd.DataFrame({"a": [0.0001]}, index=[date])
    spread = 1e-17
    strategy = bt.Strategy("s", children=[bt.Security("a")])
    strategy.setup(prices, bidoffer=pd.DataFrame({"a": [spread]}, index=[date]))
    strategy.adjust(1000.0)
    strategy.update(date)

    security = strategy["a"]
    security.transact(1.0, update=False, update_self=False)
    security.transact(-1.0, update=False, update_self=False)
    for _ in range(2):
        strategy.update(date)
        assert security.bidoffers_paid.loc[date] == spread
        assert strategy.bidoffers_paid.loc[date] == spread


def test_same_bar_update_fast_path_skips_index_lookup_when_clean():
    dates = pd.bdate_range("2020-01-01", periods=2)
    prices = pd.DataFrame({"a": [100.0, 100.0]}, index=dates)
    bidoffer = pd.DataFrame({"a": [1.0, 1.0]}, index=dates)

    s = bt.Strategy("s", children=[bt.Security("a")])
    s.setup(prices, bidoffer=bidoffer)
    s.adjust(10_000.0)
    s.update(dates[0])
    s.transact(10.0, "a")
    s.update(dates[0])
    assert s["a"].bidoffer_paid == pytest.approx(5.0)

    sec = s["a"]
    with mock.patch.object(sec._index, "get_loc", wraps=sec._index.get_loc) as get_loc:
        sec.update(dates[0])
        assert get_loc.call_count == 0
        s.update(dates[0])
        assert get_loc.call_count == 0


@pytest.mark.parametrize("tree", ["sleeve", "two-levels", "sleeve-and-security"])
def test_strategy_fees_include_child_strategy_fees(tree):
    dates = pd.date_range("2024-01-01", periods=4)
    data = pd.DataFrame(
        {"a": [100.0, 101.0, 102.0, 103.0], "b": [50.0, 50.0, 51.0, 52.0], "c": [20.0, 21.0, 20.0, 22.0]},
        index=dates,
    )

    def daily(name, children):
        return Strategy(name, [bt.algos.RunDaily(), bt.algos.SelectAll(), bt.algos.WeighEqually(), bt.algos.Rebalance()], children)

    def once(name, children):
        return Strategy(name, [bt.algos.RunOnce(), bt.algos.SelectAll(), bt.algos.WeighEqually(), bt.algos.Rebalance()], children)

    if tree == "sleeve":
        root = once("root", [daily("sleeve", ["a", "b"])])
    elif tree == "two-levels":
        root = once("root", [once("parent", [daily("sleeve", ["a", "b"])])])
    else:
        root = once("root", [daily("sleeve", ["a", "b"]), "c"])

    def commission(quantity, price):
        return abs(quantity) * 0.01

    backtest = bt.Backtest(root, data, commissions=commission, integer_positions=False)
    backtest.run()

    # The commission is 0.01 per unit traded, wherever in the tree the trade happens.
    # Each name trades at most once per date here, so the report's quantities are the executions.
    traded = backtest.strategy.get_transactions()["quantity"].abs().groupby(level="Date").sum()
    fees = backtest.strategy.fees
    assert fees.sum() > 0
    pd.testing.assert_series_equal(fees[fees != 0], traded * 0.01, check_names=False)


def test_strategy_combined_universe_regression():
    """This test checks for regressions with children strategies of a parent strategy,
    and how those related to underlying securities"""
    child_strategy1 = Strategy(
        "child_strategy1",
        [
            bt.algos.RunOnce(),
            bt.algos.SelectAll(),
            bt.algos.WeighEqually(),
            bt.algos.Rebalance(),
        ],
    )

    child_strategy2 = Strategy(
        "child_strategy2",
        [
            bt.algos.RunOnce(),
            bt.algos.SelectAll(),
            bt.algos.WeighEqually(),
            bt.algos.Rebalance(),
        ],
    )

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100)

    tests = [
        bt.Backtest(child_strategy1, data),
        bt.Backtest(child_strategy2, data),
    ]

    parent_strategy = bt.Strategy(
        "parent_strategy",
        [
            bt.algos.RunOnce(),
            bt.algos.SelectAll(),
            bt.algos.WeighEqually(),
            bt.algos.Rebalance(),
        ],
        children=[x.strategy for x in tests],
    )
    test = bt.Backtest(parent_strategy, data)
    result = bt.run(test)
    weights = result.get_security_weights()

    assert result["parent_strategy"]
    assert list(parent_strategy.children.keys()) == [
        "child_strategy1",
        "child_strategy2",
    ]


def test_strategy_combined_universe_regression_backtest_run_first():
    """This test checks for regressions with children strategies of a parent strategy,
    and how those related to underlying securities"""
    child_strategy1 = Strategy(
        "child_strategy1",
        [
            bt.algos.RunOnce(),
            bt.algos.SelectAll(),
            bt.algos.WeighEqually(),
            bt.algos.Rebalance(),
        ],
    )

    child_strategy2 = Strategy(
        "child_strategy2",
        [
            bt.algos.RunOnce(),
            bt.algos.SelectAll(),
            bt.algos.WeighEqually(),
            bt.algos.Rebalance(),
        ],
    )

    dts = pd.date_range("2010-01-01", periods=3)
    data = pd.DataFrame(index=dts, columns=["c1", "c2"], data=100)

    tests = [
        bt.Backtest(child_strategy1, data),
        bt.Backtest(child_strategy2, data),
    ]

    results = []
    for test in tests:
        results.append(bt.run(test))

    merged_prices_df = bt.merge(results[0].prices, results[1].prices)

    parent_strategy = bt.Strategy(
        "parent_strategy",
        [
            bt.algos.RunOnce(),
            bt.algos.SelectAll(),
            bt.algos.WeighEqually(),
            bt.algos.Rebalance(),
        ],
        children=[x.strategy for x in tests],
    )
    test = bt.Backtest(parent_strategy, merged_prices_df)
    result = bt.run(test)
    weights = result.get_security_weights()

    assert result["parent_strategy"]
    assert list(parent_strategy.children.keys()) == [
        "child_strategy1",
        "child_strategy2",
    ]
    result_obj = result["parent_strategy"]
    assert len(weights.columns) == 2


def test_cost_model_base_class_raises_not_implemented():
    cm = CostModel()
    with pytest.raises(NotImplementedError):
        cm.cost(100.0, 50.0, 1_000_000.0, 0.02)


def test_sqrt_cost_model_matches_closed_form():
    """cost = (2/3) * Y * sigma * |q| * sqrt(|q|/V) * p"""
    cm = SqrtCostModel(Y=0.6)
    q, p, V, sigma = 1000.0, 100.0, 1_000_000.0, 0.02
    assert cm.cost(q, p, V, sigma) == pytest.approx(25.29822128134704)


def test_sqrt_cost_model_zero_volume_returns_zero():
    cm = SqrtCostModel()
    assert cm.cost(100.0, 50.0, 0.0, 0.02) == 0.0


def test_sqrt_cost_model_zero_quantity_returns_zero():
    cm = SqrtCostModel()
    assert cm.cost(0.0, 50.0, 1_000_000.0, 0.02) == 0.0


def test_sqrt_cost_model_sign_invariance():
    """Cost depends on |q|, so buying and selling N shares cost the same."""
    cm = SqrtCostModel()
    args = (50.0, 1_000_000.0, 0.02)
    assert cm.cost(1000.0, *args) == cm.cost(-1000.0, *args)


def test_almgren_chriss_cost_model_three_components():
    """Verify the documented decomposition for a known input."""
    cm = AlmgrenChrissCostModel(alpha=1.0, beta=1.0, epsilon=0.0005)
    q, p, V, sigma = 1000.0, 100.0, 1_000_000.0, 0.02
    assert cm.cost(q, p, V, sigma) == pytest.approx(53.0)


def test_almgren_chriss_cost_model_flat_bps_degenerate_case():
    """AC(0, 0, eps) reduces to a pure linear bps fee: cost = eps * |q| * p."""
    cm = AlmgrenChrissCostModel(alpha=0.0, beta=0.0, epsilon=0.0005)
    q, p, V, sigma = 1234.0, 87.5, 1_000_000.0, 0.05
    assert cm.cost(q, p, V, sigma) == pytest.approx(53.9875)


def test_almgren_chriss_cost_model_zero_volume_returns_zero():
    cm = AlmgrenChrissCostModel()
    assert cm.cost(100.0, 50.0, 0.0, 0.02) == 0.0


def test_almgren_chriss_cost_model_zero_quantity_returns_zero():
    cm = AlmgrenChrissCostModel()
    assert cm.cost(0.0, 50.0, 1_000_000.0, 0.02) == 0.0


@pytest.mark.parametrize("cost_model_type", [SqrtCostModel, AlmgrenChrissCostModel])
@pytest.mark.parametrize(
    ("volume", "volatility", "invalid_input"),
    [
        pytest.param(-1.0, 0.02, "volume", id="negative-volume"),
        pytest.param(np.nan, 0.02, "volume", id="missing-volume"),
        pytest.param(np.inf, 0.02, "volume", id="positive-infinite-volume"),
        pytest.param(-np.inf, 0.02, "volume", id="negative-infinite-volume"),
        pytest.param(1_000_000.0, -0.02, "volatility", id="negative-volatility"),
        pytest.param(1_000_000.0, np.nan, "volatility", id="missing-volatility"),
        pytest.param(1_000_000.0, np.inf, "volatility", id="positive-infinite-volatility"),
        pytest.param(1_000_000.0, -np.inf, "volatility", id="negative-infinite-volatility"),
    ],
)
def test_cost_models_reject_invalid_market_inputs(
    cost_model_type,
    volume,
    volatility,
    invalid_input,
):
    """Market-impact inputs must not produce negative or non-finite costs."""
    with pytest.raises(ValueError, match=invalid_input), np.errstate(all="raise"):
        cost_model_type().cost(100.0, 50.0, volume, volatility)


@pytest.mark.parametrize(
    ("cost_model", "expected_cost"),
    [
        pytest.param(SqrtCostModel(), 0.0, id="square-root"),
        pytest.param(AlmgrenChrissCostModel(), 2.5, id="almgren-chriss"),
    ],
)
def test_cost_models_accept_zero_volatility(cost_model, expected_cost):
    """Zero volatility is valid and preserves each model's non-impact terms."""
    assert cost_model.cost(100.0, 50.0, 1_000_000.0, 0.0) == expected_cost


@pytest.mark.parametrize("cost_model_type", [SqrtCostModel, AlmgrenChrissCostModel])
def test_cost_models_zero_quantity_does_not_require_market_inputs(cost_model_type):
    """Market inputs are inapplicable when no trade is requested."""
    assert cost_model_type().cost(0.0, 50.0, np.nan, np.nan) == 0.0


@pytest.mark.parametrize("cost_model_type", [SqrtCostModel, AlmgrenChrissCostModel])
def test_cost_models_charge_negative_prices(cost_model_type):
    """A negative price (e.g. a futures contract) must not turn the cost into a rebate."""
    cm = cost_model_type()
    args = (1_000_000.0, 0.02)
    cost = cm.cost(1000.0, -37.0, *args)
    assert cost > 0.0
    assert cost == cm.cost(1000.0, 37.0, *args)


def test_almgren_chriss_cost_model_sign_invariance():
    cm = AlmgrenChrissCostModel()
    args = (100.0, 1_000_000.0, 0.02)
    assert cm.cost(500.0, *args) == cm.cost(-500.0, *args)


def test_almgren_chriss_cost_model_quadratic_in_participation():
    """Doubling |q| at fixed V doubles participation; combined depth+perm cost
    grows roughly as |q|^2 because both terms scale with |q|/V."""
    cm = AlmgrenChrissCostModel(alpha=1.0, beta=1.0, epsilon=0.0)
    p, V, sigma = 100.0, 1_000_000.0, 0.02
    c1 = cm.cost(1000.0, p, V, sigma)
    c2 = cm.cost(2000.0, p, V, sigma)
    assert c2 == pytest.approx(4.0 * c1)


@pytest.mark.parametrize("price, multiplier", [(-37.0, 1.0), (37.0, -1.0)])
@pytest.mark.parametrize("fee", [0.0, 1.0, 2.0])
@pytest.mark.parametrize("position, amount", [(-3.0, -1.0), (27.0, 1000.0)])
def test_negative_unit_price_rounding_uses_position_value(price, multiplier, fee, position, amount):
    dates = pd.date_range("2020-01-01", periods=2)
    strategy = StrategyBase("strategy", children=[SecurityBase("asset", multiplier=multiplier)])
    strategy.setup(pd.DataFrame({"asset": [price, price]}, index=dates))
    strategy.adjust(1000.0)
    strategy.update(dates[0])
    security = strategy["asset"]
    security.transact(position)
    strategy.update(dates[0])
    strategy.set_commissions(lambda q, p: fee)
    before_cash = strategy.capital

    security.allocate(amount)
    strategy.update(dates[0])

    # Small withdrawals must raise cash; a near-close must still respect its budget.
    expected_trade = 1.0 if amount < 0 else (-26.0 if fee == 2.0 else -27.0)
    expected_outlay = expected_trade * price * multiplier + fee
    assert security.position == position + expected_trade
    assert before_cash - strategy.capital == expected_outlay
    assert expected_outlay <= amount
    assert strategy.value == 1000.0 - fee


@pytest.mark.parametrize("price, position", [(37.0, -3), (-37.0, 3)])
@pytest.mark.parametrize("amount, shares, cost", [(100.0, 2, 76.0), (111.0, 3, 113.0), (112.0, 2, 76.0)])
@pytest.mark.parametrize("scale", [1.0, 2.0**-31])
def test_partial_cover_budget_and_explicit_close(price, position, amount, shares, cost, scale):
    dates = pd.date_range("2020-01-01", periods=2)
    strategy = StrategyBase("strategy", children=[SecurityBase("asset")])
    strategy.setup(pd.DataFrame({"asset": price * scale}, index=dates))
    strategy.adjust(1024.0 * scale)
    strategy.update(dates[0])
    asset = strategy["asset"]
    asset.transact(position)
    strategy.update(dates[0])
    strategy.set_commissions(lambda q, p: 2.0 * scale)
    cash = strategy.capital

    # The target requests the same budget in either monetary unit.
    strategy.rebalance((position * price + amount) / 1024.0, "asset")
    strategy.update(dates[0])

    # Only the exact marked-value close can spend the extra commission.
    assert asset.position == position + (shares if price > 0 else -shares)
    assert cash - strategy.capital == cost * scale
    assert strategy.value == 1022.0 * scale


def test_partial_cover_uses_the_largest_affordable_quantity():
    price = 2.0**-30
    dates = pd.date_range("2020-01-01", periods=1)
    strategy = StrategyBase("strategy", children=[SecurityBase("asset")])
    strategy.setup(pd.DataFrame({"asset": price}, index=dates))
    strategy.adjust(4096 * price)
    strategy.update(dates[0])
    asset = strategy["asset"]
    asset.transact(-1024)
    strategy.update(dates[0])
    strategy.set_commissions(lambda q, p: abs(q * p) / 16)
    cash = strategy.capital

    asset.allocate(1023.5 * price)

    # Including the fee, 963 shares cost 1023.1875 price units and 964 cost 1024.25.
    assert asset.position == -61
    assert cash - strategy.capital == 1023.1875 * price


def test_securitybase_allocate_can_sell_one_share_from_a_large_holding():
    dates = pd.date_range("2010-01-01", periods=1)
    child = SecurityBase("a")
    parent = StrategyBase("s", [child])
    parent.setup(pd.DataFrame({"a": [1.0]}, index=dates))
    parent.adjust(float(2**52))
    parent.update(dates[0])
    parent.transact(float(2**51), "a")
    parent["a"].allocate(-1.0)
    assert parent["a"].position == 2**51 - 1


def test_security_allocate_negative_price_integer_positions():
    dts = pd.date_range("2020-01-01", periods=3)
    data = pd.DataFrame({"neg": [-37.0, -35.0, -35.0]}, index=dts)

    s = StrategyBase("p", children=[SecurityBase("neg")])
    s.setup(data)
    s.adjust(1000.0)
    s.update(dts[0])

    # Open position with positive capital on negative-price security: -27 * -37 = 999 <= 1000
    s.allocate(1000.0, "neg")
    s.update(dts[0])
    assert s["neg"].position == -27
    assert s.capital == pytest.approx(1.0)

    # Raise cash (negative amount) from zero position on negative-price security
    s2 = StrategyBase("p2", children=[SecurityBase("neg")])
    s2.setup(data)
    s2.adjust(1000.0)
    s2.update(dts[0])
    s2.allocate(-500.0, "neg")
    s2.update(dts[0])
    assert s2["neg"].position == 14
    assert s2.capital == pytest.approx(1518.0)

    # With per-share commission, outlay still respects budget: -26 * -37 + 26 * 1 = 988 <= 1000
    s3 = StrategyBase("p3", children=[SecurityBase("neg")])
    s3.set_commissions(lambda q, p: abs(q) * 1.0)
    s3.setup(data)
    s3.adjust(1000.0)
    s3.update(dts[0])
    s3.allocate(1000.0, "neg")
    s3.update(dts[0])
    assert s3["neg"].position == -26
    assert s3.capital == pytest.approx(12.0)

    # Opposite-direction push from excessive commissions returns without trading
    s4 = StrategyBase("p4", children=[SecurityBase("neg")])
    s4.set_commissions(lambda q, p: 500.0 if q != 0 else 0.0)
    s4.setup(data)
    s4.adjust(1000.0)
    s4.update(dts[0])
    s4.allocate(100.0, "neg")
    s4.update(dts[0])
    assert s4["neg"].position == 0
    assert s4.capital == pytest.approx(1000.0)

    # End-to-end backtest allocating and closing a negative-price security with integer positions
    bt_data = pd.DataFrame(
        {"pos": [50.0, 50.0, 50.0], "neg": [-37.0, -35.0, -40.0]},
        index=dts,
    )
    strat = Strategy(
        "s",
        [
            bt.algos.SelectAll(include_negative=True),
            bt.algos.WeighEqually(),
            bt.algos.Rebalance(),
        ],
    )
    res = bt.Backtest(strat, bt_data, initial_capital=1000.0, integer_positions=True, progress_bar=False)
    out = bt.run(res)
    assert np.isfinite(out.stats.loc["total_return", "s"])
    assert res.strategy["neg"].position < 0

    # Rebalancing an existing negative-price position across price changes (buyback + add)
    s5 = StrategyBase("p5", children=[SecurityBase("neg")])
    s5.setup(data)
    s5.adjust(1000.0)
    s5.update(dts[0])
    s5.allocate(1000.0, "neg")
    s5.update(dts[1])
    s5.allocate(-400.0, "neg")
    s5.update(dts[1])
    assert s5["neg"].position > -27
    s5.close("neg")
    s5.update(dts[1])
    assert s5["neg"].position == 0
    assert s5.capital == pytest.approx(946.0)


@pytest.mark.parametrize(
    "weights, positions",
    [
        # 1.0 - 0.8 is just below 0.2, and 0.29 * 100000 just below 29000.
        ([0.8, 1.0], [800, 1000]),
        ([0.29, 0.57], [290, 570]),
        # Short targets, down to a single share.
        ([-0.7, -0.8, -0.1], [-700, -800, -100]),
        ([0.5, -0.001], [500, -1]),
        # Targets between two whole shares still round down.
        ([0.2995, 0.1005], [299, 100]),
    ],
)
def test_strategybase_rebalance_reaches_whole_share_targets(weights, positions):
    dates = pd.date_range("2020-01-01", periods=len(weights))
    data = pd.DataFrame({"a": 100.0}, index=dates)
    strategy = StrategyBase("s", [SecurityBase("a")])
    strategy.setup(data)
    strategy.adjust(100_000.0)

    for date, weight, position in zip(dates, weights, positions, strict=True):
        strategy.update(date)
        strategy.rebalance(weight, "a", base=100_000.0)
        assert strategy["a"].position == position
        assert strategy.capital == pytest.approx(100_000.0 - 100 * position)


def test_strategybase_rebalance_whole_share_target_with_multiplier():
    dates = pd.date_range("2020-01-01", periods=3)
    strategy = StrategyBase("s", [SecurityBase("a", multiplier=10)])
    strategy.setup(pd.DataFrame({"a": 12.5}, index=dates))
    strategy.adjust(100_000.0)
    for date, weight, position in zip(dates, [0.2, 0.3, 0.1], [160, 240, 80], strict=True):
        strategy.update(date)
        strategy.rebalance(weight, "a", base=100_000.0)
        assert strategy["a"].position == position


def test_strategybase_rebalance_keeps_fees_within_a_whole_share_target():
    dates = pd.date_range("2020-01-01", periods=1)
    strategy = StrategyBase("s", [SecurityBase("a")])
    strategy.setup(pd.DataFrame({"a": 100.0}, index=dates))
    strategy.set_commissions(lambda quantity, price: 1.0)
    strategy.adjust(100_000.0)
    strategy.update(dates[0])
    strategy.rebalance(0.29, "a")
    assert strategy["a"].position == 289


@pytest.mark.parametrize(
    "capital, price, holding, weight, expected",
    [
        (100_000.0, 100.0, 0, np.nextafter(0.29, 0.0), 289),
        (float(2**52), 1.0, 2**50, 0.25 + 0.75 / 2**52, 2**50),
    ],
)
def test_strategybase_rebalance_preserves_real_fractional_targets(capital, price, holding, weight, expected):
    date = pd.Timestamp("2020-01-01")
    strategy = StrategyBase("s", [SecurityBase("a")])
    strategy.setup(pd.DataFrame({"a": [price]}, index=[date]))
    strategy.adjust(capital)
    strategy.update(date)
    strategy.transact(holding, "a")
    strategy.rebalance(weight, "a")
    assert strategy["a"].position == expected


def _make_lazy_child_strategy(name, children, *, lazy_add, run_on_first_date=True, commissions=None):
    schedule = bt.algos.RunOnce() if run_on_first_date else bt.algos.RunDaily()
    child = bt.Strategy(
        name,
        algos=[
            schedule,
            bt.algos.SelectAll(),
            bt.algos.WeighEqually(),
            bt.algos.Rebalance(),
        ],
        children=children,
    )
    child.lazy_add = lazy_add
    if commissions is not None:
        child.set_commissions(commissions)
    return child


def test_lazy_strategy_child_stays_unmaterialized_when_untraded():
    dates = pd.bdate_range("2020-01-01", periods=4)
    prices = pd.DataFrame({"a": [100.0, 102.0, 104.0, 106.0], "b": [50.0, 51.0, 52.0, 53.0]}, index=dates)

    sub = _make_lazy_child_strategy("sub", ["b"], lazy_add=True)
    parent = bt.Strategy(
        "parent",
        algos=[bt.algos.RunOnce(), bt.algos.SelectAll(), bt.algos.WeighEqually(), bt.algos.Rebalance()],
        children=["a", sub],
    )
    backtest = bt.Backtest(parent, prices, initial_capital=1000.0, integer_positions=False)
    backtest.run()

    assert list(backtest.strategy.children) == ["a"]
    assert backtest.strategy._strat_children == []
    assert list(backtest.strategy.universe.columns) == ["a"]
    assert "sub" in backtest.strategy._lazy_children
    assert backtest.strategy.children["a"].position == pytest.approx(10.0)
    assert backtest.strategy.value == pytest.approx(1060.0)


def test_lazy_strategy_activation_preserves_pending_parent_valuation():
    date = pd.Timestamp("2020-01-01")
    child = bt.Strategy("sub")
    child.lazy_add = True
    parent = bt.Strategy("parent", children=[bt.Security("a"), child])
    parent.set_commissions(lambda q, p: 7.0)
    parent.setup(pd.DataFrame({"a": [100.0]}, index=[date]))
    parent.adjust(1000.0)
    parent.update(date)

    parent.transact(1.0, "a")
    parent.rebalance(0.5, "sub", base=1000.0, update=False)

    assert parent.value == pytest.approx(993.0)


def test_lazy_fixed_income_child_setup_failure_does_not_register_child():
    date = pd.Timestamp("2020-01-01")
    child = bt.FixedIncomeStrategy("sub")
    child.lazy_add = True
    parent = bt.Strategy("parent", children=[child])
    parent.setup(pd.DataFrame({"a": [100.0]}, index=[date]))
    parent.adjust(1000.0)
    parent.update(date)

    for _ in range(2):
        with pytest.raises(ValueError, match="Cannot have fixed income strategy child"):
            parent.allocate(500.0, child="sub")
        assert not parent.children
        assert "sub" not in parent.universe.columns
        parent.update(date)
        assert parent.capital == 1000.0


def test_lazy_strategy_retries_failed_initial_update_and_publishes_quote():
    class FailsOnActivation(bt.Strategy):
        def update(self, date, data=None, inow=None):
            if self.parent is not self and self.root.fail_activation:
                raise ValueError("activation failed")
            return super().update(date, data, inow)

    dates = pd.date_range("2020-01-01", periods=2)
    child = FailsOnActivation("sub")
    child.lazy_add = True
    parent = bt.Strategy("parent", children=[child])
    parent.setup(pd.DataFrame({"a": [100.0, 101.0]}, index=dates))
    parent.adjust(1000.0)
    parent.update(dates[0])
    parent.update(dates[1])
    parent.fail_activation = True

    with pytest.raises(ValueError, match="activation failed"):
        parent.allocate(500.0, child="sub")
    assert not parent.children
    assert "sub" not in parent.universe.columns

    parent.fail_activation = False
    parent.allocate(500.0, child="sub", update=False)
    expected = pd.Series([np.nan, 100.0], index=dates, name="sub")
    pd.testing.assert_series_equal(parent.universe["sub"], expected)


def test_restore_strategy_with_legacy_lazy_child_registry():
    date = pd.Timestamp("2020-01-01")
    child = bt.Strategy("sub")
    child.lazy_add = True
    parent = bt.Strategy("parent", children=[child])
    parent.setup(pd.DataFrame({"a": [100.0]}, index=[date]))
    parent.adjust(1000.0)
    # Older saves listed unmaterialized strategies alongside active children.
    parent._has_strat_children = True
    parent._strat_children.append("sub")

    restored = pickle.loads(pickle.dumps(parent))
    restored.update(date)
    restored.allocate(500.0, child="sub")
    assert restored.children["sub"].capital == 500.0


def test_lazy_strategy_activation_keeps_the_configured_commission_callable():
    class Commission:
        fee = 1.0

        def __call__(self, q, p):
            return self.fee

    date = pd.Timestamp("2020-01-01")
    child = bt.Strategy("sub", children=["a"])
    child.lazy_add = True
    parent = bt.Strategy("parent", children=[child])
    commission = Commission()
    parent.set_commissions(commission)
    parent.setup(pd.DataFrame({"a": [100.0]}, index=[date]))
    parent.adjust(1000.0)
    parent.update(date)

    parent.allocate(500.0, child="sub")
    commission.fee = 4.0
    parent["sub"].transact(1.0, "a")

    assert parent["sub"].fees.loc[date] == 4.0


def test_lazy_strategy_activation_before_first_update_preserves_price_index():
    dates = pd.date_range("2020-01-01", periods=2)
    child = bt.Strategy("sub")
    child.lazy_add = True
    parent = bt.Strategy("parent", children=[child])
    parent.setup(pd.DataFrame({"a": [100.0, 101.0]}, index=dates))
    parent.adjust(1000.0)

    parent.allocate(500.0, child="sub")

    pd.testing.assert_index_equal(parent._universe.index, dates)
    assert parent._universe["sub"].isna().all()


def test_lazy_strategy_activation_publishes_overridden_price():
    class PremiumStrategy(bt.Strategy):
        @property
        def price(self):
            return 2.0 * super().price

    date = pd.Timestamp("2020-01-01")
    child = PremiumStrategy("sub")
    child.lazy_add = True
    parent = bt.Strategy("parent", children=[child])
    parent.setup(pd.DataFrame({"a": [100.0]}, index=[date]))
    parent.adjust(1000.0)
    parent.update(date)

    parent.allocate(500.0, child="sub", update=False)
    first_quote = parent.universe.at[date, "sub"]
    parent.update(date)

    assert first_quote == parent.universe.at[date, "sub"] == parent["sub"].price


def test_lazy_strategy_child_materializes_with_clean_universe_and_matches_eager():
    dates = pd.bdate_range("2020-01-01", periods=5)
    prices = pd.DataFrame(
        {
            "a": [100.0, 101.0, 103.0, 102.0, 105.0],
            "b": [50.0, 51.0, 50.0, 52.0, 54.0],
        },
        index=dates,
    )

    def run_case(lazy_add):
        sub = bt.Strategy(
            "sub",
            algos=[
                bt.algos.RunOnDate(dates[1]),
                bt.algos.SelectAll(),
                bt.algos.WeighEqually(),
                bt.algos.Rebalance(),
            ],
            children=["b"],
        )
        sub.lazy_add = lazy_add
        parent = bt.Strategy(
            "parent",
            algos=[
                bt.algos.RunOnDate(dates[1]),
                bt.algos.WeighSpecified(sub=1.0),
                bt.algos.Rebalance(),
            ],
            children=["a", sub],
        )
        backtest = bt.Backtest(parent, prices, initial_capital=1000.0, integer_positions=False)
        backtest.run()
        return backtest

    eager = run_case(False)
    lazy = run_case(True)

    sub_node = lazy.strategy.children["sub"]
    assert "sub" not in sub_node.universe.columns
    assert list(sub_node.universe.columns) == ["b"]
    assert lazy.strategy._strat_children == ["sub"]
    assert sub_node.children["b"].position == pytest.approx(eager.strategy.children["sub"].children["b"].position)
    assert sub_node.children["b"].position > 0.0
    pd.testing.assert_series_equal(lazy.strategy.values, eager.strategy.values)
    pd.testing.assert_series_equal(lazy.strategy.prices, eager.strategy.prices)
    pd.testing.assert_series_equal(lazy.strategy.universe["sub"].loc[dates[1] :], eager.strategy.universe["sub"].loc[dates[1] :])


@pytest.mark.parametrize("custom_child_comm", [False, True])
def test_lazy_strategy_child_inherits_parent_commissions(custom_child_comm):
    dates = pd.bdate_range("2020-01-01", periods=5)
    prices = pd.DataFrame(
        {
            "a": [100.0, 101.0, 103.0, 102.0, 105.0],
            "b": [50.0, 51.0, 50.0, 52.0, 54.0],
        },
        index=dates,
    )
    def parent_comm(q, p):
        return abs(q) * 0.5

    def child_comm(q, p):
        return abs(q) * 1.5

    child_comm_fn = child_comm if custom_child_comm else None

    def run_case(lazy_add):
        sub = bt.Strategy(
            "sub",
            algos=[
                bt.algos.RunOnDate(dates[1]),
                bt.algos.SelectAll(),
                bt.algos.WeighEqually(),
                bt.algos.Rebalance(),
            ],
            children=["b"],
        )
        sub.lazy_add = lazy_add
        if child_comm_fn is not None:
            sub.set_commissions(child_comm_fn)
        parent = bt.Strategy(
            "parent",
            algos=[
                bt.algos.RunOnDate(dates[1]),
                bt.algos.WeighSpecified(sub=1.0),
                bt.algos.Rebalance(),
            ],
            children=["a", sub],
        )
        backtest = bt.Backtest(parent, prices, initial_capital=1000.0, commissions=parent_comm, integer_positions=False)
        backtest.run()
        return backtest

    eager = run_case(False)
    lazy = run_case(True)

    expected_paper_fee = eager.strategy.children["sub"]._paper.fees.iloc[2]
    assert expected_paper_fee > 0.0
    assert lazy.strategy.children["sub"]._paper.fees.iloc[2] == pytest.approx(expected_paper_fee)
    assert lazy.strategy.children["sub"].fees.iloc[2] == pytest.approx(eager.strategy.children["sub"].fees.iloc[2])
    pd.testing.assert_series_equal(lazy.strategy.prices, eager.strategy.prices)
    pd.testing.assert_series_equal(lazy.strategy.values, eager.strategy.values)


def test_lazy_strategy_child_nested_and_commissions():
    dates = pd.bdate_range("2020-01-01", periods=5)
    prices = pd.DataFrame(
        {
            "a": [100.0, 101.0, 103.0, 102.0, 105.0],
            "b": [50.0, 51.0, 50.0, 52.0, 54.0],
        },
        index=dates,
    )
    def comm(q, p):
        return abs(q) * 0.25

    def run_case(lazy_add):
        grandchild = bt.Strategy(
            "grandchild",
            algos=[
                bt.algos.RunOnDate(dates[1]),
                bt.algos.SelectAll(),
                bt.algos.WeighEqually(),
                bt.algos.Rebalance(),
            ],
            children=["b"],
        )
        grandchild.lazy_add = lazy_add
        child = bt.Strategy(
            "child",
            algos=[
                bt.algos.RunOnDate(dates[1]),
                bt.algos.WeighSpecified(grandchild=1.0),
                bt.algos.Rebalance(),
            ],
            children=[grandchild],
        )
        child.lazy_add = lazy_add
        root = bt.Strategy(
            "root",
            algos=[
                bt.algos.RunOnDate(dates[1]),
                bt.algos.WeighSpecified(child=1.0),
                bt.algos.Rebalance(),
            ],
            children=["a", child],
        )
        backtest = bt.Backtest(root, prices, initial_capital=1000.0, commissions=comm, integer_positions=False)
        backtest.run()
        return backtest

    eager = run_case(False)
    lazy = run_case(True)

    grandchild_node = lazy.strategy.children["child"].children["grandchild"]
    assert grandchild_node.children["b"].position > 0.0
    assert grandchild_node._paper.fees.iloc[2] > 0.0
    pd.testing.assert_series_equal(lazy.strategy.values, eager.strategy.values)
    pd.testing.assert_series_equal(lazy.strategy.prices, eager.strategy.prices)
    pd.testing.assert_series_equal(lazy.strategy.fees, eager.strategy.fees)


def test_lazy_fixed_income_strategy_child_matches_eager():
    dates = pd.bdate_range("2020-01-01", periods=5)
    prices = pd.DataFrame({"bond": [100.0, 101.0, 102.0, 101.5, 103.0]}, index=dates)
    notional = pd.Series([1000.0], index=[dates[1]])

    def run_case(lazy_add):
        sub = bt.FixedIncomeStrategy(
            "sub",
            algos=[
                bt.algos.RunOnDate(dates[1]),
                bt.algos.SetNotional("notional"),
                bt.algos.SelectAll(),
                bt.algos.WeighEqually(),
                bt.algos.Rebalance(),
            ],
            children=["bond"],
        )
        sub.lazy_add = lazy_add
        parent = bt.FixedIncomeStrategy(
            "parent",
            algos=[
                bt.algos.RunOnDate(dates[1]),
                bt.algos.SetNotional("notional"),
                bt.algos.WeighSpecified(sub=1.0),
                bt.algos.Rebalance(),
            ],
            children=[sub],
        )
        backtest = bt.Backtest(parent, prices, additional_data={"notional": notional})
        backtest.run()
        return backtest

    eager = run_case(False)
    lazy = run_case(True)

    assert lazy.strategy.children["sub"].children["bond"].position == pytest.approx(eager.strategy.children["sub"].children["bond"].position)
    assert lazy.strategy.children["sub"].children["bond"].position > 0.0
    pd.testing.assert_series_equal(lazy.strategy.values, eager.strategy.values)
    pd.testing.assert_series_equal(lazy.strategy.prices, eager.strategy.prices)


def test_lazy_strategy_child_wires_cost_model_in_real_and_paper_trees():
    dates = pd.bdate_range("2020-01-01", periods=5)
    prices = pd.DataFrame(
        {
            "a": [100.0, 101.0, 103.0, 102.0, 105.0],
            "b": [50.0, 51.0, 50.0, 52.0, 54.0],
        },
        index=dates,
    )
    volume = pd.DataFrame(1_000_000.0, index=dates, columns=prices.columns)
    volatility = pd.DataFrame(0.02, index=dates, columns=prices.columns)

    def run_case(lazy_add):
        grandchild = bt.Strategy(
            "grandchild",
            algos=[
                bt.algos.RunOnDate(dates[1]),
                bt.algos.SelectAll(),
                bt.algos.WeighEqually(),
                bt.algos.Rebalance(),
            ],
            children=["b"],
        )
        grandchild.lazy_add = lazy_add
        child = bt.Strategy(
            "child",
            algos=[
                bt.algos.RunOnDate(dates[1]),
                bt.algos.WeighSpecified(grandchild=1.0),
                bt.algos.Rebalance(),
            ],
            children=[grandchild],
        )
        child.lazy_add = lazy_add
        root = bt.Strategy(
            "root",
            algos=[
                bt.algos.RunOnDate(dates[1]),
                bt.algos.WeighSpecified(child=1.0),
                bt.algos.Rebalance(),
            ],
            children=["a", child],
        )
        backtest = bt.Backtest(
            root,
            prices,
            initial_capital=1000.0,
            commissions=bt.AlmgrenChrissCostModel(alpha=0, beta=0, epsilon=0.02),
            volume=volume,
            volatility=volatility,
            integer_positions=False,
        )
        backtest.run()
        return backtest

    eager = run_case(False)
    lazy = run_case(True)

    eager_gc = eager.strategy.children["child"].children["grandchild"]
    lazy_gc = lazy.strategy.children["child"].children["grandchild"]
    assert lazy_gc._paper.fees.iloc[2] > 0.0
    assert lazy_gc._paper.fees.iloc[2] == pytest.approx(eager_gc._paper.fees.iloc[2])
    assert lazy.strategy.children["child"]._paper.fees.iloc[2] == pytest.approx(
        eager.strategy.children["child"]._paper.fees.iloc[2]
    )
    pd.testing.assert_series_equal(lazy.strategy.values, eager.strategy.values)
    pd.testing.assert_series_equal(lazy.strategy.prices, eager.strategy.prices)
    pd.testing.assert_series_equal(lazy.strategy.fees, eager.strategy.fees)
    pd.testing.assert_series_equal(
        lazy.strategy.universe["child"].loc[dates[1] :],
        eager.strategy.universe["child"].loc[dates[1] :],
    )
