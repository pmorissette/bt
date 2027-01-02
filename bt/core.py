"""
Contains the core building blocks of the framework.
"""

import math
from copy import deepcopy
from hashlib import sha256
from inspect import getattr_static
from operator import attrgetter
from types import MemberDescriptorType

import cython as cy
import numpy as np
import pandas as pd

PAR = 100.0
TOL = 1e-16
# Relative tolerance for the fractional quantity search in SecurityBase.allocate.
# It has to exceed float64 resolution: outlay() rounds several times and q moves in
# ulp steps, so the closest outlays can be a couple of ulps away from the amount.
ALLOCATE_RTOL = 4 * np.finfo(float).eps
# How far, in shares, the whole-share search in SecurityBase.allocate looks past a
# commission jump for a quantity that fits before it gives up.
ALLOCATE_MAX_REACH = 2**40
# A strategy's previous value smaller than this fraction of its current value or of the
# date's flows is lost in their rounding (an emptied account receiving a deposit, say),
# so a return measured on it would be noise.
FLOW_BASE_RTOL = np.sqrt(np.finfo(float).eps)


@cy.locals(x=cy.double)
def is_zero(x):
    """
    Test for zero that is robust against floating point precision errors
    """
    return abs(x) < TOL


@cy.ccall
def _promote_narrow_float(value):
    """Prevent NumPy float16/32 from narrowing double-precision accounting."""
    if type(value) is float:
        return value
    if type(value) in (np.float16, np.float32):
        return float(value)
    if type(value) is np.ndarray and value.ndim == 0 and value.dtype.type in (np.float16, np.float32):
        return float(value)
    return value


_CUSTOM_FILL_SCALAR_TYPES = (int, float, np.float16, np.float32, *(np.dtype(code).type for code in np.typecodes["AllInteger"]))


def _require_custom_fill_tracking(bidoffer_set):
    if not bidoffer_set:
        raise ValueError('Cannot transact at custom prices when "bidoffer" has not been passed during setup to enable bid-offer tracking.')


def _custom_fill_commission_price(price, multiplier):
    narrow = (np.float16, np.float32)
    price_type, multiplier_type = type(price), type(multiplier)
    if (price_type in narrow and multiplier_type in _CUSTOM_FILL_SCALAR_TYPES) or (multiplier_type in narrow and price_type in _CUSTOM_FILL_SCALAR_TYPES):
        # Narrowing can overflow an operand before multiplication, even for a zero product.
        try:
            wide_price = float(price) * float(multiplier)
        except OverflowError:
            pass
        else:
            if math.isfinite(wide_price):
                with np.errstate(over="ignore", invalid="ignore"):
                    native_price = price * multiplier
                return native_price if math.isfinite(native_price) else wide_price
    return price * multiplier


def _carry_observation(series, inow):
    """Use faster scalar indexing while retaining custom iloc and invalid-index behavior."""
    # Keep integer subclasses' comparison hooks on the native iloc path.
    if type(series) is pd.Series and type(inow) is int and -len(series) <= inow < len(series):
        return series.iat[inow]
    return series.iloc[inow]


def _aggregate_security_series(securities, get_history):
    """Collect owned histories and sum securities sharing a name."""
    # Copy the first history before later getters can change it. Building a
    # dict and using add avoids chained column writes under pandas Copy-on-Write.
    cols: dict[str, pd.Series] = {}
    for x in securities:
        if x.name in cols:
            cols[x.name] = cols[x.name].add(get_history(x), fill_value=0)
        else:
            cols[x.name] = get_history(x).copy()
    return cols


def _aggregate_security_history(securities, get_history):
    return pd.DataFrame(_aggregate_security_series(securities, get_history))


def _transaction_frame(histories):
    frame = pd.DataFrame(histories)
    if isinstance(frame.columns, pd.MultiIndex):
        # Keep each security on one level when unstacking. Use the original
        # names because pandas pads shorter tuples when building a MultiIndex.
        frame.columns = pd.Index(list(histories), tupleize_cols=False)
    return frame


def _security_trades(security):
    """Net quantity traded per bar: position changes other than splits (see CorporateActions)."""
    positions = security.positions
    trades = positions.diff()
    trades.iloc[0] = positions.iloc[0]
    for date, quantity in getattr(security, "_split_quantities", {}).items():
        trades.loc[date] -= quantity
    return trades


class Node:
    """
    The Node is the main building block in bt's tree structure design.
    Both StrategyBase and SecurityBase inherit Node. It contains the
    core functionality of a tree node.

    Args:
        * name (str): The Node name
        * parent (Node): The parent Node
        * children (dict, list): A collection of children. If dict,
          the format is {name: child}, if list then list of children.
          Children can be any type of Node or str.
          String values correspond to children which will be lazily created
          with that name when needed.

    Attributes:
        * name (str): Node name
        * parent (Node): Node parent
        * root (Node): Root node of the tree (topmost node)
        * children (dict): Node's children
        * now (datetime): Used when backtesting to store current date
        * stale (bool): Flag used to determine if Node is stale and need
          updating
        * prices (TimeSeries): Prices of the Node. Prices for a security will
          be the security's price, for a strategy it will be an index that
          reflects the value of the strategy over time.
        * price (float): last price
        * value (float): last value
        * notional_value (float): last notional value. Notional value is used
          when fixed_income=True. It is always positive for strategies, but
          is signed for securities (and typically set to either market value,
          position, or zero).
        * weight (float): weight in parent
        * full_name (str): Name including parents' names
        * members (list): Current Node + node's children
        * fixed_income (bool): Whether the node corresponds to a fixed income
          component, which would use notional-weighting instead of market
          value weighing. See also :class:`FixedIncomeStrategy <bt.core.FixedIncomeStrategy>`
          for more details.
    """

    _capital = cy.declare(cy.double)
    _price = cy.declare(cy.double)
    _value = cy.declare(cy.double)
    _notl_value = cy.declare(cy.double)
    _weight = cy.declare(cy.double)
    _issec = cy.declare(cy.bint)
    _has_strat_children = cy.declare(cy.bint)
    _fixed_income = cy.declare(cy.bint)
    _bidoffer_set = cy.declare(cy.bint)
    _bidoffer_paid = cy.declare(cy.double)

    def __init__(self, name, parent=None, children=None):
        self.name = name

        # children helpers
        self.children = {}
        self._lazy_children = {}
        self._universe_tickers = []
        self._childrenv = []  # Shortcut to self.children.values()
        self._original_children_are_present = (children is not None) and (len(children) >= 1)

        # strategy children helpers
        self._has_strat_children = False
        self._strat_children = []

        if parent is None:
            self.parent = self
            self.root = self
            # by default all positions are integer
            self.integer_positions = True
        else:
            self.parent = parent
            parent._add_children([self], dc=False)

        self._add_children(children, dc=True)

        # set default value for now
        self.now = 0
        # A new root starts clean. Registering a child must preserve pending
        # updates from earlier trades so later value and weight reads refresh it.
        if parent is None:
            self.root.stale = False

        # helper vars
        self._price = 0
        self._value = 0
        self._notl_value = 0
        self._weight = 0
        self._capital = 0

        # is security flag - used to avoid updating 0 pos securities
        self._issec = False

        # fixed income flag - used to turn on notional weighing
        self._fixed_income = False
        # flag for whether to do bid/offer accounting
        self._bidoffer_set = False
        self._bidoffer_paid = 0

    @property
    def data(self):
        if getattr(self, "_data_ready", False):
            self._sync_data()
        return self._data

    @data.setter
    def data(self, value):
        self._data = value

    def _sync_data(self):
        # Copies and pandas consolidation can detach columns from NumPy storage.
        data = self._data
        blocks = getattr(data._mgr, "blocks", None)
        if blocks is not None and blocks is self._data_blocks:
            return
        shared = True
        for column, values in self._data_arrays.items():
            if not np.shares_memory(data[column].to_numpy(copy=False), values):
                data[column] = values
                shared = False
        # BlockManager replaces this tuple on column insertion/consolidation.
        self._data_blocks = blocks if shared else None

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("_data_blocks", None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._data_blocks = None
        # deepcopy/pickle preserve array references, but copy Series separately.
        for name, values in state.items():
            if name.endswith("_arr"):
                series = state.get(name[:-4])
                if isinstance(series, pd.Series):
                    setattr(self, name[:-4], pd.Series(values, index=series.index, name=series.name, copy=False))

    def _allocate_data(self, index, columns):
        # A single block keeps pandas 1.x consolidation from detaching our arrays.
        values = np.zeros((len(index), len(columns)), dtype=np.float64, order="F")
        self._data = pd.DataFrame(values, index=index, columns=columns, copy=False)
        self._data_arrays = dict(zip(columns, values.T))
        self._data_blocks = None
        return self._data_arrays

    def __getitem__(self, key):
        return self.children[key]

    def _add_children(self, children, dc):
        """
        Add the collection of children to the current node, where
        children is either an iterable of children objects/strings, or
        a dictionary

        Args:
            dc (bool): Whether or not to deepcopy nodes before adding them.
        """
        # if at least 1 children is specified
        if children is not None:
            if isinstance(children, dict):
                # Preserve the names from the dictionary by renaming the nodes
                tmp = []
                for name, c in children.items():
                    if isinstance(c, str):
                        tmp.append(name)
                    else:
                        if dc:
                            c = deepcopy(c)
                        c.name = name
                        tmp.append(c)
                children = tmp

            for c in children:
                if dc:  # deepcopy object for possible later reuse
                    c = deepcopy(c)

                if isinstance(c, str):
                    if c in self._universe_tickers:
                        raise ValueError(f"Child {c} already exists")

                    # Create default security with lazy_add
                    c = Security(c, lazy_add=True)

                if getattr(c, "lazy_add", False):
                    self._lazy_children[c.name] = c
                else:
                    if c.name in self.children:
                        raise ValueError(f"Child {c} already exists")

                    c.parent = self
                    c._set_root(self.root)
                    c.use_integer_positions(self.integer_positions)

                    self.children[c.name] = c
                    self._childrenv.append(c)

                # if strategy, turn on flag and add name to list once active;
                # lazy strategy children register when materialized
                if isinstance(c, StrategyBase):
                    if not getattr(c, "lazy_add", False):
                        self._has_strat_children = True
                        if c.name not in self._strat_children:
                            self._strat_children.append(c.name)
                # if not strategy, then we will want to add this to
                # universe_tickers to filter on setup
                elif c.name not in self._universe_tickers:
                    self._universe_tickers.append(c.name)

    def _set_root(self, root):
        self.root = root
        for c in self._childrenv:
            c._set_root(root)

    def use_integer_positions(self, integer_positions):
        """
        Set indicator to use (or not) integer positions for a given strategy or
        security.

        By default all positions in number of stocks should be integer.
        However this may lead to unexpected results when working with adjusted
        prices of stocks. Because of series of reverse splits of stocks, the
        adjusted prices back in time might be high. Thus rounding of desired
        amount of stocks to buy may lead to having 0, and thus ignoring this
        stock from backtesting.
        """
        self.integer_positions = integer_positions
        for c in self._childrenv:
            c.use_integer_positions(integer_positions)

    @property
    def fixed_income(self):
        """
        Whether the node is a fixed income node (using notional weighting).
        """
        return self._fixed_income

    @property
    def prices(self):
        """
        A TimeSeries of the Node's price.
        """
        # can optimize depending on type -
        # securities don't need to check stale to
        # return latest prices, whereas strategies do...
        raise NotImplementedError()

    @property
    def price(self):
        """
        Current price of the Node
        """
        # can optimize depending on type -
        # securities don't need to check stale to
        # return latest prices, whereas strategies do...
        raise NotImplementedError()

    @property
    def value(self):
        """
        Current value of the Node
        """
        if self.root.stale:
            self.root.update(self.root.now, None)
        return self._value

    @property
    def notional_value(self):
        """
        Current notional value of the Node
        """
        if self.root.stale:
            self.root.update(self.root.now, None)
        return self._notl_value

    @property
    def weight(self):
        """
        Current weight of the Node (with respect to the parent).
        """
        if self.root.stale:
            self.root.update(self.root.now, None)
        return self._weight

    def setup(self, universe, **kwargs):
        """
        Setup method used to initialize a Node with a universe, and potentially other information.
        """
        raise NotImplementedError()

    def update(self, date, data=None, inow=None):
        """
        Update Node with latest date, and optionally some data.
        """
        raise NotImplementedError()

    def adjust(self, amount, update=True, flow=True):
        """
        Adjust Node value by amount.
        """
        raise NotImplementedError()

    def allocate(self, amount, update=True):
        """
        Allocate capital to Node.
        """
        raise NotImplementedError()

    @property
    def members(self):
        """
        Node members. Members include current node as well as Node's
        children.
        """
        res = [self]
        for c in list(self.children.values()):
            res.extend(c.members)
        return res

    @property
    def full_name(self):
        if self.parent == self:
            return self.name
        else:
            return f"{self.parent.full_name}>{self.name}"

    def __repr__(self):
        return f"<{self.__class__.__name__} {self.full_name}>"

    def _dot_id(self):
        names = []
        node = self
        while node.parent is not node:
            parent = node.parent
            name = node.name
            if parent.children.get(name) is not node:
                # Keep the registered path if the node was renamed.
                name = next((key for key, child in parent.children.items() if child is node), name)
            names.append(name)
            node = parent
        names.append(node.name)
        # Keep IDs stable across exports and within Graphviz's token length limit.
        path = ascii(tuple(reversed(names))).encode("ascii")
        return "n" + sha256(path).hexdigest()

    def _dot_label(self):
        return str(self.name or repr(self)).replace("\x00", r"\x00").replace("\\", "\\\\").replace('"', r"\"").replace("\n", r"\n")

    def to_dot(self, root=True):
        """
        Represent the node structure in DOT format.
        """
        identifier = self._dot_id()
        lines = [f'\t{identifier} [label="{self._dot_label()}"]']
        for child in self.children.values():
            child_id = child._dot_id()
            child_body = child.to_dot(False)
            if not child_body.startswith(f"\t{child_id} [") and f"\n\t{child_id} [" not in child_body:
                # Older overrides can declare the child under its name.
                child_id = f'"{child._dot_label()}"'
            lines.append(f"\t{identifier} -> {child_id}")
            lines.append(child_body)
        body = "\n".join(lines)
        if root:
            return f"digraph {{\n{body}\n}}"
        return body


class StrategyBase(Node):
    """
    Strategy Node. Used to define strategy logic within a tree.
    A Strategy's role is to allocate capital to it's children
    based on a function.

    Args:
        * name (str): Strategy name
        * children (dict, list): A collection of children. If dict,
          the format is {name: child}, if list then list of children.
          Children can be any type of Node or str.
          String values correspond to children which will be lazily created
          with that name when needed.
        * parent (Node): The parent Node

    Attributes:
        * name (str): Strategy name
        * parent (Strategy): Strategy parent
        * root (Strategy): Root node of the tree (topmost node)
        * children (dict): Strategy's children
        * now (datetime): Used when backtesting to store current date
        * stale (bool): Flag used to determine if Strategy is stale and need
          updating
        * prices (TimeSeries): Prices of the Strategy - basically an index that
          reflects the value of the strategy over time.
        * outlays (DataFrame): Outlays for each SecurityBase child
        * price (float): last price
        * value (float): last value
        * notional_value (float): last notional value
        * weight (float): weight in parent
        * full_name (str): Name including parents' names
        * members (list): Current Strategy + strategy's children
        * securities (list): List of strategy children that are of type
          SecurityBase
        * commission_fn (fn(quantity, price)): A function used to determine the
          commission (transaction fee) amount. Could be used to model
          slippage (implementation shortfall). Note that often fees are
          symmetric for buy and sell and absolute value of quantity should
          be used for calculation. A dynamically attached Strategy inherits
          its parent's current non-default commission function.
        * capital (float): Capital amount in Strategy - cash
        * universe (DataFrame): Data universe available at the current time.
          Universe contains the data passed in when creating a Backtest. Use
          this data to determine strategy logic.

    """

    _net_flows = cy.declare(cy.double)
    _recorded_flows = cy.declare(cy.double)
    _last_value = cy.declare(cy.double)
    _last_notl_value = cy.declare(cy.double)
    _last_price = cy.declare(cy.double)
    _last_fee = cy.declare(cy.double)
    _paper_trade = cy.declare(cy.bint)
    bankrupt = cy.declare(cy.bint)
    _last_chk = cy.declare(cy.bint)

    def __init__(self, name, children=None, parent=None):
        Node.__init__(self, name, children=children, parent=parent)
        self._weight = 1
        self._value = 0
        self._notl_value = 0
        self._price = PAR

        # helper vars
        self._net_flows = 0
        self._recorded_flows = 0.0
        self._last_value = 0
        self._last_notl_value = 0
        self._last_price = PAR
        self._last_fee = 0

        self._last_chk = 0

        self._paper_trade = False

        # default commission function
        self.commission_fn = self._dflt_comm_fn
        if isinstance(parent, StrategyBase):
            commission_fn = parent.commission_fn
            # Install configured fees before setup copies the subtree for paper trading.
            if getattr(commission_fn, "__func__", None) is not StrategyBase._dflt_comm_fn:
                self.set_commissions(commission_fn)

        self._positions = None
        self.bankrupt = False

    def __setstate__(self, state):
        super().__setstate__(state)
        if "_recorded_flows" not in state:
            # An older pickle may have pending adjustments. Revalue on the next update.
            self._recorded_flows = math.nan
        if any(name not in self.children for name in self._strat_children):
            # Older saves also registered strategy children that were still lazy.
            self._strat_children = [name for name in self._strat_children if name in self.children]
            self._has_strat_children = bool(self._strat_children)

    @property
    def price(self):
        """
        Current price.
        """
        if self.root.stale:
            self.root.update(self.now, None)
        return self._price

    @property
    def prices(self):
        """
        TimeSeries of prices.
        """
        if self.root.stale:
            self.root.update(self.now, None)
        return self._prices.loc[: self.now]

    @property
    def values(self):
        """
        TimeSeries of values.
        """
        if self.root.stale:
            self.root.update(self.now, None)
        return self._values.loc[: self.now]

    @property
    def notional_values(self):
        """
        TimeSeries of notional values.
        """
        if self.root.stale:
            self.root.update(self.now, None)
        return self._notl_values.loc[: self.now]

    @property
    def capital(self):
        """
        Current capital - amount of unallocated capital left in strategy.
        """
        # no stale check needed
        return self._capital

    @property
    def cash(self):
        """
        TimeSeries of unallocated capital.
        """
        # no stale check needed
        return self._cash

    @property
    def fees(self):
        """
        TimeSeries of fees, including those charged to child strategies.
        """
        if self.root.stale:
            self.root.update(self.now, None)
        return self._fees.loc[: self.now]

    @property
    def flows(self):
        """
        TimeSeries of flows.
        """
        if self.root.stale:
            self.root.update(self.now, None)
        return self._all_flows.loc[: self.now]

    @property
    def bidoffer_paid(self):
        """
        Bid/offer spread paid on transactions in the current step
        """
        if self._bidoffer_set:
            if self.root.stale:
                self.root.update(self.now, None)
            return self._bidoffer_paid
        else:
            raise RuntimeError('Bid/offer accounting not turned on: "bidoffer" argument not provided during setup')

    @property
    def bidoffers_paid(self):
        """
        TimeSeries of bid/offer spread paid on transactions in each step
        """
        if self._bidoffer_set:
            if self.root.stale:
                self.root.update(self.now, None)
            return self._bidoffers_paid.loc[: self.now]
        else:
            raise RuntimeError('Bid/offer accounting not turned on: "bidoffer" argument not provided during setup')

    @property
    def universe(self):
        """
        Data universe available at the current time.
        Universe contains the data passed in when creating a Backtest.
        Use this data to determine strategy logic.
        """
        # avoid windowing every time
        # if calling and on same date return
        # cached value
        if self.now == self._last_chk:
            return self._funiverse
        else:
            self._last_chk = self.now
            self._funiverse = self._universe.loc[: self.now]
            return self._funiverse

    @property
    def securities(self):
        """
        Returns a list of children that are of type SecurityBase
        """
        return [x for x in self.members if isinstance(x, SecurityBase)]

    @property
    def outlays(self):
        """
        Returns a DataFrame of outlays for each child SecurityBase
        """
        if self.root.stale:
            self.root.update(self.root.now, None)
        return _aggregate_security_history(self.securities, attrgetter("outlays"))

    @property
    def positions(self):
        """
        TimeSeries of positions.
        """
        # if accessing and stale - update first
        if self.root.stale:
            self.root.update(self.root.now, None)

        vals = _aggregate_security_history((x for x in self.members if isinstance(x, SecurityBase)), attrgetter("positions"))
        self._positions = vals.fillna(0.0)
        return vals

    def setup(self, universe, **kwargs):
        """
        Setup strategy with universe. This will speed up future calculations
        and updates.
        """
        # save full universe in case we need it
        self._original_data = universe
        self._setup_kwargs = kwargs

        # Guard against fixed income children of regular
        # strategies as the "price" is just a reference
        # value and should not be used for capital allocation
        if self.fixed_income and not self.parent.fixed_income:
            raise ValueError(f"Cannot have fixed income strategy child ({self.name}) of non-fixed income strategy ({self.parent.name})")

        # determine if needs paper trading
        # and setup if so
        if self is not self.parent:
            self._paper_trade = True
            self._paper_amount = 1000000

            paper = deepcopy(self)
            paper.parent = paper
            paper._set_root(paper)
            paper._paper_trade = False
            paper.setup(self._original_data, **kwargs)
            paper.adjust(self._paper_amount)
            self._paper = paper

        # filter only if the node has any children specified as input,
        # otherwise we use the full universe. If all children are strategies,
        # funiverse will be empty, to signal that no other ticker should be
        # used in addition to the strategies
        if self._original_children_are_present:
            # Limit the universe by name while preserving its original column order.
            valid_filter = universe.columns.isin(self._universe_tickers)

            funiverse = universe.loc[:, valid_filter].copy()

            # if we have strat children, we will need to create their columns
            # in the new universe
            if self._has_strat_children:
                # Keep a bound setter so compiled setup retains the owned frame
                # during pandas' chained-assignment check.
                set_quote = funiverse.__setitem__
                for c in self._strat_children:
                    set_quote(c, np.nan)

            # must create to avoid pandas warning
            funiverse = pd.DataFrame(funiverse)
        else:
            # Copy the full universe only when retained, avoiding a discarded allocation.
            funiverse = universe.copy()

        self._universe = funiverse
        # holds filtered universe
        self._funiverse = funiverse
        self._last_chk = None

        # We're not bankrupt yet
        self.bankrupt = False

        # Use NumPy storage with cached pandas views for public history access.
        self._index = funiverse.index
        columns = ["price", "value", "notional_value", "cash", "fees", "flows"]
        self._bidoffer_set = "bidoffer" in kwargs
        self._bidoffer_paid = 0
        if self._bidoffer_set:
            columns.append("bidoffer_paid")

        arrays = self._allocate_data(self._index, columns)
        self._prices_arr = arrays["price"]
        self._values_arr = arrays["value"]
        self._notl_values_arr = arrays["notional_value"]
        self._cash_arr = arrays["cash"]
        self._fees_arr = arrays["fees"]
        self._all_flows_arr = arrays["flows"]
        self._recorded_flows = 0.0
        if self._bidoffer_set:
            self._bidoffers_paid_arr = arrays["bidoffer_paid"]

        self._prices = self._data["price"]
        self._values = self._data["value"]
        self._notl_values = self._data["notional_value"]
        self._cash = self._data["cash"]
        self._fees = self._data["fees"]
        self._all_flows = self._data["flows"]
        if self._bidoffer_set:
            self._bidoffers_paid = self._data["bidoffer_paid"]

        # setup children as well - use original universe here - don't want to
        # pollute with potential strategy children in funiverse
        if self.children is not None:
            [c.setup(universe, **kwargs) for c in self._childrenv]

        self._data_ready = True

    def setup_from_parent(self, **kwargs):
        """
        Setup a strategy from the parent. Used when dynamically creating
        child strategies.

        Args:
            * kwargs: additional arguments that will be passed to setup
                (potentially overriding those from the parent)
        """
        all_kwargs = self.parent._setup_kwargs.copy()
        all_kwargs.update(kwargs)
        self.setup(self.parent._original_data, **all_kwargs)
        if self.name not in self.parent._universe:
            self.parent._universe[self.name] = np.nan
            # A same-date cached slice does not include newly registered columns.
            self.parent._last_chk = None

    def get_data(self, key):
        """
        Returns additional data that was passed to the setup function via kwargs,
        for use in the algos. This allows algos to reference data sources "by name",
        where the binding of the data to the name happens at Backtest creation
        time rather than at Strategy definition time, allowing the same strategies
        to be run against different data sets more easily.
        """
        return self._setup_kwargs[key]

    @cy.locals(
        newpt=cy.bint,
        val=cy.double,
        ret=cy.double,
        coupons=cy.double,
        notl_val=cy.double,
        bidoffer_paid=cy.double,
        child_fees=cy.double,
    )
    def update(self, date, data=None, inow=None):
        """
        Update strategy. Updates prices, values, weight, etc.
        """
        if self._has_strat_children or "coupons" in self._setup_kwargs or "cost_long" in self._setup_kwargs or "cost_short" in self._setup_kwargs:
            if inow is None:
                if date == 0:
                    inow = 0
                else:
                    inow = self._index.get_loc(date)

            # Include child-specific inputs and paper portfolios that will update
            # on this date, before any calling strategy or sibling changes state.
            pending = [self]
            while pending:
                strategy = pending.pop()
                for child in strategy._childrenv:
                    if isinstance(child, StrategyBase):
                        pending.append(child)
                    elif isinstance(child, CouponPayingSecurity) and child._needupdate:
                        child._holding_cost_for_update(date, inow)
                        child._coupon_for_update(date, inow)
                if strategy._paper_trade and (strategy.now == 0 or strategy.now != date):
                    pending.append(strategy._paper)

        # resolve stale state
        self.root.stale = False

        # update helpers on date change
        # also set newpt flag
        newpt = False
        if self.now == 0:
            newpt = True
        elif date != self.now:
            self._net_flows = 0
            self._recorded_flows = 0.0
            self._last_price = self._price
            self._last_value = self._value
            self._last_notl_value = self._notl_value
            self._last_fee = 0.0
            newpt = True

        # update now
        self.now = date
        if inow is None:
            if self.now == 0:
                inow = 0
            else:
                inow = self._index.get_loc(date)

        # Let Algos change positions for the new date, e.g. apply a split,
        # before the children are valued at its prices.
        if newpt:
            self._on_new_date()

        # update children if any and calculate value
        val = self._capital  # default if no children
        notl_val = 0.0  # Capital doesn't count towards notional value

        bidoffer_paid = 0.0
        child_fees = 0.0
        coupons = 0
        if self.children:
            for c in self._childrenv:
                # Sweep up cash from the security nodes (from coupon payments, etc)
                if c._issec and newpt:
                    coupons += c._capital
                    c._capital = 0

                # avoid useless update call
                if c._issec and not c._needupdate:
                    continue

                c.update(date, data, inow)
                val += c.value
                # Strategies always have positive notional value
                notl_val += abs(c.notional_value)

                if self._bidoffer_set:
                    bidoffer_paid += c.bidoffer_paid

                # Fees charged to a child strategy are part of this strategy's costs too.
                if not c._issec:
                    child_fees += c._fees_arr[inow]

        self._capital += coupons
        val += coupons

        if self.root == self and (val < 0) and not self.bankrupt and not self.fixed_income and not is_zero(val):
            # Declare a bankruptcy
            self.bankrupt = True
            self.flatten()

        # Spread and commissions can offset without changing the portfolio value.
        if self._bidoffer_set:
            self._bidoffer_paid = bidoffer_paid
            self._bidoffers_paid_arr[inow] = bidoffer_paid

        # A flow can offset same-day P&L, leaving value and notional unchanged.
        if newpt or not is_zero(self._value - val) or not is_zero(self._notl_value - notl_val) or self._net_flows != self._recorded_flows:
            self._value = val
            self._values_arr[inow] = val

            self._notl_value = notl_val
            self._notl_values_arr[inow] = notl_val

            if self.fixed_income:
                # For notional weights, we compute additive return
                pnl = self._value - (self._last_value + self._net_flows)
                if not is_zero(self._last_notl_value):
                    ret = pnl / self._last_notl_value * PAR
                elif not is_zero(self._notl_value):
                    # This case happens when paying bid/offer or fees when building an initial position
                    ret = pnl / self._notl_value * PAR
                else:
                    if is_zero(pnl):
                        ret = 0
                    else:
                        raise ZeroDivisionError(
                            f"Could not update {self.name} on {self.now}. Last notional value "
                            f"was {self._last_notl_value} and pnl was {pnl}. Therefore, "
                            "we are dividing by zero to obtain the pnl "
                            "per unit notional for the period."
                        )

                self._price = self._last_price + ret
                self._prices_arr[inow] = self._price

            else:
                bottom = self._last_value + self._net_flows
                base_scale = max(abs(self._value), abs(self._net_flows))
                if not is_zero(self._last_value) and abs(self._last_value) > FLOW_BASE_RTOL * base_scale:
                    # Flows arrive after the date's prices have been marked, so take
                    # them out of the value rather than adding them to the base.
                    ret = (self._value - self._net_flows) / self._last_value - 1
                elif not is_zero(bottom):
                    ret = self._value / (self._last_value + self._net_flows) - 1
                else:
                    if is_zero(self._value):
                        ret = 0
                    elif self.parent == self and is_zero(self._capital) and is_zero(self._last_value) and is_zero(self._net_flows):
                        # Paper-trade root strategies can open their initial
                        # positions before their synthetic return series has a
                        # non-zero base. Treat that bootstrap step as a flat
                        # return and let the paper price drive performance.
                        ret = 0
                    else:
                        raise ZeroDivisionError(
                            f"Could not update {self.name} on {self.now}. Last value "
                            f"was {self._last_value} and net flows were {self._net_flows}. Current"
                            f"value is {self._value}. Therefore, "
                            "we are dividing by zero to obtain the return "
                            "for the period."
                        )

                self._price = self._last_price * (1 + ret)
                self._prices_arr[inow] = self._price

        # update children weights
        if self.children:
            for c in self._childrenv:
                # avoid useless update call
                if c._issec and not c._needupdate:
                    continue

                if self.fixed_income:
                    if not is_zero(notl_val):
                        c._weight = c.notional_value / notl_val
                    else:
                        c._weight = 0.0
                else:
                    if not is_zero(val):
                        c._weight = c.value / val
                    else:
                        c._weight = 0.0

        # if we have strategy children, we will need to update them in universe
        if self._has_strat_children:
            for c in self._strat_children:
                # Avoid general indexing overhead for ordinary float64 prices.
                # Qualify after each getter: hooks can change later columns.
                price = self.children[c].price
                universe = self._universe
                scalar = (
                    type(universe) is pd.DataFrame
                    and type(universe.index) is pd.DatetimeIndex
                    and type(universe.columns) is pd.Index
                    and type(date) is pd.Timestamp
                    and type(c) is str
                    and type(price) in (float, np.float64)
                    and universe.columns.is_unique
                    and c in universe.columns
                )
                if scalar:
                    dtype = universe[c].dtype
                    scalar = isinstance(dtype, np.dtype) and dtype == np.dtype("float64")
                if scalar:
                    universe.at[date, c] = price
                else:
                    universe.loc[date, c] = price
                # Copy-on-write can leave a same-date cached slice at the old price.
                self._last_chk = None

        # Cash should track the unallocated capital at the end of the day, so
        # we should update it every time we call "update".
        # Same for fees and flows
        self._cash_arr[inow] = self._capital
        self._fees_arr[inow] = self._last_fee + child_fees
        self._all_flows_arr[inow] = self._net_flows
        self._recorded_flows = self._net_flows

        # update paper trade if necessary
        if self._paper_trade:
            if newpt:
                # Paper portfolios have independent roots, including deeper
                # paper trees. Propagate only Backtest's explicit reference phase.
                bootstrap = getattr(self.root, "_in_bootstrap", False)
                self._paper._in_bootstrap = bootstrap
                try:
                    self._paper.update(date)
                    if not bootstrap and not self._paper.bankrupt:
                        self._paper.run()
                    self._paper.update(date)
                finally:
                    self._paper._in_bootstrap = False
            # update price
            self._price = self._paper.price
            self._prices_arr[inow] = self._price

    @cy.locals(amount=cy.double, update=cy.bint, flow=cy.bint, fees=cy.double)
    def adjust(self, amount, update=True, flow=True, fee=0.0):
        """
        Adjust capital - used to inject capital to a Strategy. This injection
        of capital will have no effect on the children.

        Args:
            * amount (float): Amount to adjust by. Must be finite when flow=True;
              otherwise ValueError is raised before accounting state changes.
            * update (bool): Force update?
            * flow (bool): Is this adjustment external capital, such as a monthly
              contribution? Flows are excluded from this strategy's and its
              ancestors' performance (price index). A non-flow (flow=False)
              does impact performance, for example a commission or dividend.

        Note:
            A flow made after the strategy has been valued at the current
            date's prices, as Algos do, is taken out of that date's value
            before the date's return is calculated. That return is measured on
            the previous value, and later returns on the value after the flow.

        """
        if flow and not math.isfinite(amount):
            raise ValueError("Capital flow amount must be finite")

        amount = _promote_narrow_float(amount)
        fee = _promote_narrow_float(fee)

        # adjust capital
        self._capital += amount
        self._last_fee += fee

        # if flow - increment net_flows - this will not affect
        # performance. Commissions and other fees are not flows since
        # they have a performance impact
        if flow:
            node = self
            while True:
                node._net_flows = _promote_narrow_float(node._net_flows) + amount
                if node.parent is node:
                    break
                node = node.parent

        if update:
            # indicates that data is now stale and must
            # be updated before access
            self.root.stale = True

    @cy.locals(amount=cy.double, update=cy.bint)
    def allocate(self, amount, child=None, update=True):
        """
        Allocate capital to Strategy. By default, capital is allocated
        recursively down the children, proportionally to the children's
        weights.  If a child is specified, capital will be allocated
        to that specific child.

        Allocation also have a side-effect. They will deduct the same amount
        from the parent's "account" to offset the allocation. If there is
        remaining capital after allocation, it will remain in Strategy.

        Args:
            * amount (float): Amount to allocate.
            * child (str): If specified, allocation will be directed to child
              only. Specified by name.
            * update (bool): Force update.

        """
        # allocate to child
        if child is not None:
            self._create_child_if_needed(child)

            # allocate to child
            self.children[child].allocate(amount)
        # allocate to self
        else:
            # adjust parent's capital
            # no need to update now - avoids repetition
            if self.parent == self:
                self.parent.adjust(-amount, update=False, flow=True)
            else:
                # do NOT set as flow - parent will be another strategy
                # and therefore should not incur flow
                self.parent.adjust(-amount, update=False, flow=False)

            # Internal allocation is a flow only for the receiving sleeve;
            # the ancestors' total values do not change.
            self.adjust(amount, update=False, flow=False)
            self._net_flows = _promote_narrow_float(self._net_flows) + _promote_narrow_float(amount)

            # push allocation down to children if any
            # use _weight to avoid triggering an update
            if self.children is not None:
                [c.allocate(_promote_narrow_float(amount) * c._weight, update=False) for c in self._childrenv]

            # mark as stale if update requested
            if update:
                self.root.stale = True

    @cy.locals(q=cy.double, update=cy.bint)
    def transact(self, q, child=None, update=True):
        """
        Transact a notional amount q in the Strategy. By default, it is allocated
        recursively down the children, proportionally to the children's
        weights. Recursive allocation only works for fixed income strategies.
        If a child is specified, notional will be allocated
        to that specific child.

        Args:
            * q (float): Notional quantity to allocate.
            * child (str): If specified, allocation will be directed to child
              only. Specified by name.
            * update (bool): Force update.

        """
        # allocate to child
        if child is not None:
            self._create_child_if_needed(child)

            # allocate to child
            self.children[child].transact(q)
        # allocate to self
        else:
            # push allocation down to children if any
            # use _weight to avoid triggering an update
            if self.children is not None:
                for c in self._childrenv:
                    amount = _promote_narrow_float(q) * c._weight
                    # A fixed income weight is a share of notional. Children whose
                    # notional is market value take that share as capital, as in rebalance.
                    if self.fixed_income and not c.fixed_income:
                        c.allocate(amount, update=False)
                    else:
                        c.transact(amount, update=False)

            # mark as stale if update requested
            if update:
                self.root.stale = True

    @cy.locals(
        delta=cy.double,
        weight=cy.double,
        base=cy.double,
        update=cy.bint,
        price=cy.double,
        multiplier=cy.double,
        unit_price=cy.double,
        shares=cy.double,
        whole=cy.double,
        held=cy.double,
        outlay=cy.double,
        target_value=cy.double,
    )
    def rebalance(self, weight, child, base=np.nan, update=True, *, _max_quantity=None):
        """
        Rebalance a child to a given weight.

        This is a helper method to simplify code logic. This method is used
        when we want to see the weight of a particular child to a set amount.
        It is similar to allocate, but it calculates the appropriate allocation
        based on the current weight. For fixed income strategies, it uses
        transact to rebalance based on notional value instead of capital.

        Args:
            * weight (float): The target weight. Usually between -1.0 and 1.0.
            * child (str): child to allocate to - specified by name.
            * base (float): If specified, this is the base amount all weight
              delta calculations will be based off of. This is useful when we
              determine a set of weights and want to rebalance each child
              given these new weights. However, as we iterate through each
              child and call this method, the base (which is by default the
              current value) will change. Therefore, we can set this base to
              the original value before the iteration to ensure the proper
              allocations are made.
            * update (bool): Force update?

        """
        if _max_quantity == 0.0:
            return

        # if weight is 0 - we want to close child
        if is_zero(weight):
            if child in self.children:
                if _max_quantity is not None:
                    return self.close(child, update=update, _max_quantity=_max_quantity)
                return self.close(child, update=update)
            else:
                return

        # if no base specified use self's value
        if np.isnan(base):
            if self.fixed_income:
                base = self.notional_value
            else:
                base = self.value

        # else make sure we have child
        self._create_child_if_needed(child)

        # allocate to child
        # figure out weight delta
        c = self.children[child]
        current_weight = c.weight

        if self.fixed_income:
            # In fixed income strategies, the provided "base" value can be used
            # to upscale/downscale the notional_value of the strategy, whereas
            # in normal strategies the total capital is fixed. Thus, when
            # rebalancing, we must take care to account for differences between
            # previous notional value and passed base value. Note that for
            # updating many weights in sequence, one must pass update=False so
            # that the existing weights and notional_value are not recalculated
            # before finishing.
            delta = weight * base - current_weight * self.notional_value
            if c.fixed_income:
                if _max_quantity is not None and abs(delta) > _max_quantity:
                    delta = math.copysign(_max_quantity, delta)
                c.transact(delta, update=update)
                return
        else:
            delta = weight - current_weight
            delta *= base

        if c._issec and c.integer_positions and base != 0 and abs(delta) >= TOL:
            if c._needupdate or c.now != self.now:
                c.update(self.now)
            price = float(c._price)
            multiplier = float(c.multiplier)
            unit_price = price * multiplier
            shares = delta / unit_price if unit_price != 0 else np.nan
            if math.isfinite(shares) and shares != (whole := float(round(shares))):
                outlay = whole * price * multiplier
                held = current_weight * (self.notional_value if self.fixed_income else base)
                if abs(outlay - delta) <= ALLOCATE_RTOL * max(abs(weight * base), abs(held)):
                    # An amount near a whole share can still be an intentional fractional target.
                    # Use the marked holding to check the target when the rebalance uses its base.
                    target_value = held + outlay
                    if not self.fixed_income and base == self._value and current_weight == c._value / base:
                        target_value = (float(c._position) + whole) * price * multiplier
                    if target_value / base == weight:
                        delta = outlay

        if _max_quantity is None:
            c.allocate(delta, update=update)
        else:
            c.allocate(delta, update=update, _max_quantity=_max_quantity)

    @cy.locals(update=cy.bint)
    def close(self, child, update=True, *, _max_quantity=None):
        """
        Close a child position - alias for rebalance(0, child). This will also
        flatten (close out all) the child's children.

        Args:
            * child (str): Child, specified by name.
        """
        c = self.children[child]
        # flatten if children not None
        if c.children is not None and len(c.children) != 0:
            c.flatten()

        if _max_quantity is not None and c._issec:
            if _max_quantity == 0.0:
                return
            if abs(c.position) > _max_quantity:
                if not np.isnan(c.value):
                    c.transact(math.copysign(_max_quantity, -c.position), update=update)
                return

        if self.fixed_income:
            if c._issec and c.position != 0.0:
                c.transact(-c.position, update=update)
        else:
            # A zero price can hide a live security position behind zero value.
            if c._issec and c.value == 0.0 and c.position != 0.0:
                c.transact(-c.position, update=update)
            elif c.value != 0.0 and not np.isnan(c.value):
                c.allocate(-c.value, update=update)

    def flatten(self):
        """
        Close all child positions.
        """
        # go right to base alloc
        if self.fixed_income:
            for c in self._childrenv:
                if c._issec:
                    if c.position != 0.0:
                        c.transact(-c.position, update=False)
                else:
                    c.flatten()
        else:
            for c in self._childrenv:
                custom_value = getattr_static(type(c), "value") is not Node.value
                if not c._issec:
                    if c.children:
                        c.flatten()
                    # Ordinary descendants now hold only cash. Reading value
                    # here would refresh the entire root for every sibling.
                    value = c.value if c.fixed_income or custom_value else c._capital
                    if value != 0.0:
                        c.allocate(-value, update=False)
                else:
                    if (c.position != 0.0 or c._value != 0.0) and (c._needupdate or c.now != self.now):
                        c.update(self.now)
                    value = c.value if custom_value else c._value
                    # A zero price can hide a live position behind zero value.
                    if value == 0.0 and c.position != 0.0:
                        c.transact(-c.position, update=False)
                    elif value != 0.0:
                        c.allocate(-value, update=False)
                # Cash transfers must not reopen flattened descendants through
                # the weights cached before their positions were closed.
                c._weight = 0.0

        self.root.stale = True

    def run(self):
        """
        This is the main logic method. Override this method to provide some
        algorithm to execute on each date change. This method is called by
        backtester.
        """

    def _on_new_date(self):
        """
        Called by update on each new date, before the children are valued.
        """

    def set_commissions(self, fn):
        """
        Set commission (transaction fee) function.

        Call this on the root strategy to update every live and paper
        portfolio. Calling it on a child does not update copies of that
        child in its ancestors' paper portfolios.

        Args:
            fn (fn(quantity, price)): Function used to determine commission
                amount. ``quantity`` is signed: it is negative when selling or
                shorting, so use ``abs(quantity)`` for per-share fees. The function
                is also called with trial quantities while the allocation is being
                solved (for example when ``integer_positions=True``), not only with
                executed trades, so it should be free of side effects.

        """
        self.commission_fn = fn

        if self._paper_trade and hasattr(self, "_paper"):
            # The live strategy's override has already configured this callable.
            StrategyBase.set_commissions(self._paper, fn)

        for c in self._childrenv:
            if isinstance(c, StrategyBase):
                c.set_commissions(fn)
        for c in self._lazy_children.values():
            if isinstance(c, StrategyBase):
                c.set_commissions(fn)

    def get_transactions(self):
        """
        Helper function that returns the transactions in the following format:

            Date, Security | quantity, price

        The result is a MultiIndex DataFrame.

        Quantities are net traded quantities per bar, not individual executions.
        Position changes from CorporateActions splits are not trades.
        Prices include per-unit bid/offer adjustments, excluding commissions,
        aggregated across securities sharing a name.
        """
        # get prices for each security in the strategy & create unstacked
        # series
        prc = _transaction_frame({x.name: x.prices for x in self.securities}).unstack()

        # Keep position reads after all prices: history getters may refresh state.
        positions = _transaction_frame(_aggregate_security_series(self.securities, attrgetter("positions")))
        if len(positions.columns) == 0:
            securities = self._universe.columns
            if isinstance(securities, pd.CategoricalIndex):
                # Unused market categories must not become groups in a transaction report.
                securities = securities.categories
            index = pd.MultiIndex.from_arrays(
                [self._universe.index[:0], securities[:0].to_flat_index()],
                names=["Date", "Security"],
            )
            return pd.DataFrame(index=index, columns=["price", "quantity"], dtype=float)
        # trades are diff
        trades = positions.diff()
        # must adjust first row
        trades.iloc[0] = positions.iloc[0]
        # A split changes a position without a trade. Take splits out of each security's own
        # changes before summing a name, so that a split-only bar is exactly zero.
        for name in {x.name for x in self.securities if getattr(x, "_split_quantities", None)}:
            trades[name] = sum(_security_trades(x) for x in self.securities if x.name == name)
        # now convert to unstacked series, dropping nans along the way
        trades = trades[trades != 0].unstack().dropna()

        # Adjust prices for bid/offer paid if needed
        if self._bidoffer_set:
            adjustments = {}
            for x in self.securities:
                paid = x.bidoffers_paid
                # Costs are in currency units; normalize before summing same-name securities.
                # A zero multiplier records no currency cost and retains its unadjusted price.
                if x.multiplier != 0:
                    paid = paid / x.multiplier
                if x.name in adjustments:
                    adjustments[x.name] = adjustments[x.name].add(paid, fill_value=0)
                else:
                    adjustments[x.name] = paid.copy()
            bidoffer = _transaction_frame(adjustments).unstack()
            prc += bidoffer / trades

        res = pd.DataFrame({"price": prc, "quantity": trades}).dropna(subset=["quantity"])

        # set names
        res.index.names = ["Security", "Date"]

        # swap levels so that we have (date, security) as index and sort
        res = res.swaplevel().sort_index()

        return res

    @cy.locals(q=cy.double, p=cy.double)
    def _dflt_comm_fn(self, q, p):
        return 0.0

    def _create_child_if_needed(self, child):
        if child not in self.children:
            template = self._lazy_children.get(child)
            if isinstance(template, StrategyBase):
                self._activate_lazy_strategy(child, template)
                return

            # Look up name in lazy children, or create a default security
            c = self._lazy_children.pop(child, Security(child))
            c.lazy_add = False

            # add child to tree
            self._add_children([c], dc=False)
            c.setup(self._universe, **self._setup_kwargs)
            # update to bring up to speed
            c.update(self.now)

    def _activate_lazy_strategy(self, child, c):
        # Setup and the first paper update can mutate the subtree before failing.
        commission_fn = self.commission_fn
        child_commission = c.commission_fn
        memo = {id(commission_fn): commission_fn}
        if getattr(child_commission, "__self__", None) is not c:
            memo[id(child_commission)] = child_commission
        backup = deepcopy(c, memo)
        del self._lazy_children[child]
        c.lazy_add = False
        c._weight = 0.0
        universe = self._universe
        prior_quote = universe[child].copy() if child in universe else None
        stale = self.root.stale
        try:
            self._add_children([c], dc=False)
            if getattr(commission_fn, "__func__", None) is not StrategyBase._dflt_comm_fn and getattr(c.commission_fn, "__func__", None) is StrategyBase._dflt_comm_fn:
                c.set_commissions(commission_fn)
            c.setup_from_parent()
            c.update(self.now)
            if self.now in universe.index:
                universe.at[self.now, child] = c.price
        except Exception:
            if self.children.get(child) is c:
                del self.children[child]
                self._childrenv.remove(c)
                self._strat_children.remove(child)
                self._has_strat_children = bool(self._strat_children)
            if prior_quote is not None:
                universe[child] = prior_quote
            elif child in universe:
                del universe[child]
            self._lazy_children[child] = backup
            raise
        finally:
            self._last_chk = None
            # A child-only update must not clear pending parent trades.
            self.root.stale = stale or self.root.stale


class SecurityBase(Node):
    """
    Security Node. Used to define a security within a tree.
    A Security's has no children. It simply models an asset that can be bought
    or sold.

    Args:
        * name (str): Security name
        * multiplier (float): security multiplier - typically used for
          derivatives or to trade in lots. The quantity of the Security will
          always be multiplied by this to determine the underlying amount.
        * lazy_add (bool): Flag to control whether instrument should be added
          to strategy children lazily, i.e. only when there is a transaction
          on the instrument. This improves performance of strategies which
          transact on a sparse set of children.

    Attributes:
        * name (str): Security name
        * parent (Security): Security parent
        * root (Security): Root node of the tree (topmost node)
        * now (datetime): Used when backtesting to store current date
        * stale (bool): Flag used to determine if Security is stale and need
          updating
        * prices (TimeSeries): Security prices.
        * price (float): last price
        * outlays (TimeSeries): Series of outlays. Positive outlays mean
          capital was allocated to security and security consumed that
          amount.  Negative outlays are the opposite. This can be useful for
          calculating turnover at the strategy level.
        * value (float): last value - basically position * price * multiplier
        * weight (float): weight in parent
        * full_name (str): Name including parents' names
        * members (list): Current Security + strategy's children
        * position (float): Current position (quantity).
        * bidoffer (float): Current bid/offer spread
        * bidoffers (TimeSeries): Series of bid/offer spreads
        * bidoffer_paid (TimeSeries): Series of bid/offer paid on transactions
    """

    _last_pos = cy.declare(cy.double)
    _position = cy.declare(cy.double)
    multiplier = cy.declare(cy.double)
    _prices_set = cy.declare(cy.bint)
    _needupdate = cy.declare(cy.bint)
    _outlay = cy.declare(cy.double)
    _bidoffer = cy.declare(cy.double)
    _extra_data_columns = ()

    @cy.locals(multiplier=cy.double)
    def __init__(self, name, multiplier=1, lazy_add=False):
        Node.__init__(self, name, parent=None, children=None)
        self._value = 0
        self._price = 0
        self._weight = 0
        self._position = 0
        self.multiplier = multiplier
        self.lazy_add = lazy_add

        # opt
        self._last_pos = 0
        self._issec = True
        self._needupdate = True
        self._outlay = 0
        self._bidoffer = 0

    @property
    def price(self):
        """
        Current price.
        """
        # if accessing and stale - update first
        if self._needupdate or self.now != self.parent.now:
            self.update(self.root.now)
        return self._price

    @property
    def prices(self):
        """
        TimeSeries of prices.
        """
        # if accessing and stale - update first
        if self._needupdate or self.now != self.parent.now:
            self.update(self.root.now)
        return self._prices.loc[: self.now]

    @property
    def values(self):
        """
        TimeSeries of values.
        """
        # if accessing and stale - update first
        if self._needupdate or self.now != self.parent.now:
            self.update(self.root.now)
        if self.root.stale:
            self.root.update(self.root.now, None)
        return self._values.loc[: self.now]

    @property
    def notional_values(self):
        """
        TimeSeries of notional values.
        """
        # if accessing and stale - update first
        if self._needupdate or self.now != self.parent.now:
            self.update(self.root.now)
        if self.root.stale:
            self.root.update(self.root.now, None)
        return self._notl_values.loc[: self.now]

    @property
    def position(self):
        """
        Current position
        """
        # no stale check needed
        return self._position

    @property
    def positions(self):
        """
        TimeSeries of positions.
        """
        # if accessing and stale - update first
        if self._needupdate or self.now != self.parent.now:
            self.update(self.root.now)
        if self.root.stale:
            self.root.update(self.root.now, None)
        return self._positions.loc[: self.now]

    @property
    def outlays(self):
        """
        TimeSeries of outlays. Positive outlays (buys) mean this security
        received and consumed capital (capital was allocated to it). Negative
        outlays are the opposite (the security close/sold, and returned capital
        to parent).
        """
        # if accessing and stale - update first
        if self._needupdate or self.now != self.parent.now:
            self.update(self.root.now)
        if self.root.stale:
            self.root.update(self.root.now, None)
        return self._outlays.loc[: self.now]

    @property
    def bidoffer(self):
        """
        Current bid/offer spread.
        """
        # if accessing and stale - update first
        if self._needupdate or self.now != self.parent.now:
            self.update(self.root.now)
        return self._bidoffer

    @property
    def bidoffers(self):
        """
        TimeSeries of bid/offer spread
        """
        if self._bidoffer_set:
            # if accessing and stale - update first
            if self._needupdate or self.now != self.parent.now:
                self.update(self.root.now)
            return self._bidoffers.loc[: self.now]
        else:
            raise RuntimeError('Bid/offer accounting not turned on: "bidoffer" argument not provided during setup')

    @property
    def bidoffer_paid(self):
        """
        TimeSeries of bid/offer spread paid on transactions in the current step
        """
        # if accessing and stale - update first
        if self._needupdate or self.now != self.parent.now:
            self.update(self.root.now)
        return self._bidoffer_paid

    @property
    def bidoffers_paid(self):
        """
        TimeSeries of bid/offer spread paid on transactions in the current step
        """
        if self._bidoffer_set:
            # if accessing and stale - update first
            if self._needupdate or self.now != self.parent.now:
                self.update(self.root.now)
            if self.root.stale:
                self.root.update(self.root.now, None)
            return self._bidoffers_paid.loc[: self.now]
        else:
            raise RuntimeError('Bid/offer accounting not turned on: "bidoffer" argument not provided during setup')

    def setup(self, universe, **kwargs):
        """
        Setup Security with universe. Speeds up future runs.

        Args:
            * universe (DataFrame): DataFrame of prices with security's name as
              one of the columns.
            * bidoffer (DataFrame or dict): Optional bid/offer spreads. A
              DataFrame must have the same index as universe; securities absent
              from its columns use zero configured spread. Pass an empty dict
              to enable bid/offer tracking without supplying spreads. Custom
              execution prices can still produce recorded bid/offer costs.
            * kwargs (dict): Dictionary of additional information needed by
              the strategy. In particular, often takes the form of a DataFrame
              of security level information (i.e. signals, risk, etc).
        """
        # if we already have all the prices, we will store them to speed up
        # future updates
        try:
            prices = universe[self.name]
        except KeyError:
            prices = None

        # Store index for date lookups
        self._index = universe.index
        # Position changes from splits by date, which are not trades (see CorporateActions)
        self._split_quantities = {}

        columns = ["value", "position", "notional_value", "outlay"]
        if prices is not None:
            self._prices_arr = np.array(prices, copy=True)
            if self._prices_arr.dtype.kind == "O" and prices.dtype.kind in "iuf":
                # Older pandas leaves nullable numbers as objects. Normalize missing
                # entries for scalar validation without coercing the finite prices.
                self._prices_arr[pd.isna(self._prices_arr)] = np.nan
            self._prices_set = True
        else:
            self._prices_set = False
            columns.insert(0, "price")

        # save bidoffer, if provided
        self._bidoffer_set = "bidoffer" in kwargs
        self._bidoffer_paid = 0
        if self._bidoffer_set:
            all_bidoffers = kwargs["bidoffer"]
            try:
                bidoffers = all_bidoffers[self.name]
            except KeyError:
                bidoffers = None

            if bidoffers is not None:
                if bidoffers.index.equals(universe.index):
                    self._bidoffers_arr = np.array(bidoffers, copy=True)
                else:
                    raise ValueError("Index of bidoffer must match universe data")
            else:
                columns.append("bidoffer")

            columns.append("bidoffer_paid")

        columns.extend(self._extra_data_columns)
        arrays = self._allocate_data(self._index, columns)
        self._values_arr = arrays["value"]
        self._positions_arr = arrays["position"]
        self._notl_values_arr = arrays["notional_value"]
        self._outlays_arr = arrays["outlay"]
        if not self._prices_set:
            self._prices_arr = arrays["price"]
            for column in ["price", "value", "position", "notional_value"]:
                arrays[column].fill(np.nan)
        if self._bidoffer_set:
            if "bidoffer" in arrays:
                self._bidoffers_arr = arrays["bidoffer"]
            self._bidoffers_paid_arr = arrays["bidoffer_paid"]

        self._prices = pd.Series(self._prices_arr, index=self._index, name=self.name, copy=False) if self._prices_set else self._data["price"]
        self._values = self._data["value"]
        self._positions = self._data["position"]
        self._notl_values = self._data["notional_value"]
        self._outlays = self._data["outlay"]
        if self._bidoffer_set:
            self._bidoffers = self._data["bidoffer"] if "bidoffer" in arrays else pd.Series(self._bidoffers_arr, index=self._index, name=self.name, copy=False)
            self._bidoffers_paid = self._data["bidoffer_paid"]

        self._data_ready = True

    @cy.locals(prc=cy.double, value=cy.double)
    def update(self, date, data=None, inow=None):
        """
        Update security with a given date and optionally, some data.
        This will update price, value, weight, etc.

        Prospective prices and values are validated before changing current
        state or history. Missing prices remain valid for zero positions.
        """
        # filter for internal calls when position has not changed - nothing to
        # do. Internal calls (stale root calls) have None data. Also want to
        # make sure date has not changed, because then we do indeed want to
        # update.
        if date == self.now and self._last_pos == self._position:
            return

        if inow is None:
            if date == 0:
                inow = 0
            else:
                inow = self._index.get_loc(date)

        prc = self._price

        # date change - select the prospective price
        if date != self.now:
            if self._prices_set:
                prc = self._prices_arr[inow]
            elif data is not None:
                prc = data[self.name]

        # Validate before exposing the prospective observation or derived value.
        if math.isinf(prc):
            raise ValueError(f"Price is infinite for security {self.name} on {date}. Cannot update node value.")
        if math.isnan(prc):
            if is_zero(self._position):
                value = 0.0
            else:
                raise ValueError(f"Position is open (non-zero: {self._position}) and latest price is NaN for security {self.name} on {date}. Cannot update node value.")
        else:
            # Float arithmetic reaches validation regardless of NumPy error settings.
            value = float(self._position) * float(prc) * float(self.multiplier)
            if not math.isfinite(value):
                raise ValueError(f"Price {prc} produces a non-finite value for security {self.name} on {date}. Cannot update node value.")

        # date change - update price
        if date != self.now:
            # update now
            self.now = date

            self._price = prc
            # traditional data update
            if not self._prices_set and data is not None:
                self._prices_arr[inow] = prc

            # update bid/offer
            if self._bidoffer_set:
                self._bidoffer = self._bidoffers_arr[inow]
                self._bidoffer_paid = 0.0

        self._positions_arr[inow] = self._position
        self._last_pos = self._position
        self._value = value

        self._notl_value = self._value

        self._values_arr[inow] = self._value
        self._notl_values_arr[inow] = self._notl_value

        # Parents skip idle securities, so stay active until this step's bid/offer
        # paid has been reset. Later updates of the step must still include it.
        if is_zero(self._weight) and is_zero(self._position) and self._bidoffer_paid == 0.0:
            self._needupdate = False

        # save outlay to outlays
        if self._outlay != 0:
            self._outlays_arr[inow] += self._outlay
            # reset outlay back to 0
            self._outlay = 0

        if self._bidoffer_set:
            self._bidoffers_paid_arr[inow] = self._bidoffer_paid

    @cy.locals(amount=cy.double, update=cy.bint, q=cy.double, outlay=cy.double, i=cy.int)
    def allocate(self, amount, update=True, *, _max_quantity=None):
        """
        This allocates capital to the Security. This is the method used to
        buy/sell the security.

        A given amount of shares will be determined on the current price, a
        commission will be calculated based on the parent's commission fn, and
        any remaining capital will be passed back up  to parent as an
        adjustment.

        Args:
            * amount (float): Amount of adjustment.
            * update (bool): Force update?

        Note:
            When price times multiplier is nonzero, a positive allocation is
            left unfilled if cost adjustment would produce a trade in the
            opposite direction. An affordable trade may still exist. The
            quantity search is not retried.

            Fractional quantities use up the whole amount, unless the commission
            jumps there, for example because it is rounded to cents. The outlay
            then stays below amount by less than the jump.

        """

        # will need to update if this has been idle for a while...
        # update if needupdate or if now is stale
        # fetch parent's now since our now is stale
        if self._needupdate or self.now != self.parent.now:
            self.update(self.parent.now)

        amount = _promote_narrow_float(amount)

        # Ignore zero adjustments. StrategyBase.close handles a live position
        # whose price and value are zero by transacting its exact quantity.
        if is_zero(amount):
            return

        if self.parent is self or self.parent is None:
            raise RuntimeError("Cannot allocate capital to a parentless security")

        if is_zero(self._price) or np.isnan(self._price):
            raise ValueError(f"Cannot allocate capital to {self.name} because price is {self._price} as of {self.parent.now}")

        unit_price = _promote_narrow_float(self._price) * _promote_narrow_float(self.multiplier)

        # buy/sell
        # determine quantity - must also factor in commission
        closing = is_zero(amount + self._value)
        if closing:
            q = -self._position
        else:
            q = amount / unit_price
            if self.integer_positions:
                # Use the holding's value sign to mirror positive-price rounding.
                round_down = (self._position > 0) if unit_price > 0 else (self._position < 0)
                round_down = round_down or (is_zero(self._position) and (amount > 0))
                if unit_price < 0:
                    round_down = not round_down
                if round_down:
                    # reduce magnitude when increasing outlay or reducing long exposure
                    q = math.floor(q)
                else:
                    # mirror rounding for short exposure or negative unit_price
                    q = math.ceil(q)

        # if q is 0 nothing to do
        if is_zero(q) or np.isnan(q):
            return

        if _max_quantity is not None and abs(q) >= _max_quantity:
            # Stop sizing at the cap if more units would be needed to raise the requested cash.
            capped_q = math.copysign(_max_quantity, q)
            if closing:
                self.transact(capped_q, update, False)
                return
            capped_outlay = self.outlay(capped_q)[0]
            if amount < 0 and capped_outlay >= amount:
                if capped_outlay < 0:
                    self.transact(capped_q, update, False)
                return
            if amount > 0 and capped_outlay <= amount:
                self.transact(capped_q, update, False)
                return

        # A whole-share estimate can equal the holding even on a partial allocation.
        # Only the marked-value close bypasses sizing for whole shares. Fractional
        # sizing also recognizes an exactly offsetting quantity.
        #
        # - In the event of a positive amount, this indicates the maximum
        # amount a given security can use up for a purchase. Therefore, if
        # commissions push us above this amount, we cannot buy `q`, and must
        # decrease its value
        #
        # - In the event of a negative amount, we want to 'raise' at least the
        # amount indicated, no less. Therefore, if we have commission, we must
        # sell additional units to fund this requirement. As such, q must once
        # again decrease.
        #
        partial_close = not closing and self.integer_positions and q == -self._position
        if q != -self._position or partial_close:
            full_outlay, _, _, _ = self.outlay(q)
            # Step in the direction that increases full_outlay (sign of unit_price).
            step = 1 if unit_price > 0 else -1

            # if full outlay > amount, we must decrease the magnitude of `q`
            # this can potentially lead to an infinite loop if the commission
            # per share > price per share. However, we cannot really detect
            # that in advance since the function can be non-linear (say a fn
            # like max(1, abs(q) * 0.01). Nevertheless, we want to avoid these
            # situations.
            # cap the maximum number of iterations to 1e4 and raise exception
            # if we get there
            # if integer positions then we know we are stuck if q doesn't change

            # if integer positions is false then we want full_outlay == amount
            # if integer positions is true then we want to be at the q where
            #   if we changed q by one more step in the outlay-increasing direction
            #   then we wouldn't have enough cash
            i = 0
            last_q = q
            last_amount_short = full_outlay - amount
            # Fractional quantities need a tolerance above an ulp of amount (see
            # ALLOCATE_RTOL). Integer positions keep TOL: their search ends through the
            # rounding logic below, and a wider tolerance could accept an outlay an ulp
            # above amount there.
            rtol = TOL if self.integer_positions else ALLOCATE_RTOL
            # Quantities already tried: the furthest one that fits in amount and the
            # nearest one that does not. A commission that jumps, at a size threshold
            # or because it is rounded, can send the search back and forth across the
            # jump, and these two bound the answer when it does.
            fits = None
            too_much = None
            if full_outlay <= amount:
                fits = q
            else:
                too_much = q
            while q != 0:
                # At small prices several shares can fit inside isclose's tolerance.
                # For a partial close, use an exact match or the next-share test below.
                budget_met = full_outlay == amount if partial_close else np.isclose(full_outlay, amount, rtol=rtol)
                if budget_met:
                    break
                dq_wout_considering_tx_costs = (full_outlay - amount) / unit_price
                q = q - dq_wout_considering_tx_costs

                if self.integer_positions:
                    q = math.floor(q) if unit_price > 0 else math.ceil(q)

                full_outlay, _, _, _ = self.outlay(q)

                # if our outlay is below amount and we have integer positions
                # then we know that the correct quantity is the one where
                # the outlay of q + step > amount. i.e. if we moved one more
                # unit in the spending direction then we wouldn't have enough cash
                if self.integer_positions:
                    full_outlay_of_1_more, _, _, _ = self.outlay(q + step)

                    if full_outlay < amount:
                        if full_outlay_of_1_more > amount:
                            break

                        # The root-search step can skip an affordable integer
                        # quantity when commissions are non-linear. Move back
                        # one share so the search keeps the closest affordable
                        # outlay instead of treating the larger gap as an error.
                        q += step
                        full_outlay = full_outlay_of_1_more

                # if not integer positions then we should keep going until
                # full_outlay == amount or is close enough. No quantity gets there
                # if the commission jumps past amount; the last one before the jump
                # is the answer then.

                i = i + 1
                if i > 1e4:
                    raise RuntimeError(
                        "Potentially infinite loop detected. This occurred "
                        "while trying to reduce the amount of shares purchased"
                        " to respect the outlay <= amount rule. This is most "
                        "likely due to a commission function that outputs a "
                        "commission that is greater than the amount of cash "
                        "a short sale can raise."
                    )

                narrowed = False
                if full_outlay <= amount:
                    if fits is None or (q - fits) * step > 0:
                        fits = q
                        narrowed = True
                elif too_much is None or (too_much - q) * step > 0:
                    too_much = q
                    narrowed = True

                # Stalled: the same quantity again, a result further from amount
                # than the last one, or a step that told us nothing new. A fractional
                # step outside the two bounds is fine as long as it gets closer.
                stalled = last_q == q or np.abs(full_outlay - amount) > np.abs(last_amount_short)
                if not stalled and not narrowed and fits is not None and too_much is not None:
                    stalled = self.integer_positions or np.abs(full_outlay - amount) == np.abs(last_amount_short)
                if stalled and fits is None and too_much is not None:
                    # Nothing tried so far fits. Step away from the jump, twice as
                    # far each time, until a quantity does. A purchase stops at no
                    # shares; a sale may go as far as it needs to raise amount.
                    reach = 1
                    while fits is None and reach <= ALLOCATE_MAX_REACH:
                        trial = too_much - step * reach
                        if amount > 0 and trial * step <= 0:
                            trial = 0
                        trial_outlay = 0.0 if trial == 0 else self.outlay(trial)[0]
                        if trial_outlay <= amount:
                            fits = trial
                        else:
                            too_much = trial
                            reach *= 2
                if stalled and fits is not None and too_much is not None:
                    # Halve the gap until the two are neighbours: the answer is the
                    # quantity that fits while one more share does not. Fractional
                    # quantities are neighbours if there is no float between them.
                    while (too_much - fits) * step > (1 if self.integer_positions else 0):
                        if self.integer_positions:
                            trial = fits + step * (((too_much - fits) * step) // 2)
                        else:
                            trial = fits + (too_much - fits) / 2
                        if float(trial) == float(fits) or float(trial) == float(too_much):
                            if not self.integer_positions:
                                break
                            raise RuntimeError("Whole-share allocation search cannot narrow further at floating-point precision")
                        if self.outlay(trial)[0] <= amount:
                            fits = trial
                        else:
                            too_much = trial
                    q = fits
                    break

                if self.integer_positions and last_q == q:
                    raise RuntimeError(
                        "Newton Method like root search for quantity is stuck!"
                        " q did not change in iterations so it is probably a bug"
                        " but we are not entirely sure it is wrong! Consider "
                        " changing to warning."
                    )
                last_q = q

                if np.abs(full_outlay - amount) > np.abs(last_amount_short):
                    raise RuntimeError(
                        "The difference between what we have raised with q and"
                        " the amount we are trying to raise has gotten bigger since"
                        " last iteration! full_outlay should always be approaching"
                        " amount! There may be a case where the commission fn is"
                        " not smooth"
                    )
                last_amount_short = full_outlay - amount

        # Reject an opposite-direction result instead of trading the wrong way to fund costs.
        # Retrying would require assumptions about arbitrary commission functions.
        if amount > 0 and q * unit_price < 0:
            return

        if _max_quantity is not None and abs(q) > _max_quantity:
            q = math.copysign(_max_quantity, q)
            capped_outlay = self.outlay(q)[0]
            if (amount < 0 and capped_outlay >= 0) or (amount > 0 and capped_outlay > amount):
                return

        self.transact(q, update, False)

    @cy.locals(
        q=cy.double,
        update=cy.bint,
        update_self=cy.bint,
        full_outlay=cy.double,
        outlay=cy.double,
        fee=cy.double,
        bidoffer=cy.double,
    )
    def transact(self, q, update=True, update_self=True, price=None):
        """
        This transacts the Security. This is the method used to
        buy/sell the security for a given quantity.

        The amount of shares is explicitly provided, a
        commission will be calculated based on the parent's commission fn, and
        any remaining capital will be passed back up  to parent as an
        adjustment. Derived outlay and cost components must be finite; invalid
        results are rejected before trade state changes.

        Args:
            * amount (float): Amount of adjustment.
            * update (bool): Force update on parent due to transaction proceeds
            * update_self (bool): Check for update on self
            * price (float): Optional price if the transaction happens at a bespoke level
        """
        # will need to update if this has been idle for a while...
        # update if needupdate or if now is stale
        # fetch parent's now since our now is stale
        if update_self and (self._needupdate or self.now != self.parent.now):
            self.update(self.parent.now)

        # if q is 0 nothing to do
        if is_zero(q) or np.isnan(q):
            return

        if price is not None:
            _require_custom_fill_tracking(self._bidoffer_set)

        # A rejected trade must not expose a partial position or accounting update.
        full_outlay, outlay, fee, bidoffer = self.outlay(q, p=price)
        if not (math.isfinite(full_outlay) and math.isfinite(outlay) and math.isfinite(fee) and math.isfinite(bidoffer)):
            raise ValueError("Transaction outlay and costs must be finite")

        # this security will need an update, even if pos is 0 (for example if
        # we close the positions, value and pos is 0, but still need to do that
        # last update)
        self._needupdate = True

        # Offsetting trades can restore the previous position while leaving a spread
        # to record. Invalidate the same-bar update cache until the next valuation.
        self._last_pos = math.nan
        self._position = _promote_narrow_float(self._position)

        # adjust position & value
        self._position += _promote_narrow_float(q)

        # store outlay for future reference
        self._outlay += outlay
        self._bidoffer_paid += bidoffer

        # call parent
        self.parent.adjust(-full_outlay, update=update, flow=False, fee=fee)

    @cy.locals(q=cy.double, p=cy.double)
    def commission(self, q, p):
        """
        Calculates the commission (transaction fee) based on quantity and
        price.  Uses the parent's commission_fn.

        Args:
            * q (float): quantity
            * p (float): price

        """
        return self.parent.commission_fn(q, p)

    @cy.locals(q=cy.double)
    def outlay(self, q, p=None):
        """
        Determines the complete cash outlay (including commission) necessary
        given a quantity q.

        Returns ``(full_outlay, outlay, fee, bidoffer)`` in monetary units.
        ``outlay`` includes the bid-offer cost or signed custom-price adjustment;
        ``fee`` is the commission, and ``full_outlay`` is ``outlay + fee``.
        ``bidoffer`` is the bid-offer or custom-price component included in ``outlay``.

        Args:
            * q (float): quantity
            * p (float): price override
        """
        if p is None:
            fee = self.commission(q, self._price * self.multiplier)
            q = _promote_narrow_float(q)
            bidoffer = abs(q) * 0.5 * _promote_narrow_float(self._bidoffer) * _promote_narrow_float(self.multiplier)
        else:
            # price override provided: custom transaction
            fee = self.commission(q, _custom_fill_commission_price(p, self.multiplier))
            q = _promote_narrow_float(q)
            bidoffer = q * (_promote_narrow_float(p) - _promote_narrow_float(self._price)) * _promote_narrow_float(self.multiplier)

        outlay = q * _promote_narrow_float(self._price) * _promote_narrow_float(self.multiplier) + bidoffer

        # Keep the callback result intact, but charge it without rounding the sum.
        return outlay + _promote_narrow_float(fee), outlay, fee, bidoffer

    def run(self):
        """
        Does nothing - securities have nothing to do on run.
        """


class Security(SecurityBase):
    """
    A standard security with no special features, and where notional value
    is measured based on market value (notional times price).
    It exists to be able to identify standard securities from nonstandard
    ones via isinstance, i.e. isinstance( sec, Security ) would only return
    True for a vanilla security, whereas SecurityBase would return True for
    all securities.
    """


class FixedIncomeSecurity(SecurityBase):
    """
    A Fixed Income Security is a security where notional value is
    measured only based on the quantity (par value) of the security.
    Only relevant when using :class:`FixedIncomeStrategy <bt.core.FixedIncomeStrategy>`.
    """

    @cy.locals(multiplier=cy.double)
    def __init__(self, name, multiplier=1, lazy_add=False):
        super().__init__(name, multiplier, lazy_add)
        self._fixed_income = True

    @cy.locals(coupon=cy.double)
    def update(self, date, data=None, inow=None):
        """
        Update security with a given date and optionally, some data.
        This will update price, value, weight, etc.
        """

        if inow is None:
            if date == 0:
                inow = 0
            else:
                inow = self._index.get_loc(date)

        super().update(date, data, inow)

        if self.fixed_income:
            # Quantity-notional mode overrides SecurityBase's market-value notional.
            self._notl_value = _promote_narrow_float(self._position)
            self._notl_values_arr[inow] = self._notl_value


class CouponPayingSecurity(FixedIncomeSecurity):
    """
    CouponPayingSecurity expands on SecurityBase to handle securities which
    pay (possibly irregular) coupons (or other forms of cash disbursement).
    More generally, this can include instruments with any sort of carry,
    including (potentially asymmetric) holding costs.

    Args:
        * name (str): Security name
        * multiplier (float): security multiplier - typically used for
          derivatives.
        * fixed_income (bool): Flag to control whether notional_value is based
          only on quantity, or on market value (like an equity).
          Defaults to notional weighting for coupon paying instruments.
        * lazy_add (bool): Flag to control whether instrument should be added
          to strategy children lazily, i.e. only when there is a transaction
          on the instrument. This improves performance of strategies which
          transact on a sparse set of children.

    Attributes:
        * SecurityBase attributes
        * coupon (float): Current coupon payment (quantity).
        * holding_cost (float): Current holding cost (quantity).


    Represents a coupon-paying security, where coupon payments adjust
    the capital of the parent. Coupons and costs must be passed in during setup.
    They are quoted per unit, like prices, so payments are scaled by the
    position and the multiplier, as for market value.
    Applicable coupon payments, holding-cost observations, and derived costs
    must be finite. Coupons are not applied while the position is zero.

    Note:
        Coupons and holding costs are recorded on the observation date.
        Their net amount is swept into the parent strategy's cash when the
        parent next updates to a new date. Consequently, carry recorded on
        the final backtest date can remain pending rather than appearing in
        ending cash or value.
    """

    _coupon = cy.declare(cy.double)
    _holding_cost = cy.declare(cy.double)
    _extra_data_columns = ("coupon", "holding_cost")

    @cy.locals(multiplier=cy.double)
    def __init__(self, name, multiplier=1, fixed_income=True, lazy_add=False):
        super().__init__(name, multiplier)
        self._coupon = 0
        self._holding_cost = 0
        self._fixed_income = fixed_income
        self.lazy_add = lazy_add

    def setup(self, universe, **kwargs):
        """
        Setup Security with universe and coupon data. Speeds up future runs.

        Args:
            * universe (DataFrame): DataFrame of prices with security's name as
              one of the columns.
            * coupons (DataFrame): Manatory DataFrame of coupon/carry amount with
              the same schema as universe. Amounts are per unit of price and are
              scaled by the position and multiplier.
            * cost_long (DataFrame): Optional DataFrame containing the cost of
              holding a long position in the security (i.e. funding) per unit of
              price, with the same index as universe.
            * cost_short (DataFrame): Optional DataFrame containing the cost of
              holding a short position in the security (i.e. repo) per unit of
              price, with the same index as universe.
            * kwargs (dict): Dictionary of additional information needed by
              the strategy. In particular, often takes the form of a DataFrame
              of security level information (i.e. signals, risk, etc).
        """
        # Validate all carry inputs before base setup installs persistent data.
        if "coupons" not in kwargs:
            raise ValueError('"coupons" must be passed to setup for a CouponPayingSecurity')

        try:
            coupons = kwargs["coupons"][self.name]
        except KeyError:
            coupons = None

        if coupons is None or not coupons.index.equals(universe.index):
            raise ValueError("Index of coupons must match universe data")

        try:
            cost_long = kwargs["cost_long"][self.name]
        except KeyError:
            cost_long = None
        try:
            cost_short = kwargs["cost_short"][self.name]
        except KeyError:
            cost_short = None

        for cost, name in ((cost_long, "cost_long"), (cost_short, "cost_short")):
            if cost is not None and not cost.index.equals(universe.index):
                raise ValueError(f"Index of {name} must match universe data")

        super().setup(universe, **kwargs)

        self._coupons = coupons
        self._cost_long = cost_long
        self._cost_short = cost_short

        self._coupon_income_arr = self._data_arrays["coupon"]
        self._holding_costs_arr = self._data_arrays["holding_cost"]
        self._coupon_income = self._data["coupon"]
        self._holding_costs = self._data["holding_cost"]

    @cy.locals(cost=cy.double, holding_cost=cy.double, has_holding_cost=cy.bint)
    def _holding_cost_for_update(self, date, inow):
        """Return the applicable finite holding cost without changing state."""
        if self._position > 0 and self._cost_long is not None:
            raw_cost = _carry_observation(self._cost_long, inow)
            has_holding_cost = True
        elif self._position < 0 and self._cost_short is not None:
            raw_cost = _carry_observation(self._cost_short, inow)
            has_holding_cost = True
        else:
            has_holding_cost = False

        if not has_holding_cost:
            holding_cost = 0.0
        else:
            try:
                cost = float(raw_cost)
            except (TypeError, ValueError):
                raise ValueError(f"Holding cost must be finite for security {self.name} on {date}. Cannot update node value.") from None
            if not math.isfinite(cost):
                raise ValueError(f"Holding cost must be finite for security {self.name} on {date}. Cannot update node value.")
            # Costs are quoted per unit of price, like coupons, so scale by the multiplier.
            holding_cost = abs(float(self._position) * float(self.multiplier)) * cost
            if not math.isfinite(holding_cost):
                raise ValueError(f"Holding cost must be finite for security {self.name} on {date}. Cannot update node value.")

        return holding_cost

    @cy.locals(coupon=cy.double, coupon_payment=cy.double)
    def _coupon_for_update(self, date, inow):
        """Return the applicable finite coupon payment without changing state."""
        if self._coupons is None:
            raise RuntimeError(f"coupons have not been set for security {self.name}")

        # Missing or otherwise unusable observations are irrelevant without a position.
        if self._position == 0.0:
            return 0.0

        try:
            coupon = float(_carry_observation(self._coupons, inow))
        except (TypeError, ValueError):
            raise ValueError(f"Coupon payment must be finite for security {self.name} on {date}. Cannot update node value.") from None
        if not math.isfinite(coupon):
            raise ValueError(f"Coupon payment must be finite for security {self.name} on {date}. Cannot update node value.")

        # Coupons are quoted per unit of price, so scale by the multiplier as for value.
        coupon_payment = float(self._position) * coupon * float(self.multiplier)
        if not math.isfinite(coupon_payment):
            raise ValueError(f"Coupon payment must be finite for security {self.name} on {date}. Cannot update node value.")

        return coupon_payment

    @cy.locals(coupon=cy.double, holding_cost=cy.double)
    def update(self, date, data=None, inow=None):
        """
        Update security with a given date and optionally, some data.
        This will update price, value, weight, etc.
        """
        if inow is None:
            if date == 0:
                inow = 0
            else:
                inow = self._index.get_loc(date)

        # Validate the applicable carry before the base update changes state.
        holding_cost = self._holding_cost_for_update(date, inow)
        coupon = self._coupon_for_update(date, inow)

        # Standard update
        super().update(date, data, inow)

        # If we were to call self.parent.adjust, then all the child weights would
        # need to be updated. If each security pays a coupon, then this happens for
        # each child. Instead, we store the coupon on self._capital, and it gets
        # swept up as part of the strategy update
        self._coupon = coupon

        self._holding_cost = holding_cost

        self._capital = self._coupon - self._holding_cost
        self._coupon_income_arr[inow] = self._coupon
        self._holding_costs_arr[inow] = self._holding_cost

    @property
    def coupon(self):
        """
        Current coupon payment (scaled by position)
        """
        if self.root.stale:  # Stale check needed because coupon paid depends on position
            self.root.update(self.root.now, None)
        return self._coupon

    @property
    def coupons(self):
        """
        TimeSeries of coupon amounts observed (scaled by position).
        """
        if self.root.stale:  # Stale check needed because coupon paid depends on position
            self.root.update(self.root.now, None)
        return self._coupon_income.loc[: self.now]

    @property
    def holding_cost(self):
        """
        Current holding cost (scaled by position)
        """
        if self.root.stale:  # Stale check needed because coupon paid depends on position
            self.root.update(self.root.now, None)
        return self._holding_cost

    @property
    def holding_costs(self):
        """
        TimeSeries of holding costs observed (scaled by absolute position).
        """
        if self.root.stale:  # Stale check needed because coupon paid depends on position
            self.root.update(self.root.now, None)
        return self._holding_costs.loc[: self.now]


class HedgeSecurity(SecurityBase):
    """
    HedgeSecurity is a SecurityBase where the notional value is set to zero, and thus
    does not count towards the notional value of the strategy. It is intended for use
    in fixed income strategies.

    For example in a corporate bond strategy, the notional value might refer to the size
    of the corporate bond portfolio, and exclude the notional of treasury bonds or interest
    rate swaps used as hedges.
    """

    def update(self, date, data=None, inow=None):
        """
        Update security with a given date and optionally, some data.
        This will update price, value, weight, etc.
        """
        super().update(date, data, inow)
        self._notl_value = 0.0
        self._notl_values_arr.fill(0.0)


class CouponPayingHedgeSecurity(CouponPayingSecurity):
    """
    CouponPayingHedgeSecurity is a CouponPayingSecurity where the notional value is set to zero, and thus
    does not count towards the notional value of the strategy. It is intended for use
    in fixed income strategies.

    For example in a corporate bond strategy, the notional value might refer to the size
    of the corporate bond portfolio, and exclude the notional of treasury bonds or interest
    rate swaps used as hedges.
    """

    def update(self, date, data=None, inow=None):
        """
        Update security with a given date and optionally, some data.
        This will update price, value, weight, etc.
        """
        super().update(date, data, inow)
        self._notl_value = 0.0
        self._notl_values_arr.fill(0.0)


class Algo:
    """
    Algos are used to modularize strategy logic so that strategy logic becomes
    modular, composable, more testable and less error prone. Basically, the
    Algo should follow the unix philosophy - do one thing well.

    In practice, algos are simply a function that receives one argument, the
    Strategy (referred to as target) and are expected to return a bool.

    When some state preservation is necessary between calls, the Algo
    object can be used (this object). The __call___ method should be
    implemented and logic defined therein to mimic a function call. A
    simple function may also be used if no state preservation is necessary.

    Args:
        * name (str): Algo name

    """

    def __init__(self, name=None):
        self._name = name

    @property
    def name(self):
        """
        Algo name.
        """
        if self._name is None:
            self._name = self.__class__.__name__
        return self._name

    def __call__(self, target):
        raise NotImplementedError(f"{self.name} not implemented!")


class AlgoStack(Algo):
    """
    An AlgoStack derives from Algo runs multiple Algos until a
    failure is encountered.

    The purpose of an AlgoStack is to group a logic set of Algos together. Each
    Algo in the stack is run. Execution stops if one Algo returns False.

    Before valuation on a new date, hooks run in membership order for a stored
    tuple, list, or one-dimensional NumPy array of Algos of those exact types.
    A stack with custom attribute lookup or other storage can implement its
    own _on_new_date(target).

    Args:
        * algos (list): List of algos.

    """

    def __init__(self, *algos):
        super().__init__()
        self.algos = algos
        self.check_run_always = any(hasattr(x, "run_always") for x in self.algos)

    def _on_new_date(self, target):
        if type(self) is AlgoStack:
            algos = getattr(self, "algos", ())
        else:
            # Looking up a computed attribute can dequeue trades before the stack runs.
            if getattr_static(type(self), "__getattribute__") is not object.__getattribute__:
                return
            algos = getattr_static(self, "algos", ())
            if type(algos) is MemberDescriptorType and algos is getattr_static(type(self), "algos", None):
                try:
                    algos = algos.__get__(self)
                except AttributeError:  # An uninitialized slot has no members yet.
                    return
        storage = type(algos)
        if storage is tuple or storage is list or (storage is np.ndarray and algos.ndim == 1):
            missing = object()
            for algo in algos:
                hook = getattr(algo, "_on_new_date", missing)
                if hook is not missing:
                    hook(target)

    def __call__(self, target):
        # normal running mode
        if not self.check_run_always:
            for algo in self.algos:
                if not algo(target):
                    return False
            return True
        # run mode when at least one algo has a run_always attribute
        else:
            # store result in res
            # allows continuation to check for and run
            # algos that have run_always set to True
            res = True
            for algo in self.algos:
                if res:
                    res = algo(target)
                elif hasattr(algo, "run_always") and algo.run_always:
                    algo(target)
            return res


class Strategy(StrategyBase):
    """
    Strategy expands on the StrategyBase and incorporates Algos.

    Basically, a Strategy is built by passing in a set of algos. These algos
    will be placed in an Algo stack and the run function will call the stack.

    Furthermore, two class attributes are created to pass data between algos.
    perm for permanent data, temp for temporary data.

    Args:
        * name (str): Strategy name
        * algos (list): List of Algos to be passed into an AlgoStack
        * children (dict, list): Children - useful when you want to create
          strategies of strategies
          Children can be any type of Node or str.
          String values correspond to children which will be lazily created
          with that name when needed.
        * parent (Node): The parent Node

    Attributes:
        * stack (AlgoStack): The stack
        * temp (dict): A dict containing temporary data - cleared on each call
          to run. This can be used to pass info to other algos.
        * perm (dict): Permanent data used to pass info from one algo to
          another. Not cleared on each pass.

    """

    def __init__(self, name, algos=None, children=None, parent=None):
        super().__init__(name, children=children, parent=parent)
        if algos is None:
            algos = []
        self.stack = AlgoStack(*algos)
        self.temp = {}
        self.perm = {}

    def _on_new_date(self):
        # A subclass can replace the stack, e.g. with a plain callable.
        stack = getattr(self, "stack", None)
        if isinstance(stack, AlgoStack):
            stack._on_new_date(self)

    def run(self):
        # clear out temp data
        self.temp = {}

        # run algo stack
        self.stack(self)

        # run children
        for c in self._childrenv:
            c.run()


class FixedIncomeStrategy(Strategy):
    """
    FixedIncomeStrategy is an alias for Strategy where the fixed_income flag
    is set to True.

    For this type of strategy:
        - capital allocations are not necessary, and initial capital is not used
        - bankruptcy is disabled (and should be modeled explicitly via an Algo)
        - weights are based off notional_value rather than value
        - strategy price is computed from additive PNL returns
          per unit of current notional_value, with a reference price of PAR.
          :class:`RenormalizedFixedIncomeResult<bt.backtest.RenormalizedFixedIncomeResult>`
          can be used to re-calculate the price-based performance statistics
          using different normalization schemes on total pnl.
        - "transact" assumes the role of "allocate", in order to buy/sell
          children on a weighted notional basis
        - "rebalance" adjusts notionals rather than capital allocations based
          on weights
    """

    def __init__(self, name, algos=None, children=None, parent=None):
        super().__init__(name, algos=algos, children=children, parent=parent)
        self._fixed_income = True


class CostModel:
    """
    Nonlinear transaction cost model.

    Given a trade quantity ``q``, execution price ``p``, bar volume ``V``
    and bar volatility ``sigma``, returns the total trade cost in currency
    units. Intended as an alternative to the flat ``commissions=fn(q, p)``
    hook for models that depend on market depth and volatility (square-root
    law, Almgren-Chriss, etc.). Commissions / spread / fees are absorbed
    into the model's linear term where applicable.

    For nonzero trades, volume and volatility must be finite and
    non-negative. Zero volume remains an explicit zero-cost observation.
    Costs use the magnitude of the price, so a negative price still costs.
    Subclasses implement ``cost(q, p, V, sigma) -> float``.
    """

    @cy.locals(V=cy.double, sigma=cy.double)
    def _validate_inputs(self, V, sigma):
        """Reject market inputs that cannot produce a valid impact cost."""
        if not math.isfinite(V) or V < 0.0:
            raise ValueError("volume must be finite and non-negative")
        if not math.isfinite(sigma) or sigma < 0.0:
            raise ValueError("volatility must be finite and non-negative")

    @cy.locals(q=cy.double, p=cy.double, V=cy.double, sigma=cy.double)
    def cost(self, q, p, V, sigma):
        raise NotImplementedError


class SqrtCostModel(CostModel):
    """
    Square-root law of market impact (Toth et al. 2011).

    Instantaneous impact as a fraction of price is
    ``I(x) = Y * sigma * sqrt(|x| / V)``. Integrating the impact profile
    over a block trade yields the 2/3 prefactor on the cost::

        cost = (2/3) * Y * sigma * |q| * sqrt(|q| / V) * p

    Args:
        * Y (float): empirical coefficient, typically 0.5-1.0.
          Default 0.6.

    References:
        Toth, B. et al. (2011). Anomalous Price Impact and the Critical
        Nature of Liquidity in Financial Markets. Physical Review X 1(2).
    """

    def __init__(self, Y=0.6):
        self.Y = Y

    @cy.locals(q=cy.double, p=cy.double, V=cy.double, sigma=cy.double, abs_q=cy.double)
    def cost(self, q, p, V, sigma):
        abs_q = abs(q)
        if abs_q == 0.0:
            return 0.0
        self._validate_inputs(V, sigma)
        if V == 0.0:
            return 0.0
        return (2.0 / 3.0) * self.Y * sigma * abs_q * (abs_q / V) ** 0.5 * abs(p)


class AlmgrenChrissCostModel(CostModel):
    """
    Almgren-Chriss three-component transaction cost (Almgren & Chriss 2001).

    The total cost is::

        cost =   0.5 * alpha * sigma * (|q|/V) * |q| * p   (permanent, triangular)
               + epsilon * |q| * p                         (linear temp: spread/fees)
               + beta * sigma * (|q|/V) * |q| * p          (quadratic temp: depth)

    The permanent-impact term is the triangular cost paid as the block
    executes: the average execution price drifts from ``P`` to ``P + dP``,
    so the block pays ``0.5 * dP * |q|``. The persistent price shift itself
    is not tracked by this cost-only model.

    Args:
        * alpha (float): permanent impact coefficient. Default 1.0.
        * beta (float): quadratic temporary (depth) coefficient. Default 1.0.
        * epsilon (float): linear temporary (half-spread) fraction of price.
          Default 0.0005 (5 bps).

    References:
        Almgren, R., & Chriss, N. (2001). Optimal execution of portfolio
        transactions. Journal of Risk 3(2), 5-39.
    """

    def __init__(self, alpha=1.0, beta=1.0, epsilon=0.0005):
        self.alpha = alpha
        self.beta = beta
        self.epsilon = epsilon

    @cy.locals(q=cy.double, p=cy.double, V=cy.double, sigma=cy.double, abs_q=cy.double, part=cy.double)
    def cost(self, q, p, V, sigma):
        abs_q = abs(q)
        if abs_q == 0.0:
            return 0.0
        self._validate_inputs(V, sigma)
        if V == 0.0:
            return 0.0
        part = abs_q / V
        return ((0.5 * self.alpha + self.beta) * sigma * part + self.epsilon) * abs_q * abs(p)
