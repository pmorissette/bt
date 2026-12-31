"""
Contains backtesting logic and objects.
"""

import numbers
from copy import deepcopy

import ffn
import numpy as np
import pandas as pd
import pyprind
from matplotlib import pyplot as plt
from tqdm import tqdm

import bt


class _DefaultBacktest:
    __slots__ = ()
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self

    def __reduce__(self):
        return "_DEFAULT_BACKTEST"

    def __repr__(self):
        return "<first backtest>"


_DEFAULT_BACKTEST = _DefaultBacktest()


def _raise_if_incomplete(backtest):
    if getattr(backtest, "_run_incomplete", False) is True:
        raise RuntimeError(f"Backtest {backtest.name!r} is incomplete. Create a new Backtest to run it again.")


def run(*backtests, progress_bar=None):
    """
    Runs a series of backtests and returns a Result
    object containing the results of the backtests.

    Args:
        * backtests (list): Backtests to run.
        * progress_bar (bool): Show progress bar. Defaults to True unless
          all backtests have progress_bar=False.

    Returns:
        Result

    """
    # If progress_bar not explicitly set, derive from backtests' settings
    if progress_bar is None:
        progress_bar = any(getattr(bkt, "progress_bar", True) for bkt in backtests)

    # run each backtest
    for bkt in tqdm(backtests, disable=not progress_bar):
        bkt.run()

    return Result(*backtests)


class _RandomStrategyTemplate:
    """Give Backtest's private copy its control name before it configures the tree."""

    def __init__(self, strategy, name):
        self.strategy = strategy
        self.name = name

    def __deepcopy__(self, memo):
        control = deepcopy(self.strategy, memo)
        control.name = self.name
        return control


def benchmark_random(backtest, random_strategy, nsim=100):
    """
    Given a backtest and a random strategy, compare backtest to
    a number of random portfolios.

    The idea here is to benchmark your strategy vs a bunch of
    random strategies that have a similar structure but execute
    some part of the logic randomly - basically you are trying to
    determine if your strategy has any merit - does it beat
    randomly picking weight? Or randomly picking the selected
    securities?

    Random backtests preserve every date from the original supplied
    market data, including dates with partial missing values. They also
    preserve initial capital, transaction costs, integer-position policy,
    additional data, and CostModel impact inputs. Each control receives an
    independent copy of additional data. The generated names belong to
    the controls, so the supplied random strategy keeps its name for reuse.
    Controls are named random_0, random_1, ... skipping the original backtest's name.

    Args:
        * backtest (Backtest): A backtest you want to benchmark
        * random_strategy (Strategy): A strategy you want to benchmark
          against. The strategy should have a random component to
          emulate skilless behavior.
        * nsim (int): number of random strategies to create.

    Returns:
        RandomBenchmarkResult

    """
    _raise_if_incomplete(backtest)

    # save name for future use
    if backtest.name is None:
        backtest.name = "original"

    # run if necessary
    if not backtest.has_run:
        backtest.run()

    bts = []
    bts.append(backtest)
    # Remove only Backtest's synthetic first row without dropping real partial rows.
    data = backtest.data.iloc[1:]

    # Reuse constructor configuration without copying the completed Strategy state.
    commissions = backtest.cost_model
    if commissions is None:
        commission_fn = backtest.strategy.commission_fn
        if getattr(commission_fn, "__func__", None) is not bt.core.StrategyBase._dflt_comm_fn:
            commissions = commission_fn
    initial_capital = backtest.initial_capital
    integer_positions = backtest.strategy.integer_positions
    additional_data: dict[str, object] = backtest.additional_data
    # Impact frames must be validated against real data before Backtest adds its bootstrap row.
    volume = None if backtest.volume is None else backtest.volume.iloc[1:]
    volatility = None if backtest.volatility is None else backtest.volatility.iloc[1:]

    # create and run random backtests
    control_id = 0
    for _ in tqdm(range(nsim)):
        if f"random_{control_id}" == backtest.name:
            control_id += 1
        rbt = bt.Backtest(
            _RandomStrategyTemplate(random_strategy, f"random_{control_id}"),
            data,
            initial_capital=initial_capital,
            commissions=commissions,
            integer_positions=integer_positions,
            additional_data=deepcopy(additional_data),
            volume=volume,
            volatility=volatility,
        )
        if commissions is None:
            # Override the template's fees without retaining the original strategy.
            rbt.strategy.set_commissions(bt.core.StrategyBase._dflt_comm_fn.__get__(rbt.strategy))
        rbt.run()

        bts.append(rbt)
        control_id += 1

    # now create new RandomBenchmarkResult
    res = RandomBenchmarkResult(*bts)

    return res


class _CostModelHook:
    """Keep Backtest-owned bindings out of copied strategy templates."""

    def __init__(self, original, hooked):
        self.original = original
        self.hooked = hooked

    def __call__(self, *args, **kwargs):
        return self.hooked(*args, **kwargs)

    def __deepcopy__(self, memo):
        # Functions retain their closures under deepcopy, including the source
        # Backtest and node. Restore the caller's callable instead: native method
        # copying rebinds its owner through memo, and a new Backtest can wire its
        # own market inputs. Paper copies follow the same ownership boundary.
        return deepcopy(self.original, memo)


class Backtest:
    """
    A Backtest combines a Strategy with data to
    produce a Result.

    A backtest is basically testing a strategy over a data set.

    Note:
        The Strategy will be deepcopied so it is re-usable in other
        backtests. To access the backtested strategy, simply access
        the strategy attribute.

        After running, statistics start one price row before the earliest
        recorded change in any security's position. If no position changes
        are recorded, statistics use the full history. This can exclude an
        initial warmup period from the reported start date and annualized
        statistics.

        The complete price history, including the initial reference row and
        warmup, remains available as ``backtest.strategy.prices``. For
        full-history statistics, use
        ``backtest.strategy.prices.calc_perf_stats()``.

    Args:
        * strategy (Strategy, Node, StrategyBase): The Strategy to be tested.
        * data (DataFrame): DataFrame containing data used in backtest. The
          index must be monotonic increasing. This will be the Strategy's
          "universe".

          Known execution limitation: construction permits monotonic duplicate
          timestamps, but they can cause price-lookup errors during execution.
          Use unique timestamps and resolve duplicate observations according
          to their meaning before running.
        * name (str): Backtest name - defaults to strategy name
        * initial_capital (float): Initial amount of capital passed to
          Strategy.
        * commissions: The transaction cost model. Either:

          - a callable ``fn(quantity, price) -> float`` (the original flat hook,
            e.g. ``commissions=lambda q, p: max(1, abs(q) * 0.01)``), or
          - an instance of :class:`bt.core.CostModel` (e.g.
            :class:`bt.core.SqrtCostModel`,
            :class:`bt.core.AlmgrenChrissCostModel`) for nonlinear,
            size-aware costs that depend on bar volume and volatility.
            When a ``CostModel`` is passed, ``volume`` and ``volatility``
            must also be supplied.
        * integer_positions (bool): Whether to use integer positions for securities
          in the backtest. This can have unintended consequences when prices are
          high relative to the amount of capital (i.e. though split-adjusted prices,
          or too-low of a capital amount), causing allocated positions to round to zero.
          While the default is True, try setting to False for more robust behavior.
        * progress_bar (Bool): Display progress bar while running backtest
        * additional_data (dict): Additional kwargs passed to StrategyBase.setup, after preprocessing
          This data can be retrieved by Algos using StrategyBase.get_data.
          The data may also be used by the Strategy itself, i.e.

            - ``bidoffer``: A DataFrame of bid/offer spreads with the same index
              as 'data'. Columns may cover a subset of securities; omitted
              securities use zero configured spread. Pass an empty dict to
              enable bid/offer tracking without supplying spreads. Custom
              execution prices can still produce recorded bid/offer costs.
            - ``coupons``: A DataFrame with the same format as 'data', will by used
              by :class:`CouponPayingSecurity <bt.core.CouponPayingSecurity>`
              to determine cashflows.
            - ``cost_long``/``cost_short``: A DataFrame with the same format as 'data',
              will by used
              by :class:`CouponPayingSecurity <bt.core.CouponPayingSecurity>`
              to calculate asymmetric holding cost of long (or short) positions.
        * volume (DataFrame): finite, non-negative per-security bar volume,
          with the same index and columns as ``data``. Required when
          ``commissions`` is a ``CostModel``, ignored otherwise.
        * volatility (DataFrame): finite, non-negative per-security bar
          volatility, with the same index and columns as ``data``. Required
          when ``commissions`` is a ``CostModel``, ignored otherwise.


    Attributes:
        * strategy (Strategy): The Backtest's Strategy. This will be a deepcopy
          of the Strategy that was passed in.
        * data (DataFrame): Price data with an all-missing reference row one
          calendar day before the first supplied date. To run another Backtest
          on the same observations, pass the original input or
          ``backtest.data.iloc[1:]``. Each Backtest adds its own reference row.
        * dates (DateTimeIndex): Index of ``data``, including the reference date.
        * initial_capital (float): Initial capital
        * name (str): Backtest name
        * stats (ffn.PerformanceStats): Performance statistics
        * has_run (bool): Run flag
        * weights (DataFrame): Weights of each component over time
        * security_weights (DataFrame): Weights of each security as a
          percentage of the whole portfolio over time
        * additional_data (dict): Additional data passed at construction

    """

    def __init__(
        self,
        strategy,
        data,
        name=None,
        initial_capital=1000000.0,
        commissions=None,
        integer_positions=True,
        progress_bar=False,
        additional_data=None,
        volume=None,
        volatility=None,
    ):
        if data.columns.duplicated().any():
            cols = data.columns[data.columns.duplicated().tolist()].tolist()
            raise ValueError(f"data provided has some duplicate column names: \n{cols} \nPlease remove duplicates!")

        # Label-based universe slicing can otherwise expose future rows.
        if not data.index.is_monotonic_increasing:
            raise ValueError("data index must be monotonic increasing")

        # we want to reuse strategy logic - copy it!
        # basically strategy is a template
        self.strategy = deepcopy(strategy)
        self.strategy.use_integer_positions(integer_positions)

        self._process_data(data, additional_data)

        self.initial_capital = initial_capital
        self.name = name if name is not None else strategy.name
        self.progress_bar = progress_bar

        self.cost_model = None
        self.volume = None
        self.volatility = None

        if isinstance(commissions, bt.core.CostModel):
            self._validate_cost_model(volume, volatility, data)
            self.cost_model = commissions
            self.volume = self._align_impact_frame(volume)
            self.volatility = self._align_impact_frame(volatility)
            self._install_cost_model_hook()
        elif commissions is not None:
            self.strategy.set_commissions(commissions)

        self.stats = {}
        self._original_prices = None
        self._stat_prices = None
        self._weights = None
        self._sweights = None
        self.has_run = False
        self._run_incomplete = False

    def _validate_cost_model(self, volume, volatility, data):
        if volume is None or volatility is None:
            raise ValueError("`volume` and `volatility` are required when `commissions` is a CostModel.")
        if not volume.index.equals(data.index):
            raise ValueError("`volume` index must match `data` index.")
        if not volatility.index.equals(data.index):
            raise ValueError("`volatility` index must match `data` index.")
        if not volume.columns.equals(data.columns):
            raise ValueError("`volume` columns must match `data` columns.")
        if not volatility.columns.equals(data.columns):
            raise ValueError("`volatility` columns must match `data` columns.")

        # Validate the complete market-data domain before any trading can begin.
        nonreal_input = None
        for name, frame in (("volume", volume), ("volatility", volatility)):
            for position, dtype in enumerate(frame.dtypes):
                if nonreal_input is not None:
                    break
                stored = None
                if isinstance(dtype, pd.SparseDtype):
                    array = frame.iloc[:, position].array
                    stored = array.sp_values
                    fill = array.fill_value
                    # Older pandas can use a complex fill with a real stored dtype.
                    if len(stored) < len(array) and isinstance(fill, (complex, np.complexfloating)) and fill.imag != 0:
                        nonreal_input = name
                        break
                    dtype = dtype.subtype
                elif isinstance(dtype, pd.CategoricalDtype):
                    dtype = dtype.categories.dtype

                is_complex = pd.api.types.is_complex_dtype(dtype)
                if not is_complex and not pd.api.types.is_object_dtype(dtype):
                    continue
                if stored is None:
                    stored = frame.iloc[:, position].to_numpy()
                if is_complex:
                    has_imaginary = np.iscomplex(stored).any()
                else:
                    # Float conversion can also discard the imaginary part of
                    # NumPy complex scalars stored in an object column.
                    has_imaginary = any(isinstance(value, np.complexfloating) and value.imag != 0 for value in stored)
                if has_imaginary:
                    nonreal_input = name
                    break
            values = frame.to_numpy(dtype=float, na_value=np.nan)
            if not np.isfinite(values).all() or (values < 0.0).any():
                raise ValueError(f"`{name}` must contain only finite, non-negative values.")
        # Preserve the native conversion and domain errors for inputs already rejected.
        if nonreal_input is not None:
            raise ValueError(f"`{nonreal_input}` must contain only real values.")

    @staticmethod
    def _prepend_missing_row(data):
        """Prepend an all-missing row without rounding integer observations."""
        # Ordinary float frames can expand in one allocation without dtype conversion.
        # A single NumPy block establishes homogeneity without inspecting each column.
        blocks = getattr(data._mgr, "blocks", ()) if type(data) is pd.DataFrame else ()
        if (
            type(data) is pd.DataFrame
            and type(data.index) is pd.DatetimeIndex
            and not data.attrs
            and data.flags.allows_duplicate_labels
            and len(blocks) == 1
            and blocks[0].dtype == np.dtype("float64")
        ):
            # Concatenate in block orientation so NumPy can preserve its memory order.
            values = np.concatenate((np.full((len(data.columns), 1), np.nan), blocks[0].values), axis=1).T
            index = data.index.insert(0, data.index[0] + pd.DateOffset(days=-1))
            return pd.DataFrame(values, index=index, columns=data.columns, copy=False)
        # Expand positionally so duplicate date labels retain their existing behavior.
        positional = data.set_axis(pd.RangeIndex(len(data)))
        dtypes = [positional.dtype] if isinstance(data, pd.Series) else positional.dtypes
        nullable = {}
        fill_only_sparse = False
        for i, dtype in enumerate(dtypes):
            sparse = isinstance(dtype, pd.SparseDtype) and dtype.subtype.kind in "biu"
            if not sparse and (not isinstance(dtype, np.dtype) or dtype.kind not in "iu"):
                continue
            column = positional if isinstance(data, pd.Series) else positional.iloc[:, i]
            if sparse:
                # Object storage admits a missing Boolean row without coercing bool fills to floats.
                # Check integer precision without expanding sparse data.
                fill = dtype.fill_value
                needs_object = dtype.subtype.kind == "b" or any(int(v) != int(float(v)) for v in column.array.sp_values)
                if column.sparse.npoints < len(column) and isinstance(fill, (int, np.integer)):
                    needs_object = needs_object or int(fill) != int(float(fill))
                if needs_object:
                    nullable[i] = pd.SparseDtype(object, fill)
                    fill_only_sparse = fill_only_sparse or column.sparse.npoints == 0
                continue
            # Float promotion is unchanged when every integer is exactly representable.
            # Python int comparisons avoid overflow or rounding the reference itself.
            if (int(column.min()) < -(2**53) or int(column.max()) > 2**53) and any(int(v) != int(float(v)) for v in column):
                nullable[i] = "UInt64" if dtype.kind == "u" else "Int64"
        if nullable:
            if isinstance(data, pd.Series):
                positional = positional.astype(nullable[0])
            else:
                # Address columns by position: auxiliary data may have duplicate labels.
                positional = positional.set_axis(pd.RangeIndex(len(data.columns)), axis=1).astype(nullable).set_axis(data.columns, axis=1)
        if fill_only_sparse:
            # pandas 1.x reindex loses implicit values when no sparse points are stored.
            missing = positional.iloc[:0].reindex(pd.RangeIndex(-1, 0))
            if isinstance(data, pd.DataFrame):
                # Avoid pandas 1.x sparse inference warnings without changing other dtypes.
                sparse = positional.dtypes.map(lambda dtype: isinstance(dtype, pd.SparseDtype))
                positional = positional.astype(missing.dtypes.where(sparse))
            positional = pd.concat([missing, positional])
        else:
            positional = positional.reindex(pd.RangeIndex(-1, len(data)))
        index = data.index.insert(0, data.index[0] - pd.DateOffset(days=1))
        return positional.set_axis(index)

    def _align_impact_frame(self, df):
        """Prepend the t0-1 NaN row that ``_process_data`` adds to ``data``,
        so per-bar lookups by ``security.now`` always resolve.
        """
        return self._prepend_missing_row(df)

    def _install_cost_model_hook(self):
        """Wire commissions throughout real and paper trees after setup."""
        original_setup = self.strategy.setup

        def hooked_setup(*args, **kwargs):
            result = original_setup(*args, **kwargs)
            strategy = self.strategy
            assert isinstance(strategy, bt.core.StrategyBase)
            self._wire_after_setup(strategy)
            return result

        self.strategy.setup = _CostModelHook(original_setup, hooked_setup)

    def _wire_after_setup(self, strategy: bt.core.StrategyBase):
        self._wire_strategy_tree(strategy)
        # Setup recreates paper trees even when the real tree is already wired.
        for node in strategy.members:
            if isinstance(node, bt.core.StrategyBase) and node._paper_trade:
                self._wire_strategy_tree(node._paper)

    def _wire_strategy_tree(self, strategy: bt.core.StrategyBase):
        """Wire direct securities and lazy creation in a strategy tree."""
        if isinstance(getattr(strategy, "_cost_model_tree_wired", None), _CostModelHook):
            return

        original_create = strategy._create_child_if_needed
        original_add = strategy._add_children

        def hooked_add(children, dc):
            first_new_child = len(strategy._childrenv)
            result = original_add(children, dc)
            for child in strategy._childrenv[first_new_child:]:
                if isinstance(child, bt.core.SecurityBase):
                    self._wire_security(child)
                elif isinstance(child, bt.core.StrategyBase):
                    self._install_dynamic_strategy_hook(child)
            return result

        def hooked_create(child: str):
            result = original_create(child)
            node = strategy.children.get(child)
            if isinstance(node, bt.core.SecurityBase):
                self._wire_security(node)
            elif isinstance(node, bt.core.StrategyBase):
                self._wire_nested_strategy(node)
            return result

        strategy._add_children = _CostModelHook(original_add, hooked_add)
        strategy._create_child_if_needed = _CostModelHook(original_create, hooked_create)
        # The marker loses its hook type along with the callable when copied;
        # a plain boolean would incorrectly suppress wiring in the new owner.
        strategy._cost_model_tree_wired = strategy._add_children
        for child in strategy._childrenv:
            if isinstance(child, bt.core.SecurityBase):
                self._wire_security(child)
            elif isinstance(child, bt.core.StrategyBase):
                self._wire_nested_strategy(child)

    def _wire_nested_strategy(self, strategy: bt.core.StrategyBase):
        # A copied dynamic child becomes part of the initial tree. Restore its
        # post-setup wiring too, so later setup_from_parent recreates costed paper.
        self._install_dynamic_strategy_hook(strategy)
        self._wire_strategy_tree(strategy)
        # Nested strategies price themselves through a separate paper tree.
        if strategy._paper_trade:
            self._wire_strategy_tree(strategy._paper)

    def _install_dynamic_strategy_hook(self, strategy: bt.core.StrategyBase):
        if isinstance(strategy.setup_from_parent, _CostModelHook):
            return
        original_setup_from_parent = strategy.setup_from_parent

        def hooked_setup_from_parent(*args, **kwargs):
            result = original_setup_from_parent(*args, **kwargs)
            self._wire_after_setup(strategy)
            return result

        strategy.setup_from_parent = _CostModelHook(original_setup_from_parent, hooked_setup_from_parent)

    def _wire_security(self, security):
        if isinstance(getattr(security, "_cost_model_wired", None), _CostModelHook):
            return
        cost_model = self.cost_model
        V_df = self.volume
        S_df = self.volatility

        def commission(q, p):
            dt = security.now
            name = security.name
            return cost_model.cost(q, p, V_df.at[dt, name], S_df.at[dt, name])

        security.commission = _CostModelHook(security.commission, commission)
        security._cost_model_wired = security.commission

    def _process_data(self, data, additional_data):
        # add virtual row at t0-1day with NaNs
        # this is so that any trading action at t0 can be evaluated relative to
        # a clean starting point. This is related to #83. Basically, if you
        # have a big trade / commision on day 0, then the Strategy.prices will
        # be adjusted at 0, and hide the 'total' return. The series should
        # start at 100, but may start at 90, for example. Here, we add a
        # starting point at t0-1day, and this is the reference starting point
        data_new = pd.concat(
            [
                pd.DataFrame(
                    np.nan,
                    columns=data.columns,
                    index=[data.index[0] - pd.DateOffset(days=1)],
                ),
                data,
            ]
        )

        self.data = data_new
        self.dates = data_new.index

        self.additional_data = (additional_data or {}).copy()

        # Look for data frames with the same index as (original) data,
        # and add in the first row as well (i.e. "bidoffer")
        for k in self.additional_data:
            old = self.additional_data[k]
            if isinstance(old, (pd.DataFrame, pd.Series)) and old.index.equals(data.index):
                self.additional_data[k] = self._prepend_missing_row(old)

    def run(self):
        """
        Runs the Backtest. Create a new Backtest after an interrupted run.
        """
        _raise_if_incomplete(self)
        if self.has_run:
            return

        # Set the run flag before setup and clear the incomplete marker only after stats are ready.
        self._run_incomplete = True
        self.has_run = True

        # setup strategy
        self.strategy.setup(self.data, **self.additional_data)

        # adjust strategy with initial capital
        self.strategy.adjust(self.initial_capital)

        # loop through dates
        # init progress bar
        if self.progress_bar:
            bar = pyprind.ProgBar(len(self.dates) - 1, title=self.name, stream=1)

        # Initialize the synthetic reference row without consuming a nested
        # paper strategy's first trading call before market prices exist.
        self.strategy._in_bootstrap = True
        try:
            self.strategy.update(self.dates[0])
        finally:
            self.strategy._in_bootstrap = False

        # and for the backtest loop, start at date 1
        for dt in self.dates[1:]:
            # update strategy
            self.strategy.update(dt)

            if not self.strategy.bankrupt:
                self.strategy.run()
                # need update after to save weights, values and such
                self.strategy.update(dt)
                if self.progress_bar:
                    bar.update()
            else:
                if self.progress_bar:
                    bar.stop()

        self._original_prices = self.strategy.prices
        self._stat_prices = self._compute_stat_prices()
        self.stats = self._stat_prices.calc_perf_stats()
        self._run_incomplete = False

    def _compute_stat_prices(self):
        prices = self.strategy.prices
        # The bootstrap row cannot contain a trade, so this is the global lower bound.
        earliest_possible_transaction_date = prices.index[1]
        first_transaction_date = None
        for security in self.strategy.securities:
            positions = security.positions
            position_changed = positions.ne(positions.shift(fill_value=0))
            if position_changed.any():
                transaction_date = positions.index[position_changed][0]
                if first_transaction_date is None or transaction_date < first_transaction_date:
                    first_transaction_date = transaction_date
                    if transaction_date == earliest_possible_transaction_date:
                        break

        if first_transaction_date is not None:
            first_transaction_position = prices.index.get_indexer_for([first_transaction_date])[0]
            return prices.iloc[max(first_transaction_position - 1, 0) :]

        return prices

    @property
    def weights(self):
        """
        DataFrame of each component's weight over time
        """
        if self._weights is not None:
            return self._weights
        else:
            if self.strategy.fixed_income:
                vals = pd.DataFrame({x.full_name: x.notional_values for x in self.strategy.members})
                vals = vals.div(self.strategy.notional_values, axis=0)
            else:
                vals = pd.DataFrame({x.full_name: x.values for x in self.strategy.members})
                vals = vals.div(self.strategy.values, axis=0)
            # has_run is set before trading; only the end-of-loop price capture
            # makes this history stable enough to reuse on later reads.
            if self._original_prices is not None:
                self._weights = vals
            return vals

    @property
    def positions(self):
        """
        DataFrame of each component's position over time
        """
        return self.strategy.positions

    @property
    def security_weights(self):
        """
        DataFrame containing weights of each security as a
        percentage of the whole portfolio over time
        """
        if self._sweights is not None:
            return self._sweights
        else:
            # get values for all securities in tree and divide by root values
            # for security weights
            vals = {}
            for m in self.strategy.members:
                if isinstance(m, bt.core.SecurityBase):
                    if self.strategy.fixed_income:
                        m_values = m.notional_values.copy()
                    else:
                        m_values = m.values.copy()
                    if m.name in vals:
                        vals[m.name] += m_values
                    else:
                        vals[m.name] = m_values
            vals = pd.DataFrame(vals)

            # divide by root strategy values
            if self.strategy.fixed_income:
                vals = vals.div(self.strategy.notional_values, axis=0)
            else:
                vals = vals.div(self.strategy.values, axis=0)

            # Live reads must include later trades and newly created securities.
            if self._original_prices is not None:
                self._sweights = vals

            return vals

    @property
    def herfindahl_index(self):
        """
        Calculate Herfindahl-Hirschman Index (HHI) for invested securities.
        For each day, signed security values (notionals for fixed income) are
        normalized by total absolute security exposure before they are squared
        and summed. Cash is excluded, so HHI varies from 1/N for N equally
        exposed securities to 1 for a single security, regardless of leverage.
        HHI is NaN when there is no security exposure.

        1 / HHI is often considered as "an effective number of assets" in
        a given portfolio
        """
        values = {}
        for security in self.strategy.securities:
            exposure = security.notional_values if self.strategy.fixed_income else security.values
            if security.name in values:
                values[security.name] = values[security.name].add(exposure, fill_value=0)
            else:
                values[security.name] = exposure
        exposures = pd.DataFrame(values, index=self.strategy.values.index)
        # Gross normalization keeps concentration independent of cash and leverage scale.
        gross_exposure = exposures.abs().sum(axis=1)
        normalized_weights = exposures.div(gross_exposure.where(gross_exposure != 0), axis=0)
        return (normalized_weights**2).sum(axis=1, min_count=1)

    @property
    def turnover(self):
        """
        Calculate turnover as the lesser of buys and sells divided by NAV.

        For fixed income strategies, divide traded notional by end-of-bar gross
        notional. Use net traded quantity for quantity-notional securities
        and cash outlays for market-value holdings. Exclude zero-notional
        hedges and return NaN on dates with zero book notional.
        """
        s = self.strategy
        if s.fixed_income:
            nav = s.notional_values
            nav = nav.where(nav != 0)
            securities = (security for security in s.securities if not isinstance(security, (bt.core.HedgeSecurity, bt.core.CouponPayingHedgeSecurity)))
            trades = bt.core._aggregate_security_history(securities, lambda security: bt.core._security_trades(security) if security.fixed_income else security.outlays)
        else:
            trades = s.outlays
            nav = s.values

        if trades.empty:
            # With no securities, use the portfolio dates so buys and sells sum to zero.
            trades = trades.reindex(nav.index)

        bought = trades[trades >= 0].fillna(value=0).sum(axis=1)
        sold = trades[trades < 0].fillna(value=0).sum(axis=1).abs()
        min_trade = pd.DataFrame({"bought": bought, "sold": sold}).min(axis=1)
        turnover = pd.DataFrame({"trade": min_trade, "nav": nav})
        return turnover["trade"] / turnover["nav"]


class Result(ffn.GroupStats):
    """
    Based on ffn's GroupStats with a few extra helper methods.

    Note:
        Completed backtests supply the statistics price windows described in
        :class:`Backtest`, rather than their full strategy price histories.
        GroupStats handles alignment when comparing backtests.

        Helper methods that take a ``backtest`` argument default to the first
        backtest when omitted. When an integer is passed explicitly, an integer
        matching a stored backtest name is treated as a name, and other
        integers use positional lookup.

    Args:
        * backtests (list): List of backtests

    Attributes:
        * backtest_list (list): List of bactests in the same order as provided
        * backtests (dict): Dict of backtests by name

    """

    def __init__(self, *backtests):
        for backtest in backtests:
            _raise_if_incomplete(backtest)
        tmp = [pd.DataFrame({x.name: x._stat_prices if x._stat_prices is not None else x.strategy.prices}) for x in backtests]
        super().__init__(*tmp)
        self.backtest_list = backtests
        self.backtests = {x.name: x for x in backtests}

    def __getitem__(self, key):
        if isinstance(key, numbers.Integral):
            if key not in self:
                key = self._names[key]
            # Older ffn versions would treat a resolved integer name as an index again.
            return dict.__getitem__(self, key)
        return super().__getitem__(key)

    def display_monthly_returns(self, backtest=_DEFAULT_BACKTEST):
        """
        Display monthly returns for a specific backtest.

        Args:
            * backtest (str, int): Backtest name or positional index (int).
                Stored names take precedence over positional indices; defaults
                to the first backtest.

        """
        key = self._get_backtest(backtest)
        self[key].display_monthly_returns()

    def get_monthly_max_drawdown(self):
        """Return maximum drawdown from monthly-resampled prices.

        The final, potentially incomplete month is included.
        """
        return pd.Series(
            {key: self[key].monthly_prices.calc_max_drawdown() for key in self._names},
            name="monthly_max_drawdown",
        )

    def get_weights(self, backtest=_DEFAULT_BACKTEST, filter=None):
        """

        :param backtest: (str, int) Backtest name or positional index (int).
                Stored names take precedence over positional indices; defaults
                to the first backtest.
        :param filter: (list, str) filter columns for specific columns. Filter
                is simply passed as is to DataFrame[filter], so use something
                that makes sense with a DataFrame.
        :return: (pd.DataFrame or pd.Series) Weights for the selected backtest.
                A single column name returns a Series. A list of column names
                or no filter returns a DataFrame.
        """

        key = self._get_backtest(backtest)

        if filter is not None:
            data = self.backtests[key].weights[filter]
        else:
            data = self.backtests[key].weights

        return data

    def plot_weights(self, backtest=_DEFAULT_BACKTEST, filter=None, figsize=(15, 5), **kwds):
        """
        Plots the weights of a given backtest over time.

        Args:
            * backtest (str, int): Backtest name or positional index (int).
              Stored names take precedence over positional indices; defaults to
              the first backtest.
            * filter (list, str): filter columns for specific columns. Filter
              is simply passed as is to DataFrame[filter], so use something
              that makes sense with a DataFrame.
            * figsize ((width, height)): figure size
            * kwds (dict): Keywords passed to plot

        """
        data = self.get_weights(backtest, filter)

        data.plot(figsize=figsize, **kwds)

    def get_security_weights(self, backtest=_DEFAULT_BACKTEST, filter=None):
        """

        :param backtest: (str, int) Backtest name or positional index (int).
                Stored names take precedence over positional indices; defaults
                to the first backtest.
        :param filter: (list, str) filter columns for specific columns. Filter
                is simply passed as is to DataFrame[filter], so use something
                that makes sense with a DataFrame.
        :return: (pd.DataFrame or pd.Series) Security weights for the selected backtest.
                A single column name returns a Series. A list of column names
                or no filter returns a DataFrame.
        """

        key = self._get_backtest(backtest)

        if filter is not None:
            data = self.backtests[key].security_weights[filter]
        else:
            data = self.backtests[key].security_weights

        return data

    def plot_security_weights(self, backtest=_DEFAULT_BACKTEST, filter=None, figsize=(15, 5), **kwds):
        """
        Plots the security weights of a given backtest over time.

        Args:
            * backtest (str, int): Backtest name or positional index (int).
                Stored names take precedence over positional indices; defaults
                to the first backtest.
            * filter (list, str): filter columns for specific columns. Filter
                is simply passed as is to DataFrame[filter], so use something
                that makes sense with a DataFrame.
            * figsize ((width, height)): figure size
            * kwds (dict): Keywords passed to plot

        """
        data = self.get_security_weights(backtest, filter)

        data.plot(figsize=figsize, **kwds)

    def plot_histogram(self, backtest=_DEFAULT_BACKTEST, **kwds):
        """
        Plots the return histogram of a given backtest over time.

        Args:
            * backtest (str, int): Backtest name or positional index (int).
                Stored names take precedence over positional indices; defaults
                to the first backtest.
            * kwds (dict): Keywords passed to plot_histogram

        """
        key = self._get_backtest(backtest)
        self[key].plot_histogram(**kwds)

    def _get_backtest(self, backtest):
        if backtest is _DEFAULT_BACKTEST:
            return self.backtest_list[0].name

        # An integer matching a stored name wins over positional lookup.
        if isinstance(backtest, numbers.Integral) and backtest not in self.backtests:
            return self.backtest_list[backtest].name

        # default case assume ok
        return backtest

    def get_transactions(self, strategy_name=None):
        """
        Helper function that returns the transactions in the following format:

            Date, Security | quantity, price

        The result is a MultiIndex DataFrame.

        Args:
            * strategy_name (str): If none, it will take the first backtest's
              strategy (self.backtest_list[0].name)

        """
        if strategy_name is None:
            strategy_name = self.backtest_list[0].name

        # extract strategy given strategy_name
        return self.backtests[strategy_name].strategy.get_transactions()


class RandomBenchmarkResult(Result):
    """
    RandomBenchmarkResult expands on Result to add methods specific
    to random strategy benchmarking.

    Args:
        * backtests (list): List of backtests

    Attributes:
        * base_name (str): Name of backtest being benchmarked
        * r_stats (DataFrame): Current stats for random strategies
        * b_stats (Series): Current stats for benchmarked strategy

    """

    def __init__(self, *backtests):
        # GroupStats refreshes during construction, but must own empty-input rejection.
        if backtests:
            self.base_name = backtests[0].name
        super().__init__(*backtests)

    def _update_stats(self):
        super()._update_stats()
        # GroupStats uses this hook during construction and date/risk-free updates.
        self.r_stats = self.stats.drop(self.base_name, axis=1)
        self.b_stats = self.stats[self.base_name]

    def plot_histogram(self, statistic="monthly_sharpe", figsize=(15, 5), title=None, bins=20, **kwargs):
        """
        Plots the distribution of a given statistic. The histogram
        represents the distribution of the random strategies' statistic
        and the line across the bars marks the benchmarked strategy's
        statistic.

        This helps you determine if your strategy is statistically 'better'
        than the random versions. Cumulative histograms show cumulative
        probability and omit the density curve. The KDE curve is also omitted
        when the nonmissing random statistics have only one distinct value.

        Args:
            * statistic (str): Statistic - any numeric statistic in
              Result is valid.
            * figsize ((x, y)): Figure size
            * title (str): Chart title
            * bins (int): Number of bins
            * kwargs (dict): Passed to pandas hist function.

        """
        if statistic not in self.r_stats.index:
            raise ValueError("Invalid statistic. Valid statisticsare the statistics in self.stats")

        if title is None:
            title = f"{statistic} histogram"

        if kwargs.get("ax") is None:
            plt.figure(figsize=figsize)
        elif kwargs.get("by") is None:
            # pandas' ungrouped histogram requires the axes' figure explicitly.
            kwargs.setdefault("figure", kwargs["ax"].get_figure())

        ser = self.r_stats.loc[statistic]

        ax = ser.hist(bins=bins, figsize=figsize, density=True, **kwargs)
        ax.set_title(title)
        distinct_count = ser.nunique()
        cumulative = kwargs.get("cumulative") and distinct_count
        horizontal = kwargs.get("orientation") == "horizontal"
        marker = ax.axhline if horizontal else ax.axvline
        marker(self.b_stats[statistic], linewidth=4, color="r")
        if cumulative:
            if horizontal:
                ax.set_xlabel("Cumulative probability")
            else:
                ax.set_ylabel("Cumulative probability")
        elif horizontal:
            ax.set_xlabel("Density")
            if distinct_count != 1:
                # pandas draws KDEs vertically. Keep the histogram's data limits
                # and extend them with the curve in its final orientation.
                limits = ax.dataLim.frozen()
                ylabel = ax.get_ylabel()
                ser.plot(kind="kde", ax=ax)
                line = ax.lines[-1]
                line.set_data(line.get_ydata(), line.get_xdata())
                ax.set_ylabel(ylabel)
                ax.dataLim = limits
                ax.update_datalim(line.get_xydata())
                ax.autoscale_view()
        # Singleton/constant samples have no KDE; leave empty-sample handling to pandas.
        elif distinct_count != 1:
            ser.plot(kind="kde", ax=ax)


class RenormalizedFixedIncomeResult(Result):
    """
    A new result type to help compare results generated from
    :class:`FixedIncomeStrategy <bt.core.FixedIncomeStrategy>`.
    Recall that in a fixed income strategy, the normalized prices are computed
    using additive returns expressed as a percentage of current outstanding
    notional (i.e. fixed-notional equivalent).
    In strategies where the notional is varying, this may lead to counter-
    intuitive results because the different terms in the sum are being scaled by
    different notionals in the denominator (i.e. price could be below par, but
    overall change in value is positive).

    This class provides a way to "renormalize" the results with a different
    denominator value or series, i.e. using max or average notional exposure,
    or the risk exposure of the strategy.

    Args:
        * normalizing_value: finite, non-zero float, pd.Series, or dict thereof
            (by strategy name). Series values are aligned to the strategy
            history and must cover every date after the initial price.
        * backtests (list): List of backtests (i.e. from Result.backtest_list)

    Raises:
        * ValueError: If an applicable normalizing value is missing, zero, or
            non-finite.
    """

    def __init__(self, normalizing_value, *backtests):
        for backtest in backtests:
            _raise_if_incomplete(backtest)
            if not backtest.strategy.fixed_income:
                raise ValueError(f"Cannot apply RenormalizedFixedIncomeResult because backtest {backtest.name} is not on a fixed income strategy")
        if not isinstance(normalizing_value, dict):
            normalizing_value = {x.name: normalizing_value for x in backtests}
        tmp = []
        for backtest in backtests:
            prices = self._price(backtest.strategy, normalizing_value[backtest.name])
            if backtest._stat_prices is not None:
                prices = prices.reindex(backtest._stat_prices.index)
            tmp.append(pd.DataFrame({backtest.name: prices}))
        super(Result, self).__init__(*tmp)
        self.backtest_list = backtests
        self.backtests = {x.name: x for x in backtests}

    def _price(self, s, v):
        """
        Compute the new price series from the strategy (s) and the
        normalizing value (v)
        """
        # Compute additive returns net of flows
        returns = s.values.diff() - s.flows

        # Align labels before validation so extra dates cannot become price observations.
        if isinstance(v, pd.Series) and not v.index.equals(returns.index):
            v = v.reindex(returns.index)

        # The first diff is the PAR bootstrap; every later denominator is required.
        values = np.asarray(v)
        if len(returns) <= 1:
            applicable_values = np.asarray([], dtype=float)
        elif values.ndim == 0:
            applicable_values = values.reshape(1)
        else:
            applicable_values = values[1:]
        try:
            applicable_values = np.asarray(applicable_values, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"normalizing_value for strategy {s.name!r} must contain finite, non-zero values for every date after the initial price") from exc
        if not np.isfinite(applicable_values).all() or (applicable_values == 0).any():
            raise ValueError(f"normalizing_value for strategy {s.name!r} must contain finite, non-zero values for every date after the initial price")

        increments = returns / v
        if isinstance(increments.dtype, pd.api.extensions.ExtensionDtype):
            # Dense floats avoid pandas 1 nullable cumsum propagating the initial NaN and unsupported sparse cumsum.
            increments = pd.Series(increments.to_numpy(dtype=float, na_value=np.nan), index=returns.index)
        prices = bt.core.PAR * (1.0 + increments.cumsum())
        prices.iloc[0] = bt.core.PAR
        return prices
