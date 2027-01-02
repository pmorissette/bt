# Fixed Income Examples

This example notebook illustrates some of the more sophisticated functionality of the package, especially related to fixed income securities and strategies.
For fixed income strategies:

- capital allocations are not necessary, and initial capital is not used
- bankruptcy is disabled (as money can always be borrowed at some rate, potentially represented as another asset)
- weights are based off notional_value rather than value. For fixed income securities, notional value is just the position. For non-fixed income securities (i.e. equities), it is the market value of the position.
- strategy notional_value is always positive, equal to the sum of the magnitudes of the notional values of all its children
- strategy price is computed from additive PNL returns per unit of notional_value, with a reference price of PAR
- "rebalancing" the portfolio adjusts notionals rather than capital allocations based on weights

Further to the above characteristics of fixed income strategies, we also demonstrate the usage of the following features which arise in these types of use case:

- Coupon paying securities (i.e. bonds)
- Handing of security lifecycle such as new issues and maturity
- Usage of "On-The-Run" instruments, and rolling of positions into the "new" on-the-run security at pre-defined times
- Risk tracking/aggregation and hedging from pre-computed risk per unit notional

The notebook contains the following parts:

0. **Setup**

1. **Market data generation**

   1. Rolling series of government bonds
   1. Corporate bonds with spreads driven by a common factor and bond-specific shocks

1. **Example 1: Basic Strategies**

   1. Weigh all active corporate bond equally
   1. Add hedging of interest rates risk with the on-the-run government bond

1. **Example 2: Nested Strategies**

   1. One strategy buys the top N bonds, by yield
   1. Another strategy sells the bottom N bonds, by yield
   1. Parent strategy gives 50% weight to each of the above
   1. Hedge remaining interest-rate risk with the on-the-run government bond at monthly rebalances. Risk can drift between rebalances.

## Setup

```python
import bt
import pandas as pd
from pandas.tseries.frequencies import to_offset
import numpy as np
np.random.seed(1234)
%matplotlib inline
```

```python
# (Approximate) Price to yield calcs, and pvbp, for later use. Note we use clean price here.
def price_to_yield( p, ttm, coupon ):
    return ( coupon + (100. - p)/ttm ) / ( ( 100. + p)/2. ) * 100
def yield_to_price( y, ttm, coupon ):
    return (coupon + 100/ttm - 0.5 * y) / ( y/200 + 1/ttm)
def pvbp( y, ttm, coupon ):
    return (yield_to_price( y + 0.01, ttm, coupon ) - yield_to_price( y, ttm, coupon ))
```

```python
# Utility function to set data frame values to nan before the security has been issued or after it has matured
def censor( data, ref_data ):    
    for bond in data:
        data.loc[ (data.index > ref_data['mat_date'][bond]) | (data.index < ref_data['issue_date'][bond]), bond] = np.nan
    return data.astype(float).ffill(limit=1, axis=0)  # Bonds can mature between trading days.
```

```python
# Backtesting timeline setup
start_date = pd.Timestamp('2020-01-01')
end_date = pd.Timestamp('2022-01-01')
timeline = pd.date_range( start_date, end_date, freq='B')
```

## Market Data Generation

```python
# Government Bonds: Create synthetic data for a single series of rolling government bonds

# Reference Data
roll_freq = pd.offsets.QuarterEnd(startingMonth=12)
maturity = 10 
coupon = 2.0
roll_dates = pd.date_range( start_date, end_date+to_offset(roll_freq), freq=roll_freq) # Go one period beyond the end date to be safe
issue_dates = roll_dates - roll_dates.freq
mat_dates = issue_dates + pd.offsets.DateOffset(years=maturity)
series_name = 'govt_10Y'
names = pd.Series(mat_dates).apply( lambda x : 'govt_%s' % x.strftime('%Y_%m'))
# Build a time series of OTR
govt_otr = pd.DataFrame( [ [ name for name, roll_date in zip(names, roll_dates) if roll_date >=d ][0] for d in timeline ], 
                        index=timeline,
                        columns=[series_name])
# Create a data frame of reference data
govt_data = pd.DataFrame( {'mat_date':mat_dates, 'issue_date': issue_dates, 'roll_date':roll_dates}, index = names)
govt_data['coupon'] = coupon

# Create the "roll map"
govt_roll_map = govt_otr.copy()
govt_roll_map['target'] = govt_otr[series_name].shift(-1)
govt_roll_map = govt_roll_map[ govt_roll_map[series_name] != govt_roll_map['target']]
govt_roll_map['factor'] = 1.
govt_roll_map = govt_roll_map.reset_index().set_index(series_name).rename(columns={'index':'date'}).dropna()

# Market Data and Risk
govt_yield_initial = 2.0
govt_yield_vol = 1. 
govt_yield = pd.DataFrame( columns = govt_data.index, index=timeline )
govt_yield_ts = (govt_yield_initial + np.cumsum( np.random.normal( 0., govt_yield_vol/np.sqrt(252), len(timeline)))).reshape(-1,1)
govt_yield.loc[:,:] = govt_yield_ts

govt_mat = pd.DataFrame( columns = govt_data.index, index=timeline, data=pd.NA ).astype('datetime64[ns]')
govt_mat.loc[:,:] = govt_data['mat_date'].values.T
# Preserve the mean Gregorian year used by the former '1Y' duration.
year = pd.Timedelta(seconds=31556952)
govt_ttm = (govt_mat - timeline.values.reshape(-1,1))/year
govt_coupon = pd.DataFrame( columns = govt_data.index, index=timeline )
govt_coupon.loc[:,:] = govt_data['coupon'].values.T
govt_accrued = govt_coupon.multiply( timeline.to_series().diff()/year, axis=0 )
govt_accrued.iloc[0] = 0

govt_price = yield_to_price( govt_yield, govt_ttm, govt_coupon )
govt_price[ govt_ttm <= 0 ] = 100.
govt_price = censor(govt_price, govt_data) 
govt_pvbp = pvbp( govt_yield, govt_ttm, govt_coupon)
govt_pvbp[ govt_ttm <= 0 ] = 0.
govt_pvbp = censor(govt_pvbp, govt_data)
```

```python
# Corporate Bonds: Create synthetic data for a universe of corporate bonds

# Reference Data
n_corp = 50    # Number of corporate bonds to generate
avg_ttm = 10   # Average time to maturity, in years
coupon_mean = 5
coupon_std = 1.5
mat_dates = start_date + np.random.exponential(avg_ttm*365, n_corp).astype(int) * pd.offsets.Day()
issue_dates = np.minimum( mat_dates, end_date ) - np.random.exponential(avg_ttm*365, n_corp).astype(int) * pd.offsets.Day()
names = pd.Series( [ 'corp{:04d}'.format(i) for i in range(n_corp)])
coupons = np.random.normal( coupon_mean, coupon_std, n_corp ).round(3)
corp_data = pd.DataFrame( {'mat_date':mat_dates, 'issue_date': issue_dates, 'coupon':coupons}, index=names)

# Market Data and Risk
# Model: corporate yield = government yield + credit spread
# Model: credit spread changes = beta * common factor changes + idiosyncratic changes
corp_spread_initial = np.random.normal( 2, 1, len(corp_data) )
corp_betas_raw = np.random.normal( 1, 0.5, len(corp_data) )
corp_factor_vol = 0.5
corp_idio_vol = 0.5
corp_factor_ts = np.cumsum( np.random.normal( 0, corp_factor_vol/np.sqrt(252), len(timeline))).reshape(-1,1)
# Draw an independent shock for each bond on each business day.
corp_idio_ts = np.cumsum( np.random.normal( 0, corp_idio_vol/np.sqrt(252), (len(timeline), n_corp)), axis=0)
corp_spread = corp_spread_initial + np.multiply( corp_factor_ts, corp_betas_raw ) + corp_idio_ts
corp_yield = govt_yield_ts + corp_spread
corp_yield = pd.DataFrame(  columns = corp_data.index, index=timeline, data = corp_yield )

corp_mat = pd.DataFrame( columns = corp_data.index, index=timeline, data=start_date )
corp_mat.loc[:,:] = corp_data['mat_date'].values.T
corp_ttm = (corp_mat - timeline.values.reshape(-1,1))/year
corp_coupon = pd.DataFrame( columns = corp_data.index, index=timeline )
corp_coupon.loc[:,:] = corp_data['coupon'].values.T
corp_accrued = corp_coupon.multiply( timeline.to_series().diff()/year, axis=0 )
corp_accrued.iloc[0] = 0

corp_price = yield_to_price( corp_yield, corp_ttm, corp_coupon )
corp_price[ corp_ttm <= 0 ] = 100.
corp_price = censor(corp_price, corp_data)

corp_pvbp = pvbp( corp_yield, corp_ttm, corp_coupon)
corp_pvbp[ corp_ttm <= 0 ] = 0.
corp_pvbp = censor(corp_pvbp, corp_data)

bidoffer_bps = 5.
corp_bidoffer = -bidoffer_bps * corp_pvbp 

corp_betas = pd.DataFrame( columns = corp_data.index, index=timeline )
corp_betas.loc[:,:] = corp_betas_raw
corp_betas = censor(corp_betas, corp_data)
```

## Example 1: Basic Strategies

```python
# Set up a strategy and a backtest

# The goal here is to define an equal weighted portfolio of corporate bonds,
# and to hedge the rates risk with the rolling series of government bonds

# Define Algo Stacks as the various building blocks
# Note that the order in which we execute these is extremely important

lifecycle_stack = bt.core.AlgoStack(
    # Close any matured bond positions (including hedges)
    bt.algos.ClosePositionsAfterDates( 'maturity' ),    
    # Roll government bond positions into the On The Run
    bt.algos.RollPositionsAfterDates( 'govt_roll_map' ),
)
risk_stack = bt.AlgoStack(
    # Specify how frequently to calculate risk
    bt.algos.Or( [bt.algos.RunWeekly(), 
                  bt.algos.RunMonthly()] ),
    # Update the risk given any positions that have been put on so far in the current step
    bt.algos.UpdateRisk( 'pvbp', history=1),
    bt.algos.UpdateRisk( 'beta', history=1),  
)
hedging_stack = bt.AlgoStack(
    # Specify how frequently to hedge risk
    bt.algos.RunMonthly(),     
    # Select the "alias" for the on-the-run government bond...
    bt.algos.SelectThese( [series_name], include_no_data = True ),
    # ... and then resolve it to the underlying security for the given date
    bt.algos.ResolveOnTheRun( 'govt_otr' ),    
    # Hedge out the pvbp risk using the selected government bond
    bt.algos.HedgeRisks( ['pvbp']),
    # Need to update risk again after hedging so that it gets recorded correctly (post-hedges)
    bt.algos.UpdateRisk( 'pvbp', history=True),        
)
debug_stack = bt.core.AlgoStack(
    # Specify how frequently to display debug info
    bt.algos.RunMonthly(),  
    bt.algos.PrintInfo('Strategy {name} : {now}.\tNotional:  {_notl_value:0.0f},\t Value: {_value:0.0f},\t Price: {_price:0.4f}'),    
    bt.algos.PrintRisk('Risk: \tPVBP: {pvbp:0.0f},\t Beta: {beta:0.0f}'),
)
trading_stack =bt.core.AlgoStack(
         # Specify how frequently to rebalance the portfolio
         bt.algos.RunMonthly(),                           
         # Select instruments for rebalancing. Start with everything
         bt.algos.SelectAll(),        
         # Prevent matured/rolled instruments from coming back into the mix
         bt.algos.SelectActive(), 
         # Select only corp instruments
         bt.algos.SelectRegex( 'corp' ),
         # Specify how to weigh the securities
         bt.algos.WeighEqually(),
         # Set the target portfolio size
         bt.algos.SetNotional( 'notional_value' ), 
         # Rebalance the portfolio
         bt.algos.Rebalance()
)

govt_securities = [ bt.CouponPayingHedgeSecurity( name ) for name in govt_data.index]
corp_securities = [ bt.CouponPayingSecurity( name ) for name in corp_data.index ]
securities = govt_securities + corp_securities
base_strategy = bt.FixedIncomeStrategy('BaseStrategy', [ lifecycle_stack, bt.algos.Or( [trading_stack, risk_stack, debug_stack ] ) ], children = securities)
hedged_strategy = bt.FixedIncomeStrategy('HedgedStrategy', [ lifecycle_stack, bt.algos.Or( [trading_stack, risk_stack, hedging_stack, debug_stack ] ) ], children = securities)

#Collect all the data for the strategies

# Here we use clean prices as the data and accrued as the coupon. Could alternatively use dirty prices and cashflows.
data = pd.concat( [ govt_price, corp_price ], axis=1) / 100.  # Because we need prices per unit notional
additional_data = { 'coupons' : pd.concat([govt_accrued, corp_accrued], axis=1) / 100.,  
                   'bidoffer' : corp_bidoffer/100.,
                   'notional_value' : pd.Series( data=1e6, index=data.index ),
                   'maturity' : pd.concat([govt_data, corp_data], axis=0).rename(columns={"mat_date": "date"}),                   
                   'govt_roll_map' : govt_roll_map,
                   'govt_otr' : govt_otr,
                   'unit_risk' : {'pvbp' : pd.concat( [ govt_pvbp, corp_pvbp] ,axis=1)/100.,
                                  'beta' : corp_betas * corp_pvbp / 100.},
                  }
base_test = bt.Backtest( base_strategy, data, 'BaseBacktest', 
                initial_capital = 0,
                additional_data = additional_data )
hedge_test = bt.Backtest( hedged_strategy, data, 'HedgedBacktest', 
                initial_capital = 0,
                additional_data = additional_data)
out = bt.run( base_test, hedge_test )
```

```{code-block} text
---
class: pynb-result
---
Strategy BaseStrategy : 2020-01-01 00:00:00.	Notional:  1000000,	 Value: -1642,	 Price: 99.8358
Risk: 	PVBP: -657,	 Beta: -659
Strategy BaseStrategy : 2020-02-03 00:00:00.	Notional:  1000000,	 Value: 5882,	 Price: 100.5882
Risk: 	PVBP: -654,	 Beta: -655
Strategy BaseStrategy : 2020-03-02 00:00:00.	Notional:  1000000,	 Value: -957,	 Price: 99.9043
Risk: 	PVBP: -637,	 Beta: -638
Strategy BaseStrategy : 2020-04-01 00:00:00.	Notional:  1000000,	 Value: 7931,	 Price: 100.7931
Risk: 	PVBP: -636,	 Beta: -636
Strategy BaseStrategy : 2020-05-01 00:00:00.	Notional:  1000000,	 Value: -3878,	 Price: 99.6122
Risk: 	PVBP: -613,	 Beta: -613
Strategy BaseStrategy : 2020-06-01 00:00:00.	Notional:  1000000,	 Value: -9399,	 Price: 99.0601
Risk: 	PVBP: -597,	 Beta: -596
Strategy BaseStrategy : 2020-07-01 00:00:00.	Notional:  1000000,	 Value: 7785,	 Price: 100.8171
Risk: 	PVBP: -633,	 Beta: -630
Strategy BaseStrategy : 2020-08-03 00:00:00.	Notional:  1000000,	 Value: 6192,	 Price: 100.6578
Risk: 	PVBP: -616,	 Beta: -623
Strategy BaseStrategy : 2020-09-01 00:00:00.	Notional:  1000000,	 Value: 28717,	 Price: 102.9717
Risk: 	PVBP: -661,	 Beta: -667
Strategy BaseStrategy : 2020-10-01 00:00:00.	Notional:  1000000,	 Value: 58345,	 Price: 105.9716
Risk: 	PVBP: -709,	 Beta: -707
Strategy BaseStrategy : 2020-11-02 00:00:00.	Notional:  1000000,	 Value: 23413,	 Price: 102.4784
Risk: 	PVBP: -658,	 Beta: -666
Strategy BaseStrategy : 2020-12-01 00:00:00.	Notional:  1000000,	 Value: 3171,	 Price: 100.4541
Risk: 	PVBP: -627,	 Beta: -634
Strategy BaseStrategy : 2021-01-01 00:00:00.	Notional:  1000000,	 Value: 18170,	 Price: 101.9540
Risk: 	PVBP: -631,	 Beta: -637
Strategy BaseStrategy : 2021-02-01 00:00:00.	Notional:  1000000,	 Value: 22566,	 Price: 102.4296
Risk: 	PVBP: -640,	 Beta: -646
Strategy BaseStrategy : 2021-03-01 00:00:00.	Notional:  1000000,	 Value: 12534,	 Price: 101.3834
Risk: 	PVBP: -654,	 Beta: -631
Strategy BaseStrategy : 2021-04-01 00:00:00.	Notional:  1000000,	 Value: 15127,	 Price: 101.6426
Risk: 	PVBP: -646,	 Beta: -623
Strategy BaseStrategy : 2021-05-03 00:00:00.	Notional:  1000000,	 Value: 23177,	 Price: 102.4476
Risk: 	PVBP: -645,	 Beta: -625
Strategy BaseStrategy : 2021-06-01 00:00:00.	Notional:  1000000,	 Value: -7128,	 Price: 99.4171
Risk: 	PVBP: -606,	 Beta: -586
Strategy BaseStrategy : 2021-07-01 00:00:00.	Notional:  1000000,	 Value: -769,	 Price: 100.0531
Risk: 	PVBP: -602,	 Beta: -581
Strategy BaseStrategy : 2021-08-02 00:00:00.	Notional:  1000000,	 Value: 1754,	 Price: 100.3002
Risk: 	PVBP: -609,	 Beta: -588
Strategy BaseStrategy : 2021-09-01 00:00:00.	Notional:  1000000,	 Value: 7246,	 Price: 100.8495
Risk: 	PVBP: -600,	 Beta: -572
Strategy BaseStrategy : 2021-10-01 00:00:00.	Notional:  1000000,	 Value: 41667,	 Price: 104.2922
Risk: 	PVBP: -642,	 Beta: -612
Strategy BaseStrategy : 2021-11-01 00:00:00.	Notional:  1000000,	 Value: 36331,	 Price: 103.7586
Risk: 	PVBP: -627,	 Beta: -597
Strategy BaseStrategy : 2021-12-01 00:00:00.	Notional:  1000000,	 Value: 94185,	 Price: 109.7365
Risk: 	PVBP: -714,	 Beta: -680
Strategy HedgedStrategy : 2020-01-01 00:00:00.	Notional:  1000000,	 Value: -1642,	 Price: 99.8358
Risk: 	PVBP: 0,	 Beta: -659
Strategy HedgedStrategy : 2020-02-03 00:00:00.	Notional:  1000000,	 Value: 1345,	 Price: 100.1345
Risk: 	PVBP: 0,	 Beta: -655
Strategy HedgedStrategy : 2020-03-02 00:00:00.	Notional:  1000000,	 Value: 9039,	 Price: 100.9039
Risk: 	PVBP: -0,	 Beta: -638
Strategy HedgedStrategy : 2020-04-01 00:00:00.	Notional:  1000000,	 Value: 6385,	 Price: 100.6385
Risk: 	PVBP: -0,	 Beta: -636
Strategy HedgedStrategy : 2020-05-01 00:00:00.	Notional:  1000000,	 Value: 6777,	 Price: 100.6777
Risk: 	PVBP: -0,	 Beta: -613
Strategy HedgedStrategy : 2020-06-01 00:00:00.	Notional:  1000000,	 Value: 9680,	 Price: 100.9680
Risk: 	PVBP: -0,	 Beta: -596
Strategy HedgedStrategy : 2020-07-01 00:00:00.	Notional:  1000000,	 Value: 8498,	 Price: 100.8485
Risk: 	PVBP: -0,	 Beta: -630
Strategy HedgedStrategy : 2020-08-03 00:00:00.	Notional:  1000000,	 Value: 34572,	 Price: 103.4559
Risk: 	PVBP: 0,	 Beta: -623
Strategy HedgedStrategy : 2020-09-01 00:00:00.	Notional:  1000000,	 Value: 38273,	 Price: 103.8347
Risk: 	PVBP: 0,	 Beta: -667
Strategy HedgedStrategy : 2020-10-01 00:00:00.	Notional:  1000000,	 Value: 36276,	 Price: 103.6270
Risk: 	PVBP: -0,	 Beta: -707
Strategy HedgedStrategy : 2020-11-02 00:00:00.	Notional:  1000000,	 Value: 32210,	 Price: 103.2205
Risk: 	PVBP: 0,	 Beta: -666
Strategy HedgedStrategy : 2020-12-01 00:00:00.	Notional:  1000000,	 Value: 33297,	 Price: 103.3291
Risk: 	PVBP: 0,	 Beta: -634
Strategy HedgedStrategy : 2021-01-01 00:00:00.	Notional:  1000000,	 Value: 42225,	 Price: 104.2219
Risk: 	PVBP: -0,	 Beta: -637
Strategy HedgedStrategy : 2021-02-01 00:00:00.	Notional:  1000000,	 Value: 56170,	 Price: 105.6445
Risk: 	PVBP: 0,	 Beta: -646
Strategy HedgedStrategy : 2021-03-01 00:00:00.	Notional:  1000000,	 Value: 61123,	 Price: 106.1218
Risk: 	PVBP: 0,	 Beta: -631
Strategy HedgedStrategy : 2021-04-01 00:00:00.	Notional:  1000000,	 Value: 69444,	 Price: 106.9540
Risk: 	PVBP: -0,	 Beta: -623
Strategy HedgedStrategy : 2021-05-03 00:00:00.	Notional:  1000000,	 Value: 88081,	 Price: 108.8177
Risk: 	PVBP: -0,	 Beta: -625
Strategy HedgedStrategy : 2021-06-01 00:00:00.	Notional:  1000000,	 Value: 77864,	 Price: 107.7959
Risk: 	PVBP: -0,	 Beta: -586
Strategy HedgedStrategy : 2021-07-01 00:00:00.	Notional:  1000000,	 Value: 65869,	 Price: 106.5964
Risk: 	PVBP: 0,	 Beta: -581
Strategy HedgedStrategy : 2021-08-02 00:00:00.	Notional:  1000000,	 Value: 73389,	 Price: 107.3608
Risk: 	PVBP: 0,	 Beta: -588
Strategy HedgedStrategy : 2021-09-01 00:00:00.	Notional:  1000000,	 Value: 59194,	 Price: 105.9414
Risk: 	PVBP: -0,	 Beta: -572
Strategy HedgedStrategy : 2021-10-01 00:00:00.	Notional:  1000000,	 Value: 76998,	 Price: 107.7179
Risk: 	PVBP: 0,	 Beta: -612
Strategy HedgedStrategy : 2021-11-01 00:00:00.	Notional:  1000000,	 Value: 70100,	 Price: 107.0281
Risk: 	PVBP: -0,	 Beta: -597
Strategy HedgedStrategy : 2021-12-01 00:00:00.	Notional:  1000000,	 Value: 79176,	 Price: 108.0006
Risk: 	PVBP: -0,	 Beta: -680

```

```python
# Extract Tear Sheet for base backtest
stats = out['BaseBacktest']
stats.display()
```

```{code-block} text
---
class: pynb-result
---
Stats for BaseBacktest from 2019-12-31 00:00:00 - 2021-12-31 00:00:00
Annual risk-free rate considered: 0.00%
Summary:
Total Return      Sharpe  CAGR    Max Drawdown
--------------  --------  ------  --------------
7.14%               0.53  3.50%   -7.69%

Annualized Returns:
mtd     3m     6m     ytd    1y     3y    5y    10y    incep.
------  -----  -----  -----  -----  ----  ----  -----  --------
-2.62%  2.03%  7.26%  5.00%  5.00%  -     -     -      3.50%

Periodic:
        daily    monthly    yearly
------  -------  ---------  --------
sharpe  0.53     0.50       1.67
mean    3.54%    3.72%      3.52%
vol     6.69%    7.50%      2.10%
skew    0.07     0.31       -
kurt    0.54     0.64       -
best    1.41%    5.73%      5.00%
worst   -1.25%   -3.48%     2.03%

Drawdowns:
max     avg       # days
------  ------  --------
-7.69%  -1.36%     40.88

Misc:
---------------  -------
avg. up month    1.55%
avg. down month  -1.76%
up year %        100.00%
12m up %         61.54%
---------------  -------

```

```python
# Extract Tear Sheet for hedged backtest
stats = out['HedgedBacktest']
stats.display()
```

```{code-block} text
---
class: pynb-result
---
Stats for HedgedBacktest from 2019-12-31 00:00:00 - 2021-12-31 00:00:00
Annual risk-free rate considered: 0.00%
Summary:
Total Return      Sharpe  CAGR    Max Drawdown
--------------  --------  ------  --------------
8.16%               1.25  4.00%   -2.84%

Annualized Returns:
mtd    3m     6m     ytd    1y     3y    5y    10y    incep.
-----  -----  -----  -----  -----  ----  ----  -----  --------
0.10%  0.16%  1.26%  3.82%  3.82%  -     -     -      4.00%

Periodic:
        daily    monthly    yearly
------  -------  ---------  --------
sharpe  1.25     1.18       15.81
mean    3.83%    3.98%      4.00%
vol     3.06%    3.38%      0.25%
skew    -0.07    0.40       -
kurt    0.04     -0.31      -
best    0.59%    2.51%      4.18%
worst   -0.53%   -1.24%     3.82%

Drawdowns:
max     avg       # days
------  ------  --------
-2.84%  -0.47%     24.52

Misc:
---------------  -------
avg. up month    0.86%
avg. down month  -0.72%
up year %        100.00%
12m up %         100.00%
---------------  -------

```

```python
# Total PNL time series values
pd.DataFrame( {'base':base_test.strategy.values, 'hedged':hedge_test.strategy.values} ).plot();
```

```{image} _static/Fixed_Income_13_0.png
---
class: pynb
width: 582px
height: 432px
---
```

```python
# Total risk time series values
pd.DataFrame( {'base_pvbp':base_test.strategy.risks['pvbp'], 
               'hedged_pvbp':hedge_test.strategy.risks['pvbp'],
               'beta':hedge_test.strategy.risks['beta']} ).dropna().plot();
```

```{image} _static/Fixed_Income_14_0.png
---
class: pynb
width: 564px
height: 397px
---
```

```python
# Total bid/offer paid (same for both strategies)
pd.DataFrame({'base': base_test.strategy.bidoffers_paid,
              'hedged': hedge_test.strategy.bidoffers_paid}).cumsum().dropna().plot(ylabel='Cumulative bid/offer paid');
```

```{image} _static/Fixed_Income_15_0.png
---
class: pynb
width: 581px
height: 432px
---
```

## Example 2: Nested Strategies

```python
# Set up a more complex strategy and a backtest

# The goal of the more complex strategy is to define two sub-strategies of corporate bonds
# - Highest yield bonds
# - Lowest yield bonds
# Then we will go long the high yield bonds, short the low yield bonds in equal weight
# Lastly we will hedge the rates risk with the government bond

govt_securities = [ bt.CouponPayingHedgeSecurity( name ) for name in govt_data.index]
corp_securities = [ bt.CouponPayingSecurity( name ) for name in corp_data.index ]

def get_algos( n, sort_descending ):
    ''' Helper function to return the algos for long or short portfolio, based on top n yields'''
    return [
        # Close any matured bond positions
        bt.algos.ClosePositionsAfterDates( 'corp_maturity' ),
        # Specify how frequenty to rebalance 
        bt.algos.RunMonthly(),                     
        # Select instruments for rebalancing. Start with everything
        bt.algos.SelectAll(),        
        # Prevent matured/rolled instruments from coming back into the mix
        bt.algos.SelectActive(), 
        # Set the stat to be used for selection
        bt.algos.SetStat( 'corp_yield' ),
        # Select the top N yielding bonds
        bt.algos.SelectN( n, sort_descending, filter_selected=True ),
        # Specify how to weigh the securities
        bt.algos.WeighEqually(),
        bt.algos.ScaleWeights(1. if sort_descending else -1.), # Determine long/short
        # Set the target portfolio size
        bt.algos.SetNotional( 'notional_value' ), 
        # Rebalance the portfolio
        bt.algos.Rebalance(),     
    ]
bottom_algos = []
top_strategy = bt.FixedIncomeStrategy('TopStrategy', get_algos( 10, True ), children = corp_securities)
bottom_strategy = bt.FixedIncomeStrategy('BottomStrategy',get_algos( 10, False ), children = corp_securities)

risk_stack = bt.AlgoStack(
    # Specify how frequently to calculate risk
    bt.algos.Or( [bt.algos.RunWeekly(), 
                  bt.algos.RunMonthly()] ),
    # Update the risk given any positions that have been put on so far in the current step
    bt.algos.UpdateRisk( 'pvbp', history=2),
    bt.algos.UpdateRisk( 'beta', history=2),  
)
hedging_stack = bt.AlgoStack(
    # Close any matured hedge positions (including hedges)
    bt.algos.ClosePositionsAfterDates( 'govt_maturity' ),
    # Roll government bond positions into the On The Run
    bt.algos.RollPositionsAfterDates( 'govt_roll_map' ),
    # Specify how frequently to hedge risk
    bt.algos.RunMonthly(),     
    # Select the "alias" for the on-the-run government bond...
    bt.algos.SelectThese( [series_name], include_no_data = True ),
    # ... and then resolve it to the underlying security for the given date
    bt.algos.ResolveOnTheRun( 'govt_otr' ),    
    # Hedge out the pvbp risk using the selected government bond
    bt.algos.HedgeRisks( ['pvbp']),
    # Need to update risk again after hedging so that it gets recorded correctly (post-hedges)
    bt.algos.UpdateRisk( 'pvbp', history=2),        
)
debug_stack = bt.core.AlgoStack(
    # Specify how frequently to display debug info
    bt.algos.RunMonthly(),  
    bt.algos.PrintInfo('{now}: End   {name}\tNotional:  {_notl_value:0.0f},\t Value: {_value:0.0f},\t Price: {_price:0.4f}'),    
    bt.algos.PrintRisk('Risk: \tPVBP: {pvbp:0.0f},\t Beta: {beta:0.0f}'),
)
trading_stack =bt.core.AlgoStack(    
    # Specify how frequently to rebalance the portfolio of sub-strategies
    bt.algos.RunOnce(),     
    # Specify how to weigh the sub-strategies
    bt.algos.WeighSpecified( TopStrategy=0.5, BottomStrategy=-0.5),
    # Rebalance the portfolio
    bt.algos.Rebalance()
)
        
children = [ top_strategy, bottom_strategy ] + govt_securities
base_strategy = bt.FixedIncomeStrategy('BaseStrategy', [ bt.algos.Or( [trading_stack, risk_stack, debug_stack ] ) ], children = children)
hedged_strategy = bt.FixedIncomeStrategy('HedgedStrategy', [ bt.algos.Or( [trading_stack, risk_stack, hedging_stack, debug_stack ] ) ], children = children)

# Here we use clean prices as the data and accrued as the coupon. Could alternatively use dirty prices and cashflows.
data = pd.concat( [ govt_price, corp_price ], axis=1) / 100.  # Because we need prices per unit notional
additional_data = { 'coupons' : pd.concat([govt_accrued, corp_accrued], axis=1) / 100., # Because we need coupons per unit notional                    
                   'notional_value' : pd.Series( data=1e6, index=data.index ),
                   'govt_maturity' : govt_data.rename(columns={"mat_date": "date"}),
                   'corp_maturity' : corp_data.rename(columns={"mat_date": "date"}),
                   'govt_roll_map' : govt_roll_map,
                   'govt_otr' : govt_otr,
                   'corp_yield' : corp_yield,
                   'unit_risk' : {'pvbp' : pd.concat( [ govt_pvbp, corp_pvbp] ,axis=1)/100.,
                                  'beta' : corp_betas * corp_pvbp / 100.},
                  }
base_test = bt.Backtest( base_strategy, data, 'BaseBacktest', 
                initial_capital = 0,
                additional_data = additional_data)
hedge_test = bt.Backtest( hedged_strategy, data, 'HedgedBacktest', 
                initial_capital = 0,
                additional_data = additional_data)
out = bt.run( base_test, hedge_test )
```

```{code-block} text
---
class: pynb-result
---
2020-01-01 00:00:00: End   BaseStrategy	Notional:  0,	 Value: 0,	 Price: 100.0000
Risk: 	PVBP: 0,	 Beta: 0
2020-02-03 00:00:00: End   BaseStrategy	Notional:  2000000,	 Value: -975,	 Price: 99.9512
Risk: 	PVBP: 59,	 Beta: 46
2020-03-02 00:00:00: End   BaseStrategy	Notional:  2000000,	 Value: -843,	 Price: 99.9579
Risk: 	PVBP: 107,	 Beta: 100
2020-04-01 00:00:00: End   BaseStrategy	Notional:  2000000,	 Value: 3918,	 Price: 100.1959
Risk: 	PVBP: 20,	 Beta: 24
2020-05-01 00:00:00: End   BaseStrategy	Notional:  2000000,	 Value: 9053,	 Price: 100.4526
Risk: 	PVBP: 57,	 Beta: 44
2020-06-01 00:00:00: End   BaseStrategy	Notional:  2000000,	 Value: 7152,	 Price: 100.3576
Risk: 	PVBP: 60,	 Beta: 41
2020-07-01 00:00:00: End   BaseStrategy	Notional:  1800000,	 Value: 7154,	 Price: 100.3680
Risk: 	PVBP: 62,	 Beta: 44
2020-08-03 00:00:00: End   BaseStrategy	Notional:  2000000,	 Value: 11645,	 Price: 100.5925
Risk: 	PVBP: -121,	 Beta: -147
2020-09-01 00:00:00: End   BaseStrategy	Notional:  1800000,	 Value: 14006,	 Price: 100.7196
Risk: 	PVBP: -117,	 Beta: -62
2020-10-01 00:00:00: End   BaseStrategy	Notional:  1900000,	 Value: 8387,	 Price: 100.4236
Risk: 	PVBP: -15,	 Beta: 54
2020-11-02 00:00:00: End   BaseStrategy	Notional:  2000000,	 Value: 17918,	 Price: 100.9002
Risk: 	PVBP: 111,	 Beta: 214
2020-12-01 00:00:00: End   BaseStrategy	Notional:  2000000,	 Value: 22237,	 Price: 101.1162
Risk: 	PVBP: 19,	 Beta: 83
2021-01-01 00:00:00: End   BaseStrategy	Notional:  2000000,	 Value: 26774,	 Price: 101.3430
Risk: 	PVBP: -18,	 Beta: 108
2021-02-01 00:00:00: End   BaseStrategy	Notional:  1900000,	 Value: 21009,	 Price: 101.0516
Risk: 	PVBP: 7,	 Beta: 149
2021-03-01 00:00:00: End   BaseStrategy	Notional:  1900000,	 Value: 20516,	 Price: 101.0315
Risk: 	PVBP: -52,	 Beta: 117
2021-04-01 00:00:00: End   BaseStrategy	Notional:  2000000,	 Value: 28288,	 Price: 101.4201
Risk: 	PVBP: 49,	 Beta: 104
2021-05-03 00:00:00: End   BaseStrategy	Notional:  2000000,	 Value: 33432,	 Price: 101.6773
Risk: 	PVBP: -136,	 Beta: -116
2021-06-01 00:00:00: End   BaseStrategy	Notional:  2000000,	 Value: 41621,	 Price: 102.0868
Risk: 	PVBP: 90,	 Beta: 190
2021-07-01 00:00:00: End   BaseStrategy	Notional:  2000000,	 Value: 49199,	 Price: 102.4657
Risk: 	PVBP: 73,	 Beta: 164
2021-08-02 00:00:00: End   BaseStrategy	Notional:  1900000,	 Value: 59271,	 Price: 102.9861
Risk: 	PVBP: -38,	 Beta: -5
2021-09-01 00:00:00: End   BaseStrategy	Notional:  2000000,	 Value: 64219,	 Price: 103.2335
Risk: 	PVBP: 56,	 Beta: 54
2021-10-01 00:00:00: End   BaseStrategy	Notional:  1900000,	 Value: 60533,	 Price: 103.0452
Risk: 	PVBP: 67,	 Beta: 67
2021-11-01 00:00:00: End   BaseStrategy	Notional:  2000000,	 Value: 66319,	 Price: 103.3344
Risk: 	PVBP: 23,	 Beta: 28
2021-12-01 00:00:00: End   BaseStrategy	Notional:  1900000,	 Value: 46301,	 Price: 102.2952
Risk: 	PVBP: 253,	 Beta: 210
2020-01-01 00:00:00: End   HedgedStrategy	Notional:  0,	 Value: 0,	 Price: 100.0000
Risk: 	PVBP: 0,	 Beta: 0
2020-02-03 00:00:00: End   HedgedStrategy	Notional:  2000000,	 Value: -975,	 Price: 99.9512
Risk: 	PVBP: 0,	 Beta: 46
2020-03-02 00:00:00: End   HedgedStrategy	Notional:  2000000,	 Value: -2148,	 Price: 99.8926
Risk: 	PVBP: 0,	 Beta: 100
2020-04-01 00:00:00: End   HedgedStrategy	Notional:  2000000,	 Value: 4544,	 Price: 100.2272
Risk: 	PVBP: 0,	 Beta: 24
2020-05-01 00:00:00: End   HedgedStrategy	Notional:  2000000,	 Value: 9295,	 Price: 100.4647
Risk: 	PVBP: 0,	 Beta: 44
2020-06-01 00:00:00: End   HedgedStrategy	Notional:  2000000,	 Value: 6605,	 Price: 100.3302
Risk: 	PVBP: 0,	 Beta: 41
2020-07-01 00:00:00: End   HedgedStrategy	Notional:  1800000,	 Value: 8444,	 Price: 100.4371
Risk: 	PVBP: 0,	 Beta: 44
2020-08-03 00:00:00: End   HedgedStrategy	Notional:  2000000,	 Value: 10221,	 Price: 100.5259
Risk: 	PVBP: 0,	 Beta: -147
2020-09-01 00:00:00: End   HedgedStrategy	Notional:  1800000,	 Value: 8875,	 Price: 100.4558
Risk: 	PVBP: -0,	 Beta: -62
2020-10-01 00:00:00: End   HedgedStrategy	Notional:  1900000,	 Value: -2330,	 Price: 99.8722
Risk: 	PVBP: 0,	 Beta: 54
2020-11-02 00:00:00: End   HedgedStrategy	Notional:  2000000,	 Value: 7866,	 Price: 100.3820
Risk: 	PVBP: 0,	 Beta: 214
2020-12-01 00:00:00: End   HedgedStrategy	Notional:  2000000,	 Value: 8601,	 Price: 100.4188
Risk: 	PVBP: 0,	 Beta: 83
2021-01-01 00:00:00: End   HedgedStrategy	Notional:  2000000,	 Value: 13318,	 Price: 100.6546
Risk: 	PVBP: 0,	 Beta: 108
2021-02-01 00:00:00: End   HedgedStrategy	Notional:  1900000,	 Value: 7829,	 Price: 100.3767
Risk: 	PVBP: 0,	 Beta: 149
2021-03-01 00:00:00: End   HedgedStrategy	Notional:  1900000,	 Value: 7171,	 Price: 100.3481
Risk: 	PVBP: 0,	 Beta: 117
2021-04-01 00:00:00: End   HedgedStrategy	Notional:  2000000,	 Value: 15399,	 Price: 100.7595
Risk: 	PVBP: 0,	 Beta: 104
2021-05-03 00:00:00: End   HedgedStrategy	Notional:  2000000,	 Value: 19742,	 Price: 100.9767
Risk: 	PVBP: 0,	 Beta: -116
2021-06-01 00:00:00: End   HedgedStrategy	Notional:  2000000,	 Value: 32171,	 Price: 101.5981
Risk: 	PVBP: 0,	 Beta: 190
2021-07-01 00:00:00: End   HedgedStrategy	Notional:  2000000,	 Value: 42478,	 Price: 102.1135
Risk: 	PVBP: 0,	 Beta: 164
2021-08-02 00:00:00: End   HedgedStrategy	Notional:  1900000,	 Value: 51944,	 Price: 102.6014
Risk: 	PVBP: -0,	 Beta: -5
2021-09-01 00:00:00: End   HedgedStrategy	Notional:  2000000,	 Value: 55676,	 Price: 102.7880
Risk: 	PVBP: 0,	 Beta: 54
2021-10-01 00:00:00: End   HedgedStrategy	Notional:  1900000,	 Value: 53540,	 Price: 102.6776
Risk: 	PVBP: -0,	 Beta: 67
2021-11-01 00:00:00: End   HedgedStrategy	Notional:  2000000,	 Value: 59487,	 Price: 102.9750
Risk: 	PVBP: -0,	 Beta: 28
2021-12-01 00:00:00: End   HedgedStrategy	Notional:  1900000,	 Value: 41227,	 Price: 102.0271
Risk: 	PVBP: 0,	 Beta: 210

```

```python
# Total PNL time series values
pd.DataFrame( {'base':base_test.strategy.values, 
               'hedged':hedge_test.strategy.values,
               'top':base_test.strategy['TopStrategy'].values,
               'bottom':base_test.strategy['BottomStrategy'].values}
            ).plot();
```

```{image} _static/Fixed_Income_18_0.png
---
class: pynb
width: 582px
height: 434px
---
```

```python
# Total pvbp time series values
pd.DataFrame( {'base':base_test.strategy.risks['pvbp'], 
               'hedged':hedge_test.strategy.risks['pvbp'],
               'top':base_test.strategy['TopStrategy'].risks['pvbp'],
               'bottom':base_test.strategy['BottomStrategy'].risks['pvbp']} 
            ).dropna().plot();
```

```{image} _static/Fixed_Income_19_0.png
---
class: pynb
width: 564px
height: 397px
---
```

```python
# Total beta time series values
pd.DataFrame( {'base':base_test.strategy.risks['beta'], 
               'hedged':hedge_test.strategy.risks['beta'],
               'top':base_test.strategy['TopStrategy'].risks['beta'],
               'bottom':base_test.strategy['BottomStrategy'].risks['beta']} 
            ).dropna().plot();
```

```{image} _static/Fixed_Income_20_0.png
---
class: pynb
width: 564px
height: 397px
---
```

```python
# "Price" time series values
pd.DataFrame( {'base':base_test.strategy.prices, 
               'hedged':hedge_test.strategy.prices,
               'top':base_test.strategy['TopStrategy'].prices,
               'bottom':base_test.strategy['BottomStrategy'].prices}
            ).plot();
```

```{image} _static/Fixed_Income_21_0.png
---
class: pynb
width: 565px
height: 432px
---
```

```python
# Show transactions
out.get_transactions('HedgedBacktest').head(20)
```

<div class="pynb-result">
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

```
.dataframe tbody tr th {
    vertical-align: top;
}

.dataframe thead th {
    text-align: right;
}
```

</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th></th>
      <th>price</th>
      <th>quantity</th>
    </tr>
    <tr>
      <th>Date</th>
      <th>Security</th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th rowspan="20" valign="top">2020-01-01</th>
      <th>corp0000</th>
      <td>1.009697</td>
      <td>-100000.0</td>
    </tr>
    <tr>
      <th>corp0001</th>
      <td>0.991338</td>
      <td>100000.0</td>
    </tr>
    <tr>
      <th>corp0002</th>
      <td>1.016239</td>
      <td>-100000.0</td>
    </tr>
    <tr>
      <th>corp0005</th>
      <td>1.035342</td>
      <td>-100000.0</td>
    </tr>
    <tr>
      <th>corp0009</th>
      <td>1.013186</td>
      <td>100000.0</td>
    </tr>
    <tr>
      <th>corp0015</th>
      <td>0.846793</td>
      <td>100000.0</td>
    </tr>
    <tr>
      <th>corp0017</th>
      <td>1.017761</td>
      <td>-100000.0</td>
    </tr>
    <tr>
      <th>corp0018</th>
      <td>1.008529</td>
      <td>100000.0</td>
    </tr>
    <tr>
      <th>corp0019</th>
      <td>0.908646</td>
      <td>100000.0</td>
    </tr>
    <tr>
      <th>corp0023</th>
      <td>1.21277</td>
      <td>100000.0</td>
    </tr>
    <tr>
      <th>corp0024</th>
      <td>1.093793</td>
      <td>-100000.0</td>
    </tr>
    <tr>
      <th>corp0025</th>
      <td>1.049993</td>
      <td>-100000.0</td>
    </tr>
    <tr>
      <th>corp0030</th>
      <td>0.880586</td>
      <td>100000.0</td>
    </tr>
    <tr>
      <th>corp0032</th>
      <td>1.083308</td>
      <td>-100000.0</td>
    </tr>
    <tr>
      <th>corp0035</th>
      <td>0.996164</td>
      <td>100000.0</td>
    </tr>
    <tr>
      <th>corp0036</th>
      <td>1.069001</td>
      <td>-100000.0</td>
    </tr>
    <tr>
      <th>corp0037</th>
      <td>0.992132</td>
      <td>100000.0</td>
    </tr>
    <tr>
      <th>corp0044</th>
      <td>0.959366</td>
      <td>100000.0</td>
    </tr>
    <tr>
      <th>corp0048</th>
      <td>0.981242</td>
      <td>-100000.0</td>
    </tr>
    <tr>
      <th>corp0049</th>
      <td>1.017701</td>
      <td>-100000.0</td>
    </tr>
  </tbody>
</table>
</div>

```python

```
