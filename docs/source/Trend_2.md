# Trend Example 2

```python
import numpy as np
import pandas as pd

import bt
import matplotlib.pyplot as plt

%matplotlib inline
```

```python
np.random.seed(0)
returns =  np.random.normal(0.08/12,0.2/np.sqrt(12),12*10)
pdf = pd.DataFrame(
    np.cumprod(1+returns),
    index = pd.date_range(start="2008-01-01",periods=12*10,freq=pd.offsets.MonthEnd()),
    columns=['foo']
)

pdf.plot();
```

```{image} _static/Trend_2_2_0.png
---
class: pynb
width: 373px
height: 251px
---
```

```python
runMonthlyAlgo = bt.algos.RunMonthly()
rebalAlgo = bt.algos.Rebalance()

class Signal(bt.Algo):

    """
    
    Mostly copied from StatTotalReturn
    
    Sets temp['Signal'] with total returns over a given period.

    Sets the 'Signal' based on the total return of each
    over a given lookback period.

    Args:
        * lookback (DateOffset): lookback period.
        * lag (DateOffset): Lag interval. Total return is calculated in
            the interval [now - lookback - lag, now - lag]

    Sets:
        * stat

    Requires:
        * selected

    """

    def __init__(self, lookback=pd.DateOffset(months=3),
                 lag=pd.DateOffset(days=0)):
        super(Signal, self).__init__()
        self.lookback = lookback
        self.lag = lag

    def __call__(self, target):
        selected = 'foo'
        t0 = target.now - self.lag
        
        if target.universe[selected].index[0] > t0:
            return False
        prc = target.universe[selected].loc[t0 - self.lookback:t0]
        
        
        trend = prc.iloc[-1]/prc.iloc[0] - 1
        signal = trend > 0.
        
        if signal:
            target.temp['Signal'] = 1.
        else:
            target.temp['Signal'] = 0.
            
        return True

# prices are month end, so step in month ends (Apr 30 minus DateOffset(months=1) is Mar 30 and misses Mar 31)
signalAlgo = Signal(pd.offsets.MonthEnd(12),pd.offsets.MonthEnd(1))
    
class WeighFromSignal(bt.Algo):

    """
    Sets temp['weights'] from the signal.
    Sets:
        * weights

    Requires:
        * selected

    """

    def __init__(self):
        super(WeighFromSignal, self).__init__()

    def __call__(self, target):
        selected = 'foo'
        if target.temp['Signal'] is None:
            raise(Exception('No Signal!'))
        
        target.temp['weights'] = {selected : target.temp['Signal']}
        return True
    
weighFromSignalAlgo = WeighFromSignal()
```

```python
s = bt.Strategy(
    'example1',
    [
        runMonthlyAlgo,
        signalAlgo,
        weighFromSignalAlgo,
        rebalAlgo
    ]
)

t = bt.Backtest(s, pdf, integer_positions=False, progress_bar=True)
res = bt.run(t)

```

```{code-block} text
---
class: pynb-result
---
example1
0% [############################# ] 100% | ETA: 00:00:00
```

```python
res.plot_security_weights();
```

```{image} _static/Trend_2_5_0.png
---
class: pynb
width: 874px
height: 287px
---
```

```python
t.positions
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
      <th>foo</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>2008-01-30</th>
      <td>0.000000</td>
    </tr>
    <tr>
      <th>2008-01-31</th>
      <td>0.000000</td>
    </tr>
    <tr>
      <th>2008-02-29</th>
      <td>0.000000</td>
    </tr>
    <tr>
      <th>2008-03-31</th>
      <td>0.000000</td>
    </tr>
    <tr>
      <th>2008-04-30</th>
      <td>0.000000</td>
    </tr>
    <tr>
      <th>...</th>
      <td>...</td>
    </tr>
    <tr>
      <th>2017-08-31</th>
      <td>651494.730438</td>
    </tr>
    <tr>
      <th>2017-09-30</th>
      <td>651494.730438</td>
    </tr>
    <tr>
      <th>2017-10-31</th>
      <td>651494.730438</td>
    </tr>
    <tr>
      <th>2017-11-30</th>
      <td>651494.730438</td>
    </tr>
    <tr>
      <th>2017-12-31</th>
      <td>651494.730438</td>
    </tr>
  </tbody>
</table>
<p>121 rows × 1 columns</p>
</div>

```python
res.prices.tail()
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
      <th>example1</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>2017-08-31</th>
      <td>247.981299</td>
    </tr>
    <tr>
      <th>2017-09-30</th>
      <td>263.196510</td>
    </tr>
    <tr>
      <th>2017-10-31</th>
      <td>262.595673</td>
    </tr>
    <tr>
      <th>2017-11-30</th>
      <td>273.656349</td>
    </tr>
    <tr>
      <th>2017-12-31</th>
      <td>290.051181</td>
    </tr>
  </tbody>
</table>
</div>

```python
res.stats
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
      <th>example1</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>start</th>
      <td>2009-01-31 00:00:00</td>
    </tr>
    <tr>
      <th>end</th>
      <td>2017-12-31 00:00:00</td>
    </tr>
    <tr>
      <th>rf</th>
      <td>0.0</td>
    </tr>
    <tr>
      <th>total_return</th>
      <td>1.900512</td>
    </tr>
    <tr>
      <th>cagr</th>
      <td>0.126884</td>
    </tr>
    <tr>
      <th>max_drawdown</th>
      <td>-0.27855</td>
    </tr>
    <tr>
      <th>calmar</th>
      <td>0.455517</td>
    </tr>
    <tr>
      <th>mtd</th>
      <td>0.05991</td>
    </tr>
    <tr>
      <th>three_month</th>
      <td>0.102033</td>
    </tr>
    <tr>
      <th>six_month</th>
      <td>0.22079</td>
    </tr>
    <tr>
      <th>ytd</th>
      <td>0.879847</td>
    </tr>
    <tr>
      <th>one_year</th>
      <td>0.879847</td>
    </tr>
    <tr>
      <th>three_year</th>
      <td>0.406395</td>
    </tr>
    <tr>
      <th>five_year</th>
      <td>0.227148</td>
    </tr>
    <tr>
      <th>ten_year</th>
      <td>NaN</td>
    </tr>
    <tr>
      <th>incep</th>
      <td>0.126884</td>
    </tr>
    <tr>
      <th>daily_sharpe</th>
      <td>NaN</td>
    </tr>
    <tr>
      <th>daily_sortino</th>
      <td>NaN</td>
    </tr>
    <tr>
      <th>daily_mean</th>
      <td>NaN</td>
    </tr>
    <tr>
      <th>daily_vol</th>
      <td>NaN</td>
    </tr>
    <tr>
      <th>daily_skew</th>
      <td>NaN</td>
    </tr>
    <tr>
      <th>daily_kurt</th>
      <td>NaN</td>
    </tr>
    <tr>
      <th>best_day</th>
      <td>NaN</td>
    </tr>
    <tr>
      <th>worst_day</th>
      <td>NaN</td>
    </tr>
    <tr>
      <th>monthly_sharpe</th>
      <td>0.784009</td>
    </tr>
    <tr>
      <th>monthly_sortino</th>
      <td>1.416689</td>
    </tr>
    <tr>
      <th>monthly_mean</th>
      <td>0.134378</td>
    </tr>
    <tr>
      <th>monthly_vol</th>
      <td>0.171399</td>
    </tr>
    <tr>
      <th>monthly_skew</th>
      <td>0.201317</td>
    </tr>
    <tr>
      <th>monthly_kurt</th>
      <td>0.92633</td>
    </tr>
    <tr>
      <th>best_month</th>
      <td>0.137711</td>
    </tr>
    <tr>
      <th>worst_month</th>
      <td>-0.14073</td>
    </tr>
    <tr>
      <th>yearly_sharpe</th>
      <td>0.538885</td>
    </tr>
    <tr>
      <th>yearly_sortino</th>
      <td>4.593244</td>
    </tr>
    <tr>
      <th>yearly_mean</th>
      <td>0.167022</td>
    </tr>
    <tr>
      <th>yearly_vol</th>
      <td>0.30994</td>
    </tr>
    <tr>
      <th>yearly_skew</th>
      <td>2.104188</td>
    </tr>
    <tr>
      <th>yearly_kurt</th>
      <td>4.977569</td>
    </tr>
    <tr>
      <th>best_year</th>
      <td>0.879847</td>
    </tr>
    <tr>
      <th>worst_year</th>
      <td>-0.102849</td>
    </tr>
    <tr>
      <th>avg_drawdown</th>
      <td>-0.092898</td>
    </tr>
    <tr>
      <th>avg_drawdown_days</th>
      <td>369.714286</td>
    </tr>
    <tr>
      <th>avg_up_month</th>
      <td>0.062158</td>
    </tr>
    <tr>
      <th>avg_down_month</th>
      <td>-0.015738</td>
    </tr>
    <tr>
      <th>win_year_perc</th>
      <td>0.5</td>
    </tr>
    <tr>
      <th>twelve_month_win_perc</th>
      <td>0.489583</td>
    </tr>
  </tbody>
</table>
</div>

```python

```
