# Examples

Here are a few examples to give you a better idea of what **bt** is all about.

```{include} examples-nb.md
---
heading-offset: 1
---
```

```{include} Buy_and_hold.md
---
heading-offset: 1
---
```

```{include} Trend_1.md
---
heading-offset: 1
---
```

```{include} Trend_2.md
---
heading-offset: 1
---
```

```{include} Strategy_Combination.md
---
heading-offset: 1
---
```

```{include} Target_Volatility.md
---
heading-offset: 1
---
```

```{include} ERC.md
---
heading-offset: 1
---
```

```{include} PTE.md
---
heading-offset: 1
---
```

```{include} Fixed_Income.md
---
heading-offset: 1
---
```

```{include} Cost_Models.md
---
heading-offset: 1
---
```

## Audit an entry filter under a position cap

The [entry-filter audit script](https://github.com/pmorissette/bt/blob/master/examples/entry_filter_audit.py)
runs two independent backtests on the same synthetic prices with one position
slot each. Both use the same candidate order, one-share position size, exit
bar, and commission. Only the filtered run rejects entries more than 5% above
their reference signal price. For this toy example, a candidate is evaluated
and filled at the same observed bar price; there is no claim about live execution.

Run it from the repository root with bt installed:

```bash
python examples/entry_filter_audit.py
```

The custom Algo records each candidate in `target.perm` before placing a trade.
Join the two logs by candidate ID, then verify admitted entries by date and
symbol against positive quantities in `result.get_transactions(name)`.

| Candidate  | Baseline  | Filtered        |
| ---------- | --------- | --------------- |
| A at 10:00 | Admitted  | Filter rejected |
| B at 10:01 | Slot full | Admitted        |

With a commission of 1 per fill, the baseline earns 3 on A and the filtered run
earns 10 on B. Relative to the baseline, skipping A contributes −3 and taking B
contributes +10, for a net difference of +7. Count each trade once; do not add
these contributions to the already-computed portfolio difference. This simple
cash-flow breakdown applies here because each trade closes, both sizes are
fixed, and neither trade changes later position sizes.
