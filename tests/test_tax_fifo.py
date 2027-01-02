import pandas as pd

from bt.algos import TaxLiabilities


def test_partial_fifo_close_then_reverse_position():
    algo = TaxLiabilities(short_term_rate=0.4, long_term_rate=0.2)
    date = pd.Timestamp("2024-01-01")

    def trade(quantity, price):
        return algo._process_trade("bond", date, quantity, price, 1.0)

    for price in range(1, 101):
        trade(2, price)

    # Close 99 lots and half the last one, then sell through zero.
    assert trade(-199, 101) == (10099, 0)
    assert trade(-3, 110) == (10, 0)
    assert trade(2, 107) == (6, 0)


def test_resume_list_based_lots():
    algo = TaxLiabilities(short_term_rate=0.4, long_term_rate=0.2)
    date = pd.Timestamp("2024-01-01")
    algo._lots = {"bond": [[date, 2, 10], [date, 2, 20]]}

    assert algo._process_trade("bond", date, -3, 25, 1.0) == (35, 0)
    assert algo._process_trade("bond", date, -1, 25, 1.0) == (5, 0)
