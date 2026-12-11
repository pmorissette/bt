"""Audit why entry candidates differ between two one-slot backtests."""

from decimal import Decimal

import pandas as pd

import bt

INITIAL_CAPITAL = 1_000.0
COMMISSION = 1.0


def commission(quantity, price):
    return COMMISSION if quantity else 0.0


class AuditEntries(bt.Algo):
    def __init__(self, candidates, exit_at, max_gap=None):
        super().__init__()
        self.candidates = candidates
        self.exit_at = exit_at
        # Compare quoted decimal prices so an entry exactly at the limit is admitted.
        self.max_price_ratio = None if max_gap is None else 1 + Decimal(str(max_gap))

    def __call__(self, target):
        audit = target.perm.setdefault("entry_audit", [])
        if target.now == self.exit_at:
            for child in target.children.values():
                if child.position:
                    target.close(child.name)

        occupied = any(child.position for child in target.children.values())
        # Each timestamp's candidates are already in priority order.
        for candidate_id, symbol, signal_price in self.candidates.get(target.now, ()):
            price = target.universe.at[target.now, symbol]
            if self.max_price_ratio is not None and Decimal(str(price)) > Decimal(str(signal_price)) * self.max_price_ratio:
                decision = "filter_rejected"
            elif occupied:
                decision = "slot_full"
            else:
                decision = "admitted"

            # Record all candidates, including those that never reach execution.
            audit.append((candidate_id, target.now, symbol, decision))
            if decision == "admitted":
                target.transact(1, child=symbol)
                occupied = True
        return True


def run():
    dates = pd.date_range("2025-01-02 10:00", periods=3, freq="min")
    prices = pd.DataFrame({"A": [110.0, 111.0, 115.0], "B": [100.0, 100.0, 112.0]}, index=dates)
    candidates = {
        dates[0]: [("entry-A", "A", 100.0)],
        dates[1]: [("entry-B", "B", 100.0)],
    }

    backtests = []
    for name, max_gap in [("baseline", None), ("filtered", 0.05)]:
        strategy = bt.Strategy(name, [AuditEntries(candidates, dates[-1], max_gap)])
        backtests.append(bt.Backtest(strategy, prices, initial_capital=INITIAL_CAPITAL, commissions=commission))
    return bt.run(*backtests)


def audit_table(result, name):
    strategy = result.backtests[name].strategy
    return pd.DataFrame(strategy.perm["entry_audit"], columns=["candidate_id", "date", "symbol", "decision"])


def realized_pnl(transactions):
    # There is one fill per security per bar, and all positions close in this example.
    # get_transactions() reports prices without commissions.
    return float((-transactions["quantity"] * transactions["price"] - COMMISSION).sum())


if __name__ == "__main__":
    result = run()
    pnl = {}
    for name in ("baseline", "filtered"):
        print(f"\n{name}:")
        print(audit_table(result, name).to_string(index=False))
        transactions = result.get_transactions(name)
        print(transactions.to_string())
        pnl[name] = realized_pnl(transactions)
        print(f"Net P&L: {pnl[name]:+.2f}")
    print(f"\nFiltered minus baseline: {-pnl['baseline']:+.2f} (skip A) {pnl['filtered']:+.2f} (take B) = {pnl['filtered'] - pnl['baseline']:+.2f}")
