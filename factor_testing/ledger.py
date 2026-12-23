"""Share and cash accounting for an independently funded, long-only portfolio."""

from dataclasses import dataclass, field

import numpy as np

from .config import BacktestConfig

ORDER_KEYS = ["order_id", "group", "asset", "side", "signal_date", "rebalance_date"]
ORDER_COLUMNS = ORDER_KEYS + [
    "requested_notional",
    "filled_notional",
    "status",
    "execution_date",
]
FILL_COLUMNS = ORDER_KEYS + [
    "execution_date",
    "price_date",
    "price",
    "shares",
    "notional",
    "cost",
]
HOLDING_COLUMNS = [
    "date",
    "signal_date",
    "rebalance_date",
    "holding_end_inclusive",
    "group",
    "position",
    "asset",
    "factor_score",
    "target_weight",
    "weight",
    "shares",
    "mark",
    "stale",
]


@dataclass
class Journal:
    """Audit rows shared across groups. Order IDs are unique within a simulation."""

    orders: list = field(default_factory=list)
    fills: list = field(default_factory=list)
    holdings: list = field(default_factory=list)


def _equal_target(values, members, nav, buy_rate, sell_rate):
    """Solve for an equal *post-fee* position value without round-trip trades.

    Once the set of buyers is known, portfolio value minus buy and sell fees
    is linear in the target. Start at the no-fees upper bound and refine it
    until no other holding crosses from a buy into a sale.
    """
    goal = nav / len(members)
    if not (buy_rate or sell_rate):
        return goal
    current = values[members]
    while True:
        buyers = current < goal
        n_buy = buyers.sum()
        slope = len(members) + buy_rate * n_buy - sell_rate * (len(members) - n_buy)
        # Buys cost 1 + buy_rate per unit, sales release 1 - sell_rate.
        after_sales = nav - sell_rate * values.sum()
        new_goal = (after_sales + (buy_rate + sell_rate) * current[buyers].sum()) / slope
        if new_goal >= goal or np.array_equal(current < new_goal, buyers):
            return new_goal
        goal = new_goal


class Account:
    """A unit of capital with one round of trades per scheduled execution."""

    def __init__(
        self, group, config: BacktestConfig, journal: Journal, dates, assets, marks, quoted
    ):
        self.group = group
        self.buy_rate = config.buy_cost_bps / 10000
        self.sell_rate = config.sell_cost_bps / 10000
        self.journal = journal if config.retain_audit else None
        self.dates, self.assets = dates, assets
        self.marks, self.quoted = marks, quoted
        self.shares = np.zeros(len(assets))
        self.cash = 1.0
        self.nav = np.zeros(len(dates))
        self.bought = np.zeros(len(dates))
        self.sold = np.zeros(len(dates))
        self.balance = np.zeros(len(dates))
        self.stale = np.zeros(len(dates), dtype=np.int32)
        self.previous_close_sales = np.zeros(len(dates), dtype=np.int32)

    def rebalance(self, start, stop, signal, scores, members):
        """Mark outgoing holdings, trade once, then hold fixed shares until the next close."""
        # Optimistic liquidation: a missing quote often reflects a suspension
        # that prevents immediate execution. We nevertheless sell at the last
        # observed close. Only positions bought at a real quote can be sold.
        marks = self.marks[start]
        values = np.zeros_like(self.shares)
        held = self.shares > 0
        values[held] = self.shares[held] * marks[held]
        capital = self.cash + values.sum()
        target = np.zeros_like(values)
        if len(members):
            target[members] = _equal_target(values, members, capital, self.buy_rate, self.sell_rate)
        delta = target - values
        delta[np.abs(delta) <= target * 1e-13] = 0
        self.sold[start] = -delta[delta < 0].sum()
        self.bought[start] = delta[delta > 0].sum()
        self.previous_close_sales[start] = np.count_nonzero((delta < 0) & ~self.quoted[start])

        # All members have a current quote. The equal target already budgets
        # both sides' costs. An empty group holds the net sale proceeds in cash.
        self.shares.fill(0)
        self.shares[members] = target[members] / marks[members]
        self.cash = 0.0 if len(members) else capital - self.sold[start] * self.sell_rate
        block = slice(start, stop)
        self.nav[block] = self.marks[block, members] @ self.shares[members] + self.cash
        self.balance[block] = self.cash
        self.stale[block] = (~self.quoted[block, members]).sum(axis=1)

        if self.journal is None:
            return
        for i in np.flatnonzero(delta):
            buy = delta[i] > 0
            rate = self.buy_rate if buy else self.sell_rate
            key = (
                len(self.journal.orders) + 1,
                self.group,
                self.assets[i],
                "buy" if buy else "sell",
                self.dates[signal],
                self.dates[start],
            )
            amount = abs(delta[i])
            price = marks[i]
            quote = start if self.quoted[start, i] else np.flatnonzero(self.quoted[:start, i])[-1]
            self.journal.orders.append((*key, amount, amount, "filled", self.dates[start]))
            self.journal.fills.append(
                (
                    *key,
                    self.dates[start],
                    self.dates[quote],
                    price,
                    amount / price,
                    amount,
                    rate * amount,
                )
            )

        self._snapshot(start, start, stop, signal, scores, members)
        if stop == len(self.dates) and start != stop - 1:
            self._snapshot(stop - 1, start, stop, signal, scores, members)

    def _snapshot(self, t, start, stop, signal, scores, members):
        """Record the current holdings at execution and at the terminal mark."""
        for rank, i in enumerate(members, 1):
            self.journal.holdings.append(
                (
                    self.dates[t],
                    self.dates[signal],
                    self.dates[start],
                    self.dates[min(stop, len(self.dates) - 1)],
                    self.group,
                    rank,
                    self.assets[i],
                    scores[i],
                    1 / len(members),
                    self.marks[t, i] * self.shares[i] / self.nav[t],
                    self.shares[i],
                    self.marks[t, i],
                    not self.quoted[t, i],
                )
            )
