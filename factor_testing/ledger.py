"""Share and cash accounting for an independently funded, long-only portfolio."""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import BacktestConfig

ORDER_KEYS = ["order_id", "group", "asset", "side", "signal_date", "rebalance_date"]
ORDER_COLUMNS = ORDER_KEYS + [
    "requested_notional",
    "filled_notional",
    "status",
    "execution_date",
    "delay_sessions",
    "cancel_date",
    "reserved_cash",
    "pending_shares",
]
FILL_COLUMNS = ORDER_KEYS + [
    "execution_date",
    "delay_sessions",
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
    "reserved_cash",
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


def _fund_purchases(remaining, cash):
    """Prioritize the biggest deficits, leaving equal unfunded amounts where possible."""
    total = remaining.sum()
    if cash >= total:
        return remaining + (cash - total) / len(remaining)
    # Find a common cap for unpaid amounts. New positions of the same
    # target size therefore split available cash equally, even if suspended.
    descending = np.sort(remaining)[::-1]
    caps = (descending.cumsum() - cash) / np.arange(1, len(remaining) + 1)
    return np.maximum(remaining - caps.max(), 0)


class Account:
    """A unit of capital. Only fresh prices can execute pending instructions."""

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
        self.cash = 1.0  # Includes all reservations.
        self.nav = np.zeros(len(dates))
        self.bought = np.zeros(len(dates))
        self.sold = np.zeros(len(dates))
        self.balance = np.zeros(len(dates))
        self.reserved = np.zeros(len(dates))
        self.pending = np.zeros(len(dates), dtype=np.int32)
        self.stale = np.zeros(len(dates), dtype=np.int32)
        self.deferred = np.zeros(len(dates), dtype=bool)

    def rebalance(self, start, stop, signal, scores, members):
        """Execute one target and retry only unfinished orders until the next target.

        This period covers closing *positions* in [start, stop). The opening
        marks at the next rebalance still belong to this period's holdings.
        """
        values = self.shares * self.marks[start]
        capital = self.cash + values.sum()
        target = np.zeros_like(values)
        if len(members):
            target[members] = _equal_target(values, members, capital, self.buy_rate, self.sell_rate)
        delta = target - values
        delta[np.abs(delta) <= target * 1e-13] = 0
        # Sell instructions freeze quantities, buy instructions freeze budgets.
        sales = np.divide(-delta, self.marks[start], out=np.zeros_like(values), where=delta < 0)
        sales[target == 0] = self.shares[target == 0]
        buyers = delta > 0
        unfunded = delta[buyers] * (1 + self.buy_rate)
        reserve = np.zeros_like(values)
        if self.journal is not None:
            keys = {}
            filled = np.zeros_like(values)
            filled_at = {}
            for i in np.flatnonzero(delta):
                keys[i] = (
                    len(self.journal.orders) + len(keys) + 1,
                    self.group,
                    self.assets[i],
                    "buy" if delta[i] > 0 else "sell",
                    self.dates[signal],
                    self.dates[start],
                )

        t = start
        while t < stop:
            quote = self.quoted[t]
            # A suspended seller keeps its shares through the catch-up return.
            selling = (sales > 0) & quote
            proceeds = sales[selling] * self.marks[t, selling]
            self.sold[t] = proceeds.sum()
            self.shares[selling] -= sales[selling]
            sales[selling] = 0
            self.cash += self.sold[t] * (1 - self.sell_rate)

            available = max(self.cash - reserve.sum(), 0.0)
            if available and len(unfunded):
                funding = _fund_purchases(unfunded, available)
                # Any discrepancy between expected and realized sale proceeds
                # is absorbed by the funded amounts when the final sale fills.
                if funding.sum() > 0:
                    funding *= available / funding.sum()
                else:
                    funding[:] = available / len(funding)
                reserve[buyers] += funding
                # Keep the original buyer list for later proceeds even
                # if a previous deferred sale realized more than expected.
                unfunded = np.maximum(0, unfunded - funding)

            buying = (reserve > 0) & quote
            buys = reserve[buying] / (1 + self.buy_rate)
            self.bought[t] = buys.sum()
            self.shares[buying] += buys / self.marks[t, buying]
            reserve[buying] = 0
            if len(unfunded):
                # All received cash is now either invested or reserved.
                self.cash = reserve.sum()
            self.deferred[t] = t > start
            if self.journal is not None:
                for mask, amounts, rate in (
                    (selling, proceeds, self.sell_rate),
                    (buying, buys, self.buy_rate),
                ):
                    for i, amount in zip(np.flatnonzero(mask), amounts, strict=True):
                        price = self.marks[t, i]
                        self.journal.fills.append(
                            (
                                *keys[i],
                                self.dates[t],
                                t - start,
                                price,
                                amount / price,
                                amount,
                                rate * amount,
                            )
                        )
                        filled[i] += amount
                        filled_at[i] = t

            # Between trades the number of shares is fixed. Mark all those
            # closes in one pass. Reservations remain part of the cash balance.
            waiting = (reserve > 0) | (sales > 0)
            pending = waiting | buyers if sales.any() else waiting
            end = stop
            if waiting.any():
                resumes = self.quoted[t + 1 : stop, waiting].any(axis=1)
                if resumes.any():
                    end = t + 1 + resumes.argmax()
            block = slice(t, end)
            held = self.shares > 0
            self.nav[block] = self.marks[block, held] @ self.shares[held] + self.cash
            self.balance[block] = self.cash
            self.reserved[block] = reserve.sum()
            self.pending[block] = pending.sum()
            self.stale[block] = (~self.quoted[block, held]).sum(axis=1)
            if self.journal is not None:
                self._snapshot(t, start, stop, signal, scores, members, reserve)
                if end == len(self.dates) and t != end - 1:
                    self._snapshot(end - 1, start, stop, signal, scores, members, reserve)
            t = end

        # Expire unfinished instructions before the next close, even if a
        # suspended security happens to resume on the rebalance date itself.
        if self.journal is not None:
            for i, key in keys.items():
                last = filled_at.get(i)
                cancel = pending[i] and stop < len(self.dates)
                if cancel:
                    status = "cancelled"
                elif pending[i]:
                    status = "pending"
                else:
                    status = "filled" if last is not None else "unfunded"
                self.journal.orders.append(
                    (
                        *key,
                        abs(delta[i]),
                        filled[i],
                        status,
                        self.dates[last] if last is not None else pd.NaT,
                        last - start if last is not None else None,
                        self.dates[stop] if cancel else pd.NaT,
                        reserve[i],
                        sales[i],
                    )
                )

    def _snapshot(self, t, start, stop, signal, scores, members, reserve):
        """Record target and effective holdings after fills, and a terminal mark."""
        ranks = {i: j for j, i in enumerate(members, 1)}
        old = self.shares > 0
        old[members] = False
        for i in np.concatenate([members, np.flatnonzero(old)]):
            self.journal.holdings.append(
                (
                    self.dates[t],
                    self.dates[signal],
                    self.dates[start],
                    self.dates[min(stop, len(self.dates) - 1)],
                    self.group,
                    ranks.get(i),
                    self.assets[i],
                    scores[i],
                    1 / len(members) if i in ranks else 0.0,
                    self.marks[t, i] * self.shares[i] / self.nav[t],
                    self.shares[i],
                    self.marks[t, i] if self.marks[t, i] else np.nan,
                    not self.quoted[t, i],
                    reserve[i],
                )
            )
