"""Calendar rebalancing, buy-and-hold portfolios, holdings, and performance metrics."""

from dataclasses import dataclass
from itertools import pairwise

import numpy as np
import pandas as pd

from .config import BacktestConfig
from .inference import newey_west
from .ledger import FILL_COLUMNS, HOLDING_COLUMNS, ORDER_COLUMNS, Account, Journal
from .panels import check_integer, dates


def get_rebalance_dates(
    trading_dates, frequency: str = "bi-weekly", when: str = "first"
) -> pd.DatetimeIndex:
    """Pick calendar boundaries on a complete trading calendar before clipping.

    Each two-week block begins on a Monday, anchored to the first observed
    week. Interior boundaries are determined by observed trading sessions.
    At the right edge use the last weekday as evidence of a complete period.
    """
    sessions = dates(trading_dates).sort_values()
    boundary = {"period_end": "last", "next_period_start": "first"}.get(when, when)
    if boundary not in ("first", "last"):
        raise ValueError("Choose period_end (last) or next_period_start (first)")
    if frequency == "daily" or sessions.empty:
        return sessions
    # A trailing partial calendar period cannot supply an end-of-period trade.
    extended = sessions.append(pd.DatetimeIndex([sessions[-1] + pd.offsets.BDay()]))
    if frequency == "monthly":
        groups = extended.to_period("M")
    elif frequency in ("weekly", "bi-weekly"):
        monday = sessions[0] - pd.Timedelta(days=sessions[0].weekday())
        groups = (extended - monday).days // (7 if frequency == "weekly" else 14)
    else:
        raise ValueError("Unsupported rebalance frequency")
    return sessions[~groups.duplicated(keep=boundary)[:-1]]


@dataclass
class PortfolioResult:
    """Daily gross and net performance and close-level execution records.

    Holdings are snapshots after scheduled execution, plus a
    terminal mark. Between snapshots share quantities remain unchanged.
    retain_audit=False omits holdings, orders and fills for bulk analysis.
    """

    returns: pd.DataFrame
    nav: pd.DataFrame
    net_returns: pd.DataFrame
    net_nav: pd.DataFrame
    holdings: pd.DataFrame
    rebalances: pd.DataFrame
    orders: pd.DataFrame
    fills: pd.DataFrame
    turnover: pd.DataFrame
    cash: pd.DataFrame


def calculate_nav(returns: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    """Compound from unit capital. A loss of 100% or more exhausts the account."""
    return (1 + returns).clip(lower=0).cumprod()


def risk_metrics(
    returns: pd.Series, annualization: int = 252, nw_lags: int | None = None
) -> pd.Series:
    """Daily mean tests and compound performance, including the initial NAV peak."""
    check_integer(annualization, "annualization")
    returns = returns.sort_index()
    metrics = newey_west(returns, nw_lags)
    nav = calculate_nav(returns.dropna())
    total = annual = drawdown = np.nan
    if len(nav):
        total = nav.iloc[-1] - 1
        annual = nav.iloc[-1] ** (annualization / len(nav)) - 1
        drawdown = (1 - nav / nav.cummax().clip(lower=1)).max()
    vol = metrics["std"] * np.sqrt(annualization)
    return pd.concat(
        [
            metrics,
            pd.Series(
                {
                    "total_return": total,
                    "annualized_return": annual,
                    "annualized_volatility": vol,
                    "sharpe": metrics["mean"] * annualization / vol if vol > 0 else np.nan,
                    "max_drawdown": drawdown,
                    "calmar": annual / drawdown if drawdown > 0 else np.nan,
                }
            ),
        ]
    )


def _groups(row, eligible, config):
    """Bin descending ranks, keeping ties together at their average position."""
    n = len(eligible)
    count = config.n_groups
    if n < count:
        return "insufficient_assets", [eligible[:0]] * count
    ordered = eligible[np.argsort(-row[eligible], kind="stable")]
    values = row[ordered]
    if values[0] == values[-1]:
        return "constant_signal", [eligible[:0]] * count

    ranks = np.arange(n, dtype=float)
    if config.tie_method == "preserve" and np.any(values[:-1] == values[1:]):
        edges = np.r_[0, np.flatnonzero(np.diff(values)) + 1, n]
        ranks = np.repeat((edges[:-1] + edges[1:] - 1) / 2, np.diff(edges))
    # Integer-scaled boundaries reproduce right-closed quantiles without
    # dropping groups or splitting a tie at a quantile boundary.
    bins = np.searchsorted(np.arange(1, count) * (n - 1), ranks * count)
    groups = [ordered[bins == i] for i in range(count)]
    status = "empty_group" if any(len(x) == 0 for x in groups) else "invested"
    return status, groups


def _daily_results(accounts, index, launch, config, benchmark_prices):
    """Report actual marked returns before and after expenses and record turnover."""
    active = index[launch:]
    gross, net = {}, {}
    turnover, cash = [], []
    for account in accounts:
        nav = account.nav[launch:]
        bought = account.bought[launch:]
        sold = account.sold[launch:]
        fees = bought * account.buy_rate + sold * account.sell_rate
        previous = np.r_[1.0, nav][:-1]
        pre_trade = nav + fees
        gross[account.group] = pre_trade / previous - 1
        net[account.group] = nav / previous - 1
        turnover.append(
            pd.DataFrame(
                {
                    "date": active,
                    "group": account.group,
                    "buy_notional": bought,
                    "sell_notional": sold,
                    "pre_trade_nav": pre_trade,
                    "turnover": (bought + sold) / (2 * pre_trade),
                    "costs": fees,
                    "launch": np.arange(len(nav)) == 0,
                    "previous_close_sales": account.previous_close_sales[launch:],
                }
            )
        )
        cash.append(
            pd.DataFrame(
                {
                    "date": active,
                    "group": account.group,
                    "cash": account.balance[launch:],
                    "nav": nav,
                    "stale_count": account.stale[launch:],
                }
            )
        )
    if config.benchmark == "external":
        if benchmark_prices is None:
            raise ValueError("Supply benchmark_prices for the external benchmark")
        benchmark = benchmark_prices.reindex(active)
        if not (np.isfinite(benchmark) & (benchmark > 0)).all():
            raise ValueError(
                "The external benchmark must have a positive close on each active date"
            )
        gross["Baseline"] = net["Baseline"] = benchmark.pct_change(fill_method=None).fillna(0)
    for result in (gross, net):
        result["Q1-Baseline"] = result["Q1"] - result["Baseline"]
    bottom = accounts[config.n_groups - 1]
    # A short leg sells when the comparable long book buys and vice versa.
    # Deduct the reversed fees instead of crediting long-book trading costs.
    short_fees = (
        bottom.bought[launch:] * bottom.sell_rate + bottom.sold[launch:] * bottom.buy_rate
    ) / np.r_[1.0, bottom.nav[launch:]][:-1]
    spread = f"Q1-{bottom.group}"
    gross[spread] = gross["Q1"] - gross[bottom.group]
    net[spread] = net["Q1"] - gross[bottom.group] - short_fees
    # Opening fees are a cash flow at launch. The first price return starts
    # one session later. Avoid manufacturing a zero gross observation.
    gross = pd.DataFrame(gross, index=active).iloc[1:]
    net = pd.DataFrame(net, index=active)
    if not net.empty:
        # Each leg has its own launch expenses. In particular a sell-only
        # tariff affects the short leg, but opening a long position is free.
        net.iloc[0] = net.iloc[0].mask(net.iloc[0].abs() < 1e-14)
        if net.iloc[0].isna().all():
            net = net.iloc[1:]
    return gross, net, pd.concat(turnover, ignore_index=True), pd.concat(cash, ignore_index=True)


def simulate_portfolios(
    close: pd.DataFrame,
    scores: pd.DataFrame,
    schedule: pd.DatetimeIndex,
    config: BacktestConfig,
    *,
    benchmark_prices: pd.Series | None = None,
) -> PortfolioResult:
    """Rank on signal-day observations and execute each target once at the scheduled close."""
    index = close.index
    rows = index.get_indexer(schedule)
    if np.any(rows < 0) or np.any(np.diff(rows) <= 0):
        raise ValueError("Rebalances must be unique, increasing observed trading sessions")
    signals = scores.reindex(index=index, columns=close.columns).to_numpy(dtype=float)
    assets = close.columns.to_numpy()
    # Keep last-known marks separate from observed quotes. Only valuation
    # and optimistic sales may use them, never eligibility, buys or labels.
    marks = close.ffill().to_numpy(dtype=float)
    quoted = np.isfinite(close.to_numpy(dtype=float))
    labels = [f"Q{i + 1}" for i in range(config.n_groups)]
    if config.benchmark != "external":
        labels.append("Baseline")
    journal = Journal()
    # Reuse date objects in the fill, order and position records.
    sessions = index.tolist()
    accounts = [
        Account(label, config, journal, sessions, assets, marks, quoted) for label in labels
    ]
    launch = len(index)
    history = []
    for start, stop in pairwise(np.append(rows, len(index))):
        signal = start - config.execution_lag
        row = signals[signal] if signal >= 0 else np.full(len(assets), np.nan)
        priced = quoted[signal] if signal >= 0 else np.zeros(len(assets), dtype=bool)
        eligible = np.flatnonzero(np.isfinite(row) & priced)
        status, targets = _groups(row, eligible, config)
        if signal < 0:
            status = "no_prior_signal"
        if config.benchmark == "eligible":
            targets.append(eligible)
        elif config.benchmark == "universe":
            targets.append(np.flatnonzero(priced))
        # Missing execution quotes cannot change signal ranks. Drop those
        # positions within their original group, including existing holdings.
        targets = [members[quoted[start, members]] for members in targets]
        if status == "invested" and any(not len(group) for group in targets[: config.n_groups]):
            status = "empty_group"
        history.append(
            (
                index[start],
                index[signal] if signal >= 0 else pd.NaT,
                index[min(stop, len(index) - 1)],
                len(eligible),
                int((~quoted[start, eligible]).sum()),
                status,
                stop == len(index),
                *(len(group) for group in targets),
            )
        )
        if launch == len(index):
            if status not in ("invested", "empty_group"):
                continue
            launch = start
        for account, members in zip(accounts, targets, strict=True):
            account.rebalance(start, stop, signal, row, members)

    rebalances = pd.DataFrame(
        history,
        columns=[
            "rebalance_date",
            "signal_date",
            "holding_end_inclusive",
            "n_eligible",
            "n_unquoted_at_execution",
            "status",
            "partial_period",
            *(f"n_{label}" for label in labels),
        ],
    ).set_index("rebalance_date")
    gross, net, turnover, cash = _daily_results(accounts, index, launch, config, benchmark_prices)
    return PortfolioResult(
        returns=gross,
        nav=calculate_nav(gross),
        net_returns=net,
        net_nav=calculate_nav(net.fillna(0.0)),
        holdings=pd.DataFrame(journal.holdings, columns=HOLDING_COLUMNS),
        rebalances=rebalances,
        orders=pd.DataFrame(journal.orders, columns=ORDER_COLUMNS),
        fills=pd.DataFrame(journal.fills, columns=FILL_COLUMNS),
        turnover=turnover,
        cash=cash,
    )
