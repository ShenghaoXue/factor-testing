"""Close-to-close equal-weight portfolios, holdings, and performance metrics."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from .config import BacktestConfig
from .inference import newey_west
from .panels import check_integer, dates


def get_rebalance_dates(
    trading_dates, frequency: str = "bi-weekly", when: str = "first"
) -> pd.DatetimeIndex:
    """Pick a session per period. Week blocks start on the first week's Monday."""
    sessions = dates(trading_dates).sort_values()
    if when not in ("first", "last"):
        raise ValueError("when must be 'first' or 'last'")
    if frequency == "daily":
        return sessions
    if frequency == "monthly":
        groups = sessions.to_period("M")
    elif frequency in ("weekly", "bi-weekly"):
        if sessions.empty:
            return sessions
        monday = sessions[0] - pd.Timedelta(days=sessions[0].weekday())
        groups = (sessions - monday).days // (7 if frequency == "weekly" else 14)
    else:
        raise ValueError("Unsupported rebalance frequency")
    return sessions[~groups.duplicated(keep=when)]


@lru_cache(maxsize=128)
def _group_numbers(n_assets: int, n_groups: int) -> np.ndarray:
    """Reuse the notebook's qcut boundaries for equally sized cross-sections."""
    return pd.qcut(np.arange(1, n_assets + 1), q=n_groups, labels=False)


@dataclass
class PortfolioResult:
    returns: pd.DataFrame
    nav: pd.DataFrame
    holdings: pd.DataFrame
    rebalances: pd.DataFrame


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


def simulate_portfolios(
    close: pd.DataFrame,
    scores: pd.DataFrame,
    schedule: pd.DatetimeIndex,
    config: BacktestConfig,
) -> PortfolioResult:
    """Simulate validated panels. Only prices known at the trade enter selection."""
    assets = close.columns.intersection(scores.columns, sort=False)
    prices = close[assets].to_numpy()
    signals = scores[assets].to_numpy()
    daily = np.full_like(prices, np.nan)
    daily[1:] = prices[1:] / prices[:-1] - 1
    trade_rows = close.index.get_indexer(schedule)
    # Close t is the execution price. The new holdings first earn the t+1 return.
    signal_rows = scores.index.searchsorted(schedule, side="left") - 1
    quantiles = [f"Q{i + 1}" for i in range(config.n_groups)]
    columns = [*quantiles, "Baseline"]
    returns = np.full((len(close), len(columns)), np.nan)
    holdings = []
    history = []
    started = False
    for i, start in enumerate(trade_rows):
        end = trade_rows[i + 1] if i + 1 < len(schedule) else len(close) - 1
        if end == start:
            continue
        signal = signal_rows[i]
        signal_date = scores.index[signal] if signal >= 0 else pd.NaT
        trade_date, end_date = schedule[i], close.index[end]
        universe = np.flatnonzero(np.isfinite(prices[start]))
        row = signals[signal] if signal >= 0 else np.full(len(assets), np.nan)
        eligible = universe[np.isfinite(row[universe])]
        status = "invested"
        if signal < 0:
            status = "no_prior_signal"
        elif len(eligible) < max(config.min_assets, config.n_groups):
            status = "insufficient_assets"
        elif np.ptp(row[eligible]) == 0:
            status = "constant_ranked" if config.constant_signal == "rank" else "constant_signal"
        history.append((trade_date, signal_date, end_date, len(eligible), status))
        invest = status in ("invested", "constant_ranked")
        if not started and not invest:
            continue
        started = True

        window = slice(start + 1, end + 1)
        # Never screen on future availability or silently reweight a missing name.
        if not len(universe):
            raise ValueError(f"No benchmark prices at the {trade_date.date()} close")
        benchmark = daily[window, universe]
        missing = ~np.isfinite(benchmark)
        if missing.any():
            day, col = np.argwhere(missing)[0]
            asset = assets[universe[col]]
            date = close.index[start + 1 + day]
            raise ValueError(f"Missing holding-period return for {asset} on {date.date()}")
        returns[window, -1] = benchmark.mean(axis=1)
        if not invest:
            # Stay in zero-return cash for an unusable signal after launch.
            returns[window, :-1] = 0
            continue

        direction = -1 if config.higher_is_better else 1
        order = np.argsort(direction * row[eligible], kind="stable")
        ordered = eligible[order]
        groups = _group_numbers(len(ordered), config.n_groups)
        for j, label in enumerate(quantiles):
            members = ordered[groups == j]
            returns[window, j] = daily[window, members].mean(axis=1)
            for position, member in enumerate(members, 1):
                holdings.append(
                    (
                        signal_date,
                        trade_date,
                        end_date,
                        label,
                        position,
                        assets[member],
                        row[member],
                        1 / len(members),
                    )
                )

    result = pd.DataFrame(returns, index=close.index, columns=columns).dropna(how="all")
    result["Q1-Baseline"] = result["Q1"] - result["Baseline"]
    result[f"Q1-Q{config.n_groups}"] = result["Q1"] - result[quantiles[-1]]
    positions = pd.DataFrame(
        holdings,
        columns=[
            "signal_date",
            "rebalance_date",
            "holding_end_inclusive",
            "group",
            "position",
            "asset",
            "factor_score",
            "weight",
        ],
    )
    log = pd.DataFrame(
        history,
        columns=[
            "rebalance_date",
            "signal_date",
            "holding_end_inclusive",
            "n_eligible",
            "status",
        ],
    ).set_index("rebalance_date")
    return PortfolioResult(result, calculate_nav(result), positions, log)
