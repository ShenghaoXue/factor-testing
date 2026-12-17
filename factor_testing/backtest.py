"""Run the same research workflow for one or many candidate signals."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import BacktestConfig
from .inference import FamaMacBethResult, bhy, fama_macbeth, newey_west
from .panels import calculate_rank_ic, dates, forward_returns, panel
from .portfolios import PortfolioResult, get_rebalance_dates, risk_metrics, simulate_portfolios


@dataclass
class BacktestResult:
    config: BacktestConfig
    schedule: pd.DatetimeIndex
    rank_ic: pd.DataFrame
    rank_ic_summary: pd.DataFrame
    regressions: dict[str, FamaMacBethResult]
    fama_macbeth_summary: pd.DataFrame
    portfolios: dict[str, PortfolioResult]
    portfolio_summary: pd.DataFrame


def _adjust(summary: pd.DataFrame, alpha: float) -> pd.DataFrame:
    """Keep the IID tests for comparison. Apply BHY only to the HAC tests."""
    adjusted = bhy(summary["nw_pvalue"], alpha)
    summary = summary.join(adjusted.drop(columns="pvalue"))
    return summary.astype({"n_obs": int, "nw_lags": int})


def run_backtest(
    prices: pd.DataFrame,
    factors: Mapping[str, pd.DataFrame] | pd.DataFrame,
    *,
    config: BacktestConfig | None = None,
    controls: Mapping[str, pd.DataFrame] | None = None,
    rebalance_dates: Iterable | None = None,
) -> BacktestResult:
    """Test each factor separately, optionally conditional on common controls.

    Inputs are wide date-by-asset panels. Factor values at t become tradable at
    the next close. All candidates in this call form a BHY family per statistic.
    Use fama_macbeth directly for a joint model of several candidate factors.
    """
    cfg = config or BacktestConfig()
    close = panel(prices, "prices", prices=True)
    if isinstance(factors, pd.DataFrame):
        factors = {"factor": factors}
    controls = controls or {}
    if not factors or set(factors).intersection(controls):
        raise ValueError("Supply at least one factor with names distinct from controls")
    if any(not isinstance(key, str) or not key.strip() for key in (*factors, *controls)):
        raise ValueError("Factor and control names must be nonempty strings")
    if rebalance_dates is None:
        schedule = get_rebalance_dates(close.index[1:], cfg.frequency, cfg.when)
    else:
        schedule = dates(rebalance_dates).sort_values()
        if not schedule.isin(close.index).all():
            raise ValueError("Rebalance dates must be observed trading sessions")
    future = forward_returns(close, cfg.horizon)
    ic_series = {}
    ic_rows = {}
    regressions = {}
    slopes = {}
    portfolios = {}
    metrics = {}
    for name, frame in factors.items():
        scores = panel(frame, name)
        if not scores.index.isin(close.index).all():
            raise ValueError(f"{name} contains dates outside the trading calendar")
        ic = calculate_rank_ic(scores, future, cfg.min_assets)
        ic_series[name] = ic
        ic_stats = newey_west(ic, cfg.nw_lags, horizon=cfg.horizon)
        std = ic_stats["std"]
        ic_stats["icir"] = ic_stats["mean"] / std if std > 0 else np.nan
        ic_stats["positive_rate"] = ic.dropna().gt(0).mean()
        ic_rows[name] = ic_stats

        fit = fama_macbeth(
            {name: scores, **controls},
            future,
            min_assets=cfg.min_assets,
            nw_lags=cfg.nw_lags,
            horizon=cfg.horizon,
        )
        regressions[name] = fit
        slopes[name] = fit.summary.loc[name].copy()
        slopes[name]["mean_r_squared"] = fit.diagnostics["r_squared"].mean()

        portfolio = simulate_portfolios(close, scores, schedule, cfg)
        portfolios[name] = portfolio
        for leg, returns in portfolio.returns.items():
            metrics.setdefault(leg, {})[name] = risk_metrics(
                returns, cfg.annualization, cfg.nw_lags
            )

    def summarize(rows):
        return _adjust(pd.DataFrame(rows).T.rename_axis("factor_name"), cfg.alpha)

    portfolio_summary = (
        pd.concat({leg: summarize(rows) for leg, rows in metrics.items()}, names=["portfolio_leg"])
        .swaplevel()
        .sort_index()
    )
    return BacktestResult(
        config=cfg,
        schedule=schedule,
        rank_ic=pd.DataFrame(ic_series),
        rank_ic_summary=summarize(ic_rows),
        regressions=regressions,
        fama_macbeth_summary=summarize(slopes),
        portfolios=portfolios,
        portfolio_summary=portfolio_summary,
    )
