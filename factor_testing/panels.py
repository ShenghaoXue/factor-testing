"""Validation and date-by-asset transformations shared by the backtest."""

from numbers import Integral

import numpy as np
import pandas as pd


def check_integer(value: int, name: str, minimum: int = 1) -> None:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def dates(values) -> pd.DatetimeIndex:
    """Parse session labels without accidentally treating row numbers as dates."""
    index = pd.Index(values)
    if len(index) and pd.api.types.is_numeric_dtype(index):
        raise ValueError("Use trading dates, not numeric row labels")
    result = pd.DatetimeIndex(pd.to_datetime(index), name="date")
    if result.hasnans or not result.is_unique:
        raise ValueError("Trading dates must be unique and non-missing")
    if result.tz is not None or not result.equals(result.normalize()):
        raise ValueError("Use timezone-naive, date-only trading sessions")
    return result


def labeled_panel(frame: pd.DataFrame, name: str) -> pd.DataFrame:
    """Validate the axes of a daily panel, including categorical industry data."""
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError(f"{name} must be a nonempty date-by-asset DataFrame")
    if (
        isinstance(frame.columns, pd.MultiIndex)
        or frame.columns.hasnans
        or not frame.columns.is_unique
    ):
        raise ValueError(f"{name} must have unique, non-missing asset labels")
    result = frame.copy(deep=False)
    result.index = dates(frame.index)
    return result.sort_index()


def panel(frame: pd.DataFrame, name: str, *, prices: bool = False) -> pd.DataFrame:
    """Return an independent, chronological, floating-point panel."""
    result = labeled_panel(frame, name)
    # A mixed object column can hold pd.NA, which cannot be cast to float directly.
    if result.dtypes.eq(object).any():
        result = result.where(result.notna(), np.nan)
    result = result.astype(float)
    values = result.to_numpy()
    if np.isinf(values).any() or (prices and (values <= 0).any()):
        raise ValueError(f"{name} contains infinite values or nonpositive prices")
    return result


def aligned(frame: pd.DataFrame, target: pd.DataFrame, name: str) -> pd.DataFrame:
    """Align to a return calendar, keeping gaps so HAC lags count sessions."""
    x = panel(frame, name)
    if x.index.intersection(target.index).empty or x.columns.intersection(target.columns).empty:
        raise ValueError(f"{name} has no dates or assets in common with the return panel")
    return x.reindex_like(target)


def forward_returns(
    prices: pd.DataFrame, horizon: int = 10, *, execution_lag: int = 1
) -> pd.DataFrame:
    """Label signal t using two observed closes on the unfiltered trading calendar."""
    check_integer(horizon, "horizon")
    check_integer(execution_lag, "execution_lag")
    if horizon not in (1, 5, 10, 20):
        raise ValueError("Supported horizons are 1, 5, 10 and 20 trading sessions")
    close = panel(prices, "prices", prices=True)
    return close.shift(-execution_lag - horizon).div(close.shift(-execution_lag)).sub(1)


def calculate_rank_ic(
    factor_scores: pd.DataFrame, forward_returns: pd.DataFrame, min_assets: int = 5
) -> pd.Series:
    """Daily Spearman correlation on complete pairs, with average ranks for ties."""
    check_integer(min_assets, "min_assets", 2)
    y = panel(forward_returns, "forward_returns")
    x = aligned(factor_scores, y, "factor_scores")
    valid = x.notna() & y.notna()
    rx = x.where(valid).rank(axis=1)
    ry = y.where(valid).rank(axis=1)
    # Center after pairwise filtering. Explicit sums handle constant ranks quietly.
    dx = rx.sub(rx.mean(axis=1), axis=0)
    dy = ry.sub(ry.mean(axis=1), axis=0)
    scale = np.sqrt((dx * dx).sum(axis=1) * (dy * dy).sum(axis=1))
    result = (dx * dy).sum(axis=1).div(scale.where(scale > 0))
    return result.where(valid.sum(axis=1) >= min_assets).rename("rank_ic")
