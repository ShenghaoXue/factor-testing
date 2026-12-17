"""Explicit assumptions for the daily diagnostics and the trading simulation."""

from dataclasses import dataclass
from typing import Literal

from .panels import check_integer


@dataclass(frozen=True)
class BacktestConfig:
    horizon: int = 10
    frequency: Literal["daily", "weekly", "bi-weekly", "monthly"] = "bi-weekly"
    when: Literal["first", "last"] = "first"
    n_groups: int = 5
    min_assets: int = 5
    higher_is_better: bool = True
    constant_signal: Literal["cash", "rank"] = "cash"
    annualization: int = 252
    nw_lags: int | None = None
    alpha: float = 0.05

    def __post_init__(self):
        check_integer(self.horizon, "horizon")
        check_integer(self.n_groups, "n_groups", 2)
        check_integer(self.min_assets, "min_assets", 2)
        check_integer(self.annualization, "annualization")
        if self.nw_lags is not None:
            check_integer(self.nw_lags, "nw_lags", 0)
        if self.frequency not in ("daily", "weekly", "bi-weekly", "monthly"):
            raise ValueError("Unsupported rebalance frequency")
        if self.when not in ("first", "last"):
            raise ValueError("when must be 'first' or 'last'")
        if not isinstance(self.higher_is_better, bool):
            raise ValueError("higher_is_better must be boolean")
        if self.constant_signal not in ("cash", "rank"):
            raise ValueError("constant_signal must be 'cash' or 'rank'")
        if not 0 < self.alpha < 1:
            raise ValueError("alpha must be between 0 and 1")
