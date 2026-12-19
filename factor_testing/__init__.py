"""Cross-sectional factor tests and close-to-close portfolio diagnostics."""

from .backtest import BacktestResult, FactorResult, run_backtest
from .config import BacktestConfig
from .families import Hypothesis
from .inference import FamaMacBethResult, bhy, fama_macbeth, newey_west
from .panels import calculate_rank_ic, forward_returns
from .portfolios import PortfolioResult, calculate_nav, get_rebalance_dates, risk_metrics
from .preprocessing import PreparedFactor, clean_cross_section, neutralize, prepare_factors
from .reporting import export_results, plot_factor

__all__ = [
    "BacktestConfig",
    "BacktestResult",
    "FamaMacBethResult",
    "PortfolioResult",
    "FactorResult",
    "Hypothesis",
    "PreparedFactor",
    "clean_cross_section",
    "neutralize",
    "prepare_factors",
    "bhy",
    "calculate_nav",
    "calculate_rank_ic",
    "export_results",
    "fama_macbeth",
    "forward_returns",
    "get_rebalance_dates",
    "newey_west",
    "plot_factor",
    "risk_metrics",
    "run_backtest",
]
