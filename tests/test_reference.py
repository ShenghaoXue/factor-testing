"""Optional end-to-end comparison with a trusted, completed notebook run."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from factor_testing import BacktestConfig, run_backtest
from momentum_example import DIRECT, direct_momentum, load_momentum_project


@pytest.mark.skipif(
    not os.getenv("MOMENTUM_5DAY_ROOT"),
    reason="Set MOMENTUM_5DAY_ROOT to the trusted local project",
)
def test_notebook_reference():
    root = Path(os.environ["MOMENTUM_5DAY_ROOT"]).expanduser()
    prices, panels, manifest, _ = load_momentum_project(root, all_factors=True)
    pd.testing.assert_frame_equal(direct_momentum(prices), panels[DIRECT])
    result = run_backtest(prices, panels, config=BacktestConfig(constant_signal="rank"))
    folder = root / "outputs" / "backtests"
    rank = pd.read_csv(folder / "rankic_timeseries.csv", index_col=0, parse_dates=True)
    nav = pd.read_csv(folder / "nav_timeseries.csv", header=[0, 1], index_col=0, parse_dates=True)
    holdings = (
        pd.read_csv(
            folder / "q1_holdings.csv",
            parse_dates=["signal_date", "rebalance_date", "holding_end_inclusive"],
        )
        .rename(columns={"q1_position": "position", "index_code": "asset"})
        .groupby("factor_name")
    )
    assert set(manifest.index) == set(rank.columns) == set(result.portfolios)
    for name, portfolio in result.portfolios.items():
        pd.testing.assert_series_equal(
            result.rank_ic[name].dropna(), rank[name].dropna(), check_freq=False, atol=1e-12, rtol=0
        )
        expected_nav = nav[name].dropna(how="all")
        pd.testing.assert_frame_equal(
            portfolio.nav[expected_nav.columns], expected_nav, check_names=False, atol=1e-11, rtol=0
        )
        actual = portfolio.holdings.query("group == 'Q1'").reset_index(drop=True)
        expected = holdings.get_group(name).reset_index(drop=True)
        columns = [
            "signal_date",
            "rebalance_date",
            "holding_end_inclusive",
            "position",
            "asset",
            "factor_score",
        ]
        pd.testing.assert_frame_equal(actual[columns], expected[columns], atol=1e-12, rtol=0)

    stats = pd.read_csv(
        folder / "backtest_statistics.csv", index_col=["factor_name", "portfolio_leg"]
    )
    stats = stats.rename(columns={"observations": "n_obs"})
    fields = ["n_obs", "total_return", "annualized_return", "annualized_volatility", "sharpe"]
    local = result.portfolio_summary.loc[stats.index]
    np.testing.assert_allclose(local[fields], stats[fields], rtol=0, atol=1e-11)
    # The old helper omitted the initial unit of capital from its running peak.
    expected_dd = (1 - nav / nav.cummax().clip(lower=1)).max().loc[stats.index]
    np.testing.assert_allclose(local.max_drawdown, expected_dd, rtol=0, atol=1e-11)
