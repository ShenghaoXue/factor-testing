import numpy as np
import pandas as pd
import pytest

from factor_testing import (
    BacktestConfig,
    calculate_nav,
    forward_returns,
    get_rebalance_dates,
    risk_metrics,
    run_backtest,
)


@pytest.fixture
def market():
    dates = pd.bdate_range("2024-01-01", periods=8)
    daily = np.array(
        [
            [0, 0, 0, 0],
            [0.6, 0, 0, 0],
            [0.1, 0.2, 0.3, 0.4],
            [-0.1, 0, 0.1, 0.2],
            [0, 0, 0, 0.8],
            [0, 0.1, 0.2, 0.3],
            [0, 0.1, 0.2, 0.3],
            [0.5, 0.4, 0.3, 0.2],
        ]
    )
    prices = pd.DataFrame(100 * (1 + daily).cumprod(axis=0), index=dates, columns=list("abcd"))
    signals = pd.DataFrame([[4, 3, 2, 1]] + [[1, 2, 3, 4]] * 7, index=dates, columns=list("abcd"))
    return prices, signals


def simulate(prices, signals, **kwargs):
    return run_backtest(
        prices,
        signals,
        config=BacktestConfig(horizon=2, min_assets=3, n_groups=2, **kwargs),
        rebalance_dates=prices.index[[1, 4]],
    ).portfolios["factor"]


def test_execution_close_and_holding_boundaries(market):
    prices, signals = market
    original = prices.copy()
    portfolio = simulate(prices, signals.iloc[:, ::-1])
    p = portfolio.holdings
    assert p.loc[p.group == "Q1", "asset"].tolist() == ["a", "b", "d", "c"]
    assert (p.signal_date < p.rebalance_date).all()
    assert p.groupby(["rebalance_date", "group"]).weight.sum().eq(1).all()
    assert portfolio.returns.index.equals(prices.index[2:])
    np.testing.assert_allclose(portfolio.returns.Q1, [0.15, -0.05, 0, 0.25, 0.25, 0.25], atol=1e-14)
    np.testing.assert_allclose(
        portfolio.returns.Q2, [0.35, 0.15, 0.4, 0.05, 0.05, 0.45], atol=1e-14
    )
    np.testing.assert_allclose(
        portfolio.returns["Q1-Q2"], portfolio.returns.Q1 - portfolio.returns.Q2
    )
    np.testing.assert_allclose(
        portfolio.returns.Baseline, prices.pct_change().mean(axis=1).iloc[2:]
    )
    np.testing.assert_allclose(portfolio.nav, (1 + portfolio.returns).cumprod())
    pd.testing.assert_frame_equal(prices, original)


def test_no_lookahead_in_membership(market):
    prices, signals = market
    before = simulate(prices, signals)
    signals.iloc[1:] *= -1
    prices.iloc[2:, 0] *= 1.8
    after = simulate(prices, signals)
    pd.testing.assert_frame_equal(before.holdings.iloc[:4], after.holdings.iloc[:4])
    assert not before.returns.equals(after.returns)
    assert not before.holdings.iloc[4:].equals(after.holdings.iloc[4:])


def test_unavailable_future_price_is_never_used_to_drop_a_constituent(market):
    prices, signals = market
    prices.iloc[3, 0] = np.nan
    with pytest.raises(ValueError, match="Missing holding-period return for a on 2024-01-04"):
        simulate(prices, signals)


def test_only_current_quotes_determine_eligibility(market):
    prices, signals = market
    prices.iloc[1, 0] = np.nan
    p = simulate(prices, signals)
    assert "a" not in p.holdings.loc[p.holdings.rebalance_date == prices.index[1], "asset"].values
    assert p.rebalances.n_eligible.tolist() == [3, 4]
    assert p.returns.Baseline.iloc[0] == pytest.approx(0.3)


def test_signal_direction_ties_and_invalid_rebalance(market):
    prices, signals = market
    assert simulate(prices, signals, higher_is_better=False).holdings.asset.iloc[0] == "d"
    signals.iloc[3] = 0
    p = simulate(prices, signals)
    assert p.rebalances.status.tolist() == ["invested", "constant_signal"]
    assert p.returns.Q1.tail(3).eq(0).all()
    ranked = simulate(prices, signals, constant_signal="rank")
    assert ranked.holdings.asset.tolist()[-4:] == list("abcd")
    assert ranked.rebalances.status.iloc[-1] == "constant_ranked"
    signals.iloc[0] = 0
    empty = simulate(prices, signals)
    assert empty.returns.empty and empty.holdings.empty


def test_forward_horizon_counts_observed_sessions_without_filling(market):
    prices, _ = market
    prices.iloc[4, 1] = np.nan
    future = forward_returns(prices.iloc[::-1], 2)
    np.testing.assert_allclose(future.iloc[0], prices.iloc[3] / prices.iloc[1] - 1)
    assert pd.isna(future.iloc[1, 1]) and pd.isna(future.iloc[3, 1])
    assert future.tail(3).isna().all().all()


def test_periods_survive_holidays_and_empty_weeks():
    dates = pd.to_datetime(["2024-01-02", "2024-01-05", "2024-01-16", "2024-01-22", "2024-02-05"])
    assert get_rebalance_dates(dates).equals(dates[[0, 2, 4]])
    assert get_rebalance_dates(dates, "weekly", "last").equals(dates[[1, 2, 3, 4]])
    assert get_rebalance_dates(dates[::-1], "monthly", "last").equals(dates[[3, 4]])
    assert get_rebalance_dates(dates, "daily").equals(dates)
    assert get_rebalance_dates([]).empty


def test_initial_drawdown_and_terminal_loss():
    metrics = risk_metrics(pd.Series([-0.25, 0.1, 0.1]), annualization=3)
    assert metrics.max_drawdown == pytest.approx(0.25)
    assert metrics.annualized_return == pytest.approx(0.75 * 1.1**2 - 1)
    assert calculate_nav(pd.Series([-1.1, 0.2])).eq(0).all()


@pytest.mark.parametrize(
    "bad",
    [
        {"min_assets": 1},
        {"annualization": 0},
        {"n_groups": 1},
        {"horizon": -1},
        {"alpha": 1},
        {"frequency": "annual"},
        {"nw_lags": -1},
        {"when": "today"},
        {"higher_is_better": "yes"},
        {"constant_signal": "random"},
        {"horizon": True},
    ],
)
def test_invalid_configuration(bad):
    with pytest.raises(ValueError):
        BacktestConfig(**bad)
