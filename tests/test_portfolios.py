"""Worked close-to-close accounting examples independent of the notebook's daily resets."""

import numpy as np
import pandas as pd
import pytest

from factor_testing import (
    BacktestConfig,
    calculate_nav,
    forward_returns,
    get_rebalance_dates,
    risk_metrics,
)
from factor_testing.portfolios import simulate_portfolios


def market(n=4, sessions=8):
    index = pd.bdate_range("2024-01-01", periods=sessions)
    close = pd.DataFrame(100.0, index=index, columns=list("abcdefghijkl"[:n]))
    scores = close.copy()
    scores[:] = np.arange(n, 0, -1)
    return close, scores


def simulate(close, scores, rows=(1, 4), *, external=None, **opts):
    config = BacktestConfig(horizon=5, n_groups=2, min_assets=2, **opts)
    return simulate_portfolios(
        close, scores, close.index[list(rows)], config, benchmark_prices=external
    )


def test_unchanged_shares_drift_then_equalize_after_outgoing_mark():
    close, scores = market()
    close.iloc[1:, 0] = 200  # Monday's price change accrues before the purchase.
    close.iloc[2:, 0] = 240
    close.iloc[3:, 1] = 110
    close.iloc[4:, 0] = 300  # Outgoing position earns the change from 240 to 300.
    close.iloc[5:, 1] = 220  # New weights start earning returns the next day.
    original = close.copy()
    p = simulate(close, scores)
    assert p.returns.index.equals(close.index[2:])
    np.testing.assert_allclose(p.nav.Q1.iloc[:4], [1.1, 1.15, 1.30, 1.95])
    np.testing.assert_allclose(p.nav.Baseline.iloc[:3], [1.05, 1.075, 1.15])
    np.testing.assert_allclose(p.nav["Q1-Q2"], p.nav.Q1)
    pd.testing.assert_frame_equal(p.nav, p.net_nav)
    pd.testing.assert_frame_equal(close, original)
    at_reset = p.holdings.query("date == rebalance_date and group == 'Q1'")
    np.testing.assert_allclose(at_reset.weight, 0.5)
    assert at_reset.signal_date.lt(at_reset.rebalance_date).all()
    assert p.rebalances.partial_period.tolist() == [False, True]
    assert p.nav.index[-1] == close.index[-1]


def test_signal_moves_with_lag_and_no_lookahead():
    close, scores = market()
    scores.iloc[1] = [0, 1, 2, 3]
    p = simulate(close, scores, (1, 2), execution_lag=2)
    assert p.rebalances.status.tolist() == ["no_prior_signal", "invested"]
    first = p.holdings.query("group=='Q1' and date==rebalance_date")
    assert first.asset.tolist() == ["a", "b"]
    assert first.signal_date.eq(close.index[0]).all()
    close.iloc[3:, 0] = np.nan
    scores.iloc[1:] = -scores.iloc[1:]
    future = simulate(close, scores, (1, 2), execution_lag=2)
    pd.testing.assert_frame_equal(first, future.holdings.loc[first.index])
    assert future.cash.query("group=='Q1'").stale_count.iloc[-1] == 1


def test_suspended_sale_revalues_before_fill_and_funds_both_targets():
    close, scores = market()
    # A and B drift to .40 and .60. A cannot be sold at the scheduled close.
    close.iloc[2:, :2] = [80, 120]
    close.iloc[4:6, 0] = np.nan
    close.iloc[6:, 0] = 72
    scores.iloc[3] = [1, 2, 3, 4]
    p = simulate(close, scores)
    q1 = p.fills.query("group == 'Q1'")
    np.testing.assert_allclose(q1.query("side == 'buy'").notional, [0.5, 0.5, 0.3, 0.3, 0.18, 0.18])
    sale = q1.query("asset == 'a' and side == 'sell'").iloc[0]
    assert sale.delay_sessions == 2
    assert sale.execution_date == close.index[6]
    assert sale.notional == pytest.approx(0.36)
    assert p.nav.Q1.iloc[-1] == pytest.approx(0.96)
    assert p.returns.Q1.loc[close.index[6]] == pytest.approx(-0.04)
    assert p.cash.query("group=='Q1'").stale_count.sum() == 2
    assert p.turnover.query("group=='Q1' and deferred").turnover.iloc[0] == pytest.approx(
        0.36 / 0.96
    )


def test_suspended_buyer_reserves_cash_and_gets_no_prefill_return():
    close, scores = market(8)
    close.iloc[1:4, 3] = np.nan
    close.iloc[4, 3] = 50
    p = simulate(close, scores, (1,))
    cash = p.cash.query("group=='Q1'")
    np.testing.assert_allclose(cash.reserved_cash, [0.25, 0.25, 0.25, 0, 0, 0, 0])
    np.testing.assert_allclose(cash.cash, cash.reserved_cash)
    assert p.rebalances.n_eligible.iloc[0] == 8
    order = p.orders.query("group=='Q1' and asset=='d'").iloc[0]
    assert order.status == "filled"
    assert order.delay_sessions == 3
    np.testing.assert_allclose(p.nav.Q1, [1, 1, 1, 1.25, 1.25, 1.25])


def test_deferred_costs_only_at_execution_cash_not_double_counted():
    close, scores = market()
    close.iloc[1:4, 0] = np.nan
    p = simulate(close, scores, (1,), buy_cost_bps=100)
    turnover = p.turnover.query("group=='Q1'")
    np.testing.assert_allclose(turnover.costs, [0.005 / 1.01, 0, 0, 0.005 / 1.01, 0, 0, 0])
    np.testing.assert_allclose(p.net_nav.Q1, p.cash.query("group=='Q1'").nav)
    assert p.net_nav.Q1.iloc[-1] == pytest.approx(1 / 1.01)
    assert (p.cash.cash >= 0).all()


def test_pending_buys_and_sells_superseded_even_on_reopening_day():
    close, scores = market()
    scores.iloc[3] = scores.iloc[3, ::-1].to_numpy()
    close.iloc[1:4, 0] = np.nan
    p = simulate(close, scores)
    cancelled = p.orders.query("group=='Q1' and asset=='a'").iloc[0]
    assert cancelled.status == "cancelled"
    assert cancelled.cancel_date == close.index[4]
    assert p.fills.query("group=='Q1' and asset=='a'").empty

    close[:] = 100.0
    close.iloc[4:6, 0] = np.nan
    p = simulate(close, scores, (1, 4, 6))
    a_orders = p.orders.query("group=='Q1' and asset=='a'")
    assert a_orders.status.tolist() == ["filled", "cancelled"]
    assert p.fills.query("group=='Q1' and asset=='a'").side.tolist() == ["buy"]


def test_terminal_suspension_keeps_position_and_order_flag():
    close, scores = market()
    scores.iloc[3] = [1, 2, 3, 4]
    close.iloc[4:, 0] = np.nan
    p = simulate(close, scores)
    assert p.orders.query("group=='Q1' and side=='sell' and asset=='a'").status.item() == "pending"
    last = p.holdings.query("group=='Q1' and asset=='a'").iloc[-1]
    assert last.stale and last.weight == pytest.approx(0.5)
    assert last.target_weight == 0 and last.date == close.index[-1]
    assert p.cash.query("group=='Q1'").pending_count.iloc[-1] > 0


def test_independent_buy_sell_costs_turnover_net_spread_and_launch():
    close, scores = market()
    scores.iloc[3] = [1, 2, 3, 4]
    p = simulate(close, scores, buy_cost_bps=100, sell_cost_bps=200)
    np.testing.assert_allclose(p.nav.Q1, 1)
    assert p.net_nav.Q1.iloc[0] == pytest.approx(1 / 1.01)
    assert p.net_nav.Q1.iloc[-1] == pytest.approx(0.98 / 1.01**2)
    assert p.net_returns["Q1-Q2"].iloc[0] == pytest.approx(-0.03 / 1.01)
    assert p.net_returns["Q1-Q2"].loc[close.index[4]] == pytest.approx(-0.03 * (1 + 0.98 / 1.01))
    turnover = p.turnover.query("group=='Q1'").turnover
    assert turnover.iloc[0] == pytest.approx(0.5 / 1.01)
    assert turnover.iloc[3] == pytest.approx(0.5 * (1 + 0.98 / 1.01))
    assert p.fills.cost.sum() == pytest.approx(p.turnover.costs.sum())
    assert p.cash.cash.min() >= 0


def test_ties_preserved_by_average_rank_or_deterministically_split():
    close, scores = market(6)
    scores.iloc[0] = [6, 5, 4, 4, 2, 1]
    p = simulate(close, scores, (1,))
    assert p.rebalances.n_Q1.item() == 4
    assert p.rebalances.n_Q2.item() == 2
    split = simulate(close, scores, (1,), tie_method="ordinal")
    assert split.rebalances.n_Q1.item() == 3
    assert split.fills.query("group=='Q1'").asset.tolist() == ["a", "b", "c"]
    scores.iloc[0] = 1
    constant = simulate(close, scores, (1,))
    assert constant.rebalances.status.item() == "constant_signal"
    assert constant.nav.empty and constant.fills.empty


def test_constant_signal_after_launch_goes_to_cash():
    close, scores = market()
    close.iloc[5:] *= 10
    scores.iloc[3] = 0
    p = simulate(close, scores)
    assert p.rebalances.status.iloc[-1] == "constant_signal"
    assert p.cash.query("group=='Q1'").cash.iloc[-1] == pytest.approx(1)
    np.testing.assert_allclose(p.returns.Q1, 0)


def test_benchmarks_and_bulk_mode():
    close, scores = market(6)
    scores.iloc[:, 5] = np.nan
    close.iloc[2:, 5] = 160
    full = simulate(close, scores, benchmark="universe")
    eligible = simulate(close, scores)
    assert full.nav.Baseline.iloc[0] == pytest.approx(1.1)
    assert eligible.nav.Baseline.iloc[0] == pytest.approx(1.0)
    external = simulate(close, scores, benchmark="external", external=close.f)
    assert external.nav.Baseline.iloc[0] == pytest.approx(1.6)
    assert not external.turnover.group.eq("Baseline").any()
    compact = simulate(close, scores, retain_audit=False)
    pd.testing.assert_frame_equal(eligible.nav, compact.nav)
    assert compact.holdings.empty and compact.fills.empty and compact.orders.empty
    pd.testing.assert_frame_equal(eligible.turnover, compact.turnover)


def test_forward_horizon_counts_observed_sessions_without_filling():
    close, _ = market()
    close.iloc[:, 0] = np.arange(len(close)) + 1.0
    close.iloc[3, 0] = np.nan
    future = forward_returns(close.iloc[::-1], 5)
    assert future.iloc[0, 0] == pytest.approx(7 / 2 - 1)
    close.iloc[6, 0] = np.nan
    assert np.isnan(forward_returns(close, 5).iloc[0, 0])
    close.iloc[1, 0] = np.nan
    close.iloc[6, 0] = 7.0
    assert np.isnan(forward_returns(close, 5).iloc[0, 0])


def test_periods_survive_holidays_empty_weeks_and_partial_final_period():
    dates = pd.to_datetime(["2024-01-02", "2024-01-05", "2024-01-16", "2024-01-22", "2024-02-05"])
    assert get_rebalance_dates(dates).equals(dates[[0, 2, 4]])
    assert get_rebalance_dates(dates, "weekly", "last").equals(dates[[1, 2, 3]])
    assert get_rebalance_dates(dates[::-1], "monthly", "period_end").equals(dates[[3]])
    assert get_rebalance_dates([]).empty
    holidays = pd.bdate_range("2024-01-01", periods=15).delete(5)
    assert get_rebalance_dates(holidays, "weekly", "next_period_start").equals(holidays[[0, 5, 9]])
    assert get_rebalance_dates(holidays, "weekly", "period_end").equals(holidays[[4, 8, 13]])


def test_initial_drawdown_and_terminal_loss():
    stats = risk_metrics(pd.Series([-0.25, 0.1, 0.2]))
    assert stats.max_drawdown == pytest.approx(0.25)
    np.testing.assert_allclose(calculate_nav(pd.Series([-1.1, 0.2])), [0.0, 0.0])


@pytest.mark.parametrize(
    "bad",
    [
        {"min_assets": 1},
        {"n_groups": 1},
        {"horizon": -1},
        {"horizon": 2},
        {"horizon": True},
        {"execution_lag": 0},
        {"rebalance_timing": "today"},
        {"tie_method": "random"},
        {"sell_cost_bps": 10_000},
        {"buy_cost_bps": -5},
    ],
)
def test_invalid_configuration(bad):
    with pytest.raises(ValueError):
        BacktestConfig(**bad)


def test_empty_group_holds_cash_without_splitting_ties():
    close, scores = market(8)
    scores.iloc[0] = [2, 2, 2, 2, 1, 1, 1, 1]
    config = BacktestConfig(horizon=5, min_assets=4, n_groups=3)
    p = simulate_portfolios(close, scores, close.index[[1]], config)
    assert p.rebalances.status.item() == "empty_group"
    assert p.rebalances.n_Q2.item() == 0
    assert p.cash.query("group=='Q2'").cash.eq(1).all()
    assert p.fills.query("group=='Q2'").empty


def test_successive_deferred_sales_fund_actual_proceeds_without_resetting_weights():
    close, scores = market()
    scores.iloc[3] = [1, 2, 3, 4]
    close.iloc[4, 0] = np.nan
    close.iloc[5:, 0] = 220.0
    close.iloc[4:6, 1] = np.nan
    close.iloc[6:, 1] = 80.0
    close.iloc[6:, 2] = 120.0
    p = simulate(close, scores)
    fillers = p.fills.query("group=='Q1' and side=='buy' and delay_sessions>0")
    # First sale realizes 1.10, already exceeding the original total target.
    # Second sale still funds both targets. Existing shares remain untouched.
    np.testing.assert_allclose(fillers.notional, [0.55, 0.55, 0.20, 0.20])
    np.testing.assert_allclose(p.nav.Q1.iloc[-1], 1.61)
    assert p.cash.query("group=='Q1'").cash.iloc[-1] == pytest.approx(0)


def test_portfolios_reconcile_to_fills_with_suspensions_and_fees():
    rng = np.random.default_rng(915)
    close, scores = market(10, sessions=50)
    close[:] = rng.lognormal(4, 0.04, size=close.shape)
    scores[:] = rng.normal(size=scores.shape)
    close[rng.random(close.shape) < 0.2] = np.nan
    p = simulate(close, scores, range(1, len(close), 5), buy_cost_bps=5, sell_cost_bps=20)
    # Each trade requires a real quote, and each daily cash change is funded.
    assert p.cash.cash.ge(p.cash.reserved_cash).all()
    assert p.cash.reserved_cash.ge(0).all()
    assert p.holdings.shares.ge(0).all()
    for fill in p.fills.itertuples():
        assert close.at[fill.execution_date, fill.asset] == fill.price
    delta = p.cash.groupby("group").cash.diff().fillna(p.cash.cash - 1)
    np.testing.assert_allclose(
        delta, p.turnover.sell_notional - p.turnover.buy_notional - p.turnover.costs, atol=1e-13
    )
    for group, book in p.cash.groupby("group"):
        np.testing.assert_allclose(book.nav, p.net_nav[group], atol=1e-13)


def test_fee_free_long_book_has_no_synthetic_launch_observation():
    close, scores = market()
    close.iloc[2:] *= 1.02
    p = simulate(close, scores, (1,), sell_cost_bps=10)
    assert p.net_returns["Q1-Q2"].iloc[0] < 0
    assert pd.isna(p.net_returns.Q1.iloc[0])
    pd.testing.assert_series_equal(p.returns.Q1, p.net_returns.Q1.dropna(), check_freq=False)
    assert p.net_nav.Q1.iloc[0] == 1
