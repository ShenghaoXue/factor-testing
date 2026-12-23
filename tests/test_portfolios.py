"""Worked examples of close-to-close accounting with drifting weights."""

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


def market(n=10, sessions=8):
    index = pd.bdate_range("2024-01-01", periods=sessions)
    close = pd.DataFrame(100.0, index=index, columns=list("abcdefghijkl"[:n]))
    scores = close.copy()
    scores[:] = np.arange(n, 0, -1)
    return close, scores


def simulate(close, scores, rows=(1, 4), *, external=None, **opts):
    config = BacktestConfig(horizon=5, **opts)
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
    np.testing.assert_allclose(p.nav.Baseline.iloc[:3], [1.02, 1.03, 1.06])
    np.testing.assert_allclose(p.nav["Q1-Q5"], p.nav.Q1)
    pd.testing.assert_frame_equal(p.nav, p.net_nav)
    pd.testing.assert_frame_equal(close, original)
    at_reset = p.holdings.query("date == rebalance_date and group == 'Q1'")
    np.testing.assert_allclose(at_reset.weight, 0.5)
    assert at_reset.signal_date.lt(at_reset.rebalance_date).all()
    assert p.rebalances.partial_period.tolist() == [False, True]
    assert p.nav.index[-1] == close.index[-1]


def test_signal_moves_with_lag_and_no_lookahead():
    close, scores = market()
    scores.iloc[1] = np.arange(10)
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


@pytest.mark.parametrize("missing", ["factor", "price", "both"])
@pytest.mark.parametrize("execution_quote", [True, False])
def test_missing_signal_observation_forces_exit_at_best_known_close(missing, execution_quote):
    close, scores = market()
    close.iloc[2:, 0] = 80
    if missing in ("price", "both"):
        close.iloc[3, 0] = np.nan
    if missing in ("factor", "both"):
        scores.iloc[3, 0] = np.nan
    close.iloc[4, 0] = 160 if execution_quote else np.nan
    close.iloc[5:, 0] = 500  # The sold position must never earn the reopening jump.
    original = close.copy()
    p = simulate(close, scores)
    pd.testing.assert_frame_equal(close, original)
    assert p.rebalances.n_eligible.tolist() == [10, 9]
    expected_date = 4 if execution_quote else (3 if missing == "factor" else 2)
    expected_price = 160 if execution_quote else 80
    for group in ("Q1", "Baseline"):
        sales = p.fills.query("asset == 'a' and side == 'sell'")
        sale = sales.loc[sales.group == group].iloc[0]
        assert sale.signal_date == close.index[3]
        assert sale.execution_date == sale.rebalance_date == close.index[4]
        assert sale.price_date == close.index[expected_date]
        assert sale.price == expected_price
        assert p.holdings.query("group == @group and asset == 'a'").date.max() == close.index[1]
    expected_nav = 0.5 + 0.005 * expected_price
    np.testing.assert_allclose(p.nav.Q1.loc[close.index[4] :], expected_nav)
    assert p.turnover.previous_close_sales.sum() == (0 if execution_quote else 2)
    assert p.fills.execution_date.max() == close.index[4]


def test_missing_execution_price_drops_buyer_without_changing_signal_ranks():
    close, scores = market()
    close.iloc[1:4, 0] = np.nan
    close.iloc[4, 0] = 50
    p = simulate(close, scores, (1,), buy_cost_bps=100)
    assert p.rebalances.n_eligible.item() == 10
    assert p.rebalances.n_unquoted_at_execution.item() == 1
    assert p.rebalances.n_Q1.item() == 1
    assert p.fills.query("group == 'Q1'").asset.tolist() == ["b"]
    assert p.fills.query("group == 'Q2'").asset.tolist() == ["c", "d"]
    assert "a" not in p.fills.asset.to_list()
    assert p.cash.query("group=='Q1'").cash.eq(0).all()
    np.testing.assert_allclose(p.net_nav.Q1, 1 / 1.01)
    assert p.fills.execution_date.eq(close.index[1]).all()


def test_unquoted_execution_forces_even_retained_names_out_and_can_empty_group():
    close, scores = market()
    close.iloc[3, :2] = [120, 100]
    close.iloc[4:, :2] = np.nan
    p = simulate(close, scores, sell_cost_bps=100)
    assert p.rebalances.status.tolist() == ["invested", "empty_group"]
    assert p.rebalances.n_Q1.tolist() == [2, 0]
    sales = p.fills.query("group=='Q1' and side=='sell'")
    np.testing.assert_allclose(sales.price, [120, 100])
    assert sales.price_date.eq(close.index[3]).all()
    assert sales.execution_date.eq(close.index[4]).all()
    assert p.orders.status.eq("filled").all()
    assert p.cash.query("group=='Q1'").cash.iloc[-1] == pytest.approx(1.1 * 0.99)
    assert p.cash.stale_count.eq(0).all()


def test_suspended_sales_fund_replacement_positions_on_schedule():
    close, scores = market()
    scores.iloc[3] = np.arange(10)
    close.iloc[3, :2] = [80, 120]
    close.iloc[4:6, :2] = np.nan
    close.iloc[6:, :2] = [300, 200]
    p = simulate(close, scores, buy_cost_bps=100, sell_cost_bps=200)
    second = p.fills.query("group=='Q1' and execution_date==@close.index[4]")
    assert second.asset.tolist() == ["a", "b", "i", "j"]
    np.testing.assert_allclose(second.notional[:2], np.array([0.4, 0.6]) / 1.01)
    np.testing.assert_allclose(second.notional[2:], 0.5 * 0.98 / 1.01**2)
    assert p.net_nav.Q1.iloc[-1] == pytest.approx(0.98 / 1.01**2)
    assert p.fills.execution_date.isin(close.index[[1, 4]]).all()


def test_independent_buy_sell_costs_turnover_net_spread_and_launch():
    close, scores = market()
    scores.iloc[3] = np.arange(10)
    p = simulate(close, scores, buy_cost_bps=100, sell_cost_bps=200)
    np.testing.assert_allclose(p.nav.Q1, 1)
    assert p.net_nav.Q1.iloc[0] == pytest.approx(1 / 1.01)
    assert p.net_nav.Q1.iloc[-1] == pytest.approx(0.98 / 1.01**2)
    assert p.net_returns["Q1-Q5"].iloc[0] == pytest.approx(-0.03 / 1.01)
    assert p.net_returns["Q1-Q5"].loc[close.index[4]] == pytest.approx(-0.03 * (1 + 0.98 / 1.01))
    turnover = p.turnover.query("group=='Q1'").turnover
    assert turnover.iloc[0] == pytest.approx(0.5 / 1.01)
    assert turnover.iloc[3] == pytest.approx(0.5 * (1 + 0.98 / 1.01))
    assert p.fills.cost.sum() == pytest.approx(p.turnover.costs.sum())
    assert p.cash.cash.min() >= 0


def test_ties_preserved_by_average_rank_or_deterministically_split():
    close, scores = market()
    scores.iloc[0] = [10, 9, 9, 7, 6, 5, 4, 3, 2, 1]
    p = simulate(close, scores, (1,))
    assert p.rebalances.n_Q1.item() == 3
    assert p.rebalances.n_Q2.item() == 1
    split = simulate(close, scores, (1,), tie_method="ordinal")
    assert split.rebalances.n_Q1.item() == 2
    assert split.fills.query("group=='Q1'").asset.tolist() == ["a", "b"]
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
        {"n_groups": 2},
        {"n_groups": 7},
        {"n_groups": 5.0},
        {"missing_policy": "impute"},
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
    config = BacktestConfig(horizon=5, n_groups=5)
    p = simulate_portfolios(close, scores, close.index[[1]], config)
    assert p.rebalances.status.item() == "empty_group"
    assert p.rebalances.n_Q3.item() == 0
    assert p.cash.query("group=='Q3'").cash.eq(1).all()
    assert p.fills.query("group=='Q3'").empty


def test_portfolios_reconcile_to_fills_with_suspensions_and_fees():
    rng = np.random.default_rng(915)
    close, scores = market(10, sessions=50)
    close[:] = rng.lognormal(4, 0.04, size=close.shape)
    scores[:] = rng.normal(size=scores.shape)
    close[rng.random(close.shape) < 0.2] = np.nan
    p = simulate(close, scores, range(1, len(close), 5), buy_cost_bps=5, sell_cost_bps=20)
    # Only sales may use the last observed quote. Cash changes must be funded.
    assert p.cash.cash.ge(0).all()
    assert p.holdings.shares.gt(0).all()
    for fill in p.fills.itertuples():
        assert fill.execution_date == fill.rebalance_date
        observed = close.loc[: fill.execution_date, fill.asset].dropna()
        assert fill.price_date == observed.index[-1]
        assert fill.price == observed.iloc[-1]
        if fill.side == "buy":
            assert fill.price_date == fill.execution_date
            assert pd.notna(close.at[fill.signal_date, fill.asset])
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
    assert p.net_returns["Q1-Q5"].iloc[0] < 0
    assert pd.isna(p.net_returns.Q1.iloc[0])
    pd.testing.assert_series_equal(p.returns.Q1, p.net_returns.Q1.dropna(), check_freq=False)
    assert p.net_nav.Q1.iloc[0] == 1


def test_lagged_sale_can_use_a_close_between_signal_and_execution():
    close, scores = market()
    # The first signal holds a. The next signal loses the score, and the
    # last observable price before execution arrives a day after the signal.
    scores.iloc[3, 0] = np.nan
    close.iloc[4, 0] = 76.0
    close.iloc[5, 0] = np.nan
    close.iloc[6, 0] = 940.0
    p = simulate(close, scores, (2, 5), execution_lag=2)
    sale = p.fills.query("group=='Q1' and asset=='a' and side=='sell'").iloc[0]
    assert sale.signal_date == close.index[3]
    assert sale.price_date == close.index[4]
    assert sale.execution_date == close.index[5]
    assert sale.price == 76
    compact = simulate(close, scores, (2, 5), execution_lag=2, retain_audit=False)
    pd.testing.assert_frame_equal(compact.turnover, p.turnover)
    pd.testing.assert_frame_equal(compact.nav, p.nav)


def test_asset_without_any_price_history_cannot_enter_on_its_first_quote():
    close, scores = market()
    close.iloc[:2, 0] = np.nan
    scores.iloc[:2, 0] = np.nan
    p = simulate(close, scores, (1, 2, 3))
    buys = p.fills.query("asset == 'a'")
    assert buys.signal_date.eq(close.index[2]).all()
    assert buys.execution_date.eq(close.index[3]).all()
    assert set(buys.group) == {"Q1", "Baseline"}
    assert p.cash.nav.notna().all()
