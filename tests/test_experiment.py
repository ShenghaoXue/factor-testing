"""End-to-end statistical checks across horizons, samplers and model families."""

import json

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests

from factor_testing import BacktestConfig, export_results, forward_returns, run_backtest


@pytest.fixture
def market():
    rng = np.random.default_rng(893)
    dates = pd.bdate_range("2024-01-01", periods=149).delete([10, 40])
    columns = list("abcdefghijkl")

    def sample():
        return pd.DataFrame(rng.normal(size=(len(dates), len(columns))), dates, columns)

    prices = 100 * np.exp(sample().cumsum() / 100)
    industries = pd.DataFrame({c: i % 3 for i, c in enumerate(columns)}, index=dates)
    return prices, {"value": sample(), "momentum": sample()}, industries, np.exp(sample())


@pytest.mark.parametrize("cleaning", ["none", "standard"])
@pytest.mark.parametrize("version", ["raw", "neutralized"])
def test_cleaning_and_neutralization_are_independently_optional(market, cleaning, version):
    prices, factors, industries, caps = market
    scores = factors["value"].head(8).copy()
    scores.iloc[0, 0] = 1000
    scores.iloc[1, 1] = np.nan
    cfg = BacktestConfig(horizon=1, versions=(version,), cleaning=cleaning)
    exposures = {"industries": industries, "market_caps": caps} if version == "neutralized" else {}
    run = run_backtest(prices.head(8), scores, config=cfg, **exposures)
    assert list(run.cases) == [("factor", version, 1)]
    actual = run.case("factor").scores
    pd.testing.assert_frame_equal(actual.isna(), scores.isna(), check_names=False)

    expected = scores.iloc[0]
    if cleaning == "standard":
        radius = 3 * expected.std()
        expected = expected.clip(expected.median() - radius, expected.median() + radius)
        expected = (expected - expected.mean()) / expected.std()
    if version == "neutralized":
        design = np.column_stack(
            [pd.get_dummies(industries.iloc[0], dtype=float), np.log(caps.iloc[0])]
        )
        expected = expected - design @ np.linalg.lstsq(design, expected, rcond=None)[0]
    np.testing.assert_allclose(actual.iloc[0], expected, atol=1e-12)


def test_schedules_fixed_labels_nonoverlapping_and_common(market):
    prices, factors, *_ = market
    trading = prices.index
    cfg = BacktestConfig(
        horizons=(5, 20),
        primary_horizon=20,
        execution_lag=2,
        ic_sampling_frequency=5,
        fmb_sampling_frequency=1,
        rolling_window=3,
    )
    r = run_backtest(prices, factors, config=cfg)
    case = r.case("value")
    assert case is r.cases["value", "raw", 20]
    assert case.schedule.equals(trading[~trading.to_period("M").duplicated()][1:])
    assert case.rank_ic.index.equals(trading[::5])
    assert case.regressions["standalone"].coefficients.index.equals(trading)
    expected = prices.iloc[22] / prices.iloc[2] - 1
    assert case.rank_ic.iloc[0] == pytest.approx(
        spearmanr(factors["value"].iloc[0], expected).statistic
    )
    assert case.rolling_ic.iloc[2] == pytest.approx(case.rank_ic.iloc[:3].mean())
    assert case.samples.ic_common.equals(r.case("value", horizon=5).samples.ic_common)
    assert (
        r.case("value", horizon=5).comparison.loc["full", "n_obs"]
        > case.comparison.loc["full", "n_obs"]
    )
    assert case.comparison.loc["common_dates", "n_obs"] == case.rank_ic.count()
    assert (
        case.regression_comparison.loc[("standalone", "common_dates"), "n_obs"] == len(prices) - 22
    )
    assert case.comparison.loc["full", "overlap_lags"] == 3
    assert case.regression_comparison.loc[("standalone", "full"), "overlap_lags"] == 19
    offsets = r.robustness_summary.xs(("value", "raw", 20, "rank_ic"), level=[0, 1, 2, 3])
    assert len(offsets) == 4
    for offset in range(4):
        ix = trading[offset * 5 :: 20]
        assert trading[case.samples[f"ic_offset_{offset}"]].equals(ix)
        row = offsets.loc[("rank_ic", offset)]
        assert row["mean"] == pytest.approx(case.rank_ic.loc[ix].mean())
        assert row.nw_t_offset_median == pytest.approx(offsets.nw_t.median())
    assert (
        len(r.robustness_summary.xs(("value", "raw", 20, "fama_macbeth"), level=[0, 1, 2, 3])) == 20
    )


def test_independent_weekly_custom_sampling_and_holidays(market):
    prices, factors, *_ = market
    calendar = prices.index
    selected = calendar[[0, 2, 5, 7, 14, 17, 24, 25, 26, 49, 56]]
    cfg = BacktestConfig(horizon=5, ic_sampling_frequency="weekly", fmb_sampling_frequency=selected)
    c = run_backtest(prices, factors["momentum"], config=cfg).case("factor")
    assert c.rank_ic.index.equals(calendar[calendar.day_of_week == 4][: len(c.rank_ic)])
    assert c.regressions["standalone"].coefficients.index.equals(selected)
    assert (calendar[10].weekday(), calendar[14].weekday()) == (1, 0)
    assert c.schedule[:3].equals(calendar[[5, 10, 14]])
    assert c.portfolio.rebalances.signal_date.iloc[1] == calendar[9]
    for idx in c.samples.filter(regex="^fmb_offset_").columns:
        mask = c.samples[idx]
        assert calendar[mask].isin(selected).all()
        assert (np.diff(np.where(mask)[0]) >= 5).all()
    assert c.regression_comparison.loc[("standalone", "full"), "overlap_lags"] == 2


def test_missing_endpoints_are_local_and_never_move_labels(market):
    prices, factors, *_ = market
    scores = factors["value"]
    prices.iloc[[1, 3, 6], [0, 1, 2]] = np.nan
    prices.iloc[1, 1] = prices.iloc[0, 1]
    prices.iloc[6, 1] = prices.iloc[7, 1]
    result = run_backtest(prices, scores, config=BacktestConfig(horizon=5))
    future = result.labels[5]
    assert future.iloc[0, 1] == pytest.approx(prices.iloc[6, 1] / prices.iloc[1, 1] - 1)
    assert future.iloc[0, [0, 2]].isna().all() and future.tail(6).isna().all().all()
    assert result.case("factor").samples.ic_n_assets.iloc[0] == 10
    assert result.case("factor").quality.missing_endpoints.iloc[0] == 2
    assert result.case("factor").regressions["standalone"].diagnostics.n_assets.iloc[0] == 10
    with pytest.raises(ValueError, match="execution_lag"):
        forward_returns(prices, 5, execution_lag=0)


def test_all_models_with_matched_raw_and_dependent_adjustment(market, tmp_path):
    prices, factors, industries, caps = market
    industries = industries.astype(float)
    industries.iloc[:, 1] = np.nan
    control = np.log(prices)
    cfg = BacktestConfig(
        horizons=(1, 10),
        versions=("raw", "neutralized"),
        cleaning="standard",
        missing_policy="exclude",
        ic_sampling_frequency=2,
    )
    r = run_backtest(
        prices,
        factors,
        industries=industries,
        market_caps=caps,
        controls={"other": control},
        joint_models={"joint": list(factors)},
        primary_models=["controlled", "joint"],
        config=cfg,
    )
    c = r.case("momentum")
    assert c.samples.ic_matched_n_assets.iloc[0] == 11 and c.samples.ic_n_assets.iloc[0] == 12
    assert c.samples.ic_matched_estimate.iloc[0] == pytest.approx(
        spearmanr(c.scores.iloc[0].drop("b"), r.labels[1].iloc[0].drop("b")).statistic
    )
    assert c.regressions["joint"] is r.case("value").regressions["joint"]
    assert c.regressions["joint"].coefficients.index.equals(prices.index[::2])
    assert list(c.regressions["joint"].coefficients) == ["intercept", "value", "momentum", "other"]
    assert r.rank_ic_summary.family_size.eq(8).all()
    s = r.fama_macbeth_summary
    assert s.loc[~s.primary_model].bhy_pvalue.isna().all()
    assert s.loc[s.primary_model].family_size.eq(16).all()
    for f in (r.rank_ic_summary, s.loc[s.primary_model]):
        adjusted = multipletests(f.nw_pvalue.fillna(1), method="fdr_by")[1]
        np.testing.assert_allclose(f.bhy_pvalue, adjusted)
    export_results(r, tmp_path, png=False, summary_only=True)
    metadata = json.loads((tmp_path / "config.json").read_text())
    assert metadata["ic_dates"] == metadata["fmb_dates"]
    assert metadata["two_week_anchor"] == "2024-01-01"
    assert metadata["regression_models"][-1]["controls"] == ["other"]


def test_explicit_and_individual_hypotheses(market):
    prices, factors, *_ = market
    cfg = BacktestConfig(horizons=(5, 10), family_mode="individual")
    r = run_backtest(prices, factors, config=cfg)
    np.testing.assert_allclose(r.rank_ic_summary.bhy_pvalue, r.rank_ic_summary.nw_pvalue)
    custom = run_backtest(
        prices,
        factors,
        config=cfg,
        family_key=lambda t: f"{t.factor_name}/{t.diagnostic}/{t.basis}/{t.portfolio_leg}",
    )
    assert custom.rank_ic_summary.family_size.eq(2).all()
    assert custom.portfolio_summary.family_size.eq(2).all()
    assert custom.metadata["custom_families"]


@pytest.mark.parametrize(
    "params",
    [
        {"horizon": 2},
        {"horizons": (1, 5, 5)},
        {"horizons": (5,), "primary_horizon": 1},
        {"execution_lag": 0},
        {"ic_sampling_frequency": 0},
        {"fmb_sampling_frequency": "friday"},
        {"n_groups": 1},
        {"nw_lags": -1},
        {"alpha": 1},
        {"tie_method": "random"},
        {"buy_cost_bps": -1},
        {"sell_cost_bps": np.inf},
        {"benchmark": "unknown"},
        {"cleaning": "unknown"},
        {"rebalance_timing": "first"},
        {"versions": ("raw", "raw")},
        {"rolling_window": 0},
    ],
)
def test_invalid_settings(params):
    with pytest.raises(ValueError):
        BacktestConfig(**params)


def test_empty_calendar_sample_keeps_planned_candidates(market):
    prices, factors, *_ = market
    r = run_backtest(
        prices.head(2),
        factors["value"].head(2),
        config=BacktestConfig(ic_sampling_frequency="monthly"),
    )
    assert r.rank_ic_summary.n_obs.item() == 0
    assert not r.fama_macbeth_summary.bhy_reject.item()
    assert r.portfolios["factor"].nav.empty
    assert r.robustness_summary.empty


def test_model_names_cannot_change_matched_estimates(market):
    prices, factors, *_ = market
    case = run_backtest(prices, factors, joint_models={"estimate_standalone": tuple(factors)}).case(
        "value"
    )
    slopes = case.regression_comparison.loc["standalone"]
    assert slopes.loc["full", "mean"] == pytest.approx(slopes.loc["matched", "mean"])
    assert slopes.loc["full", "n_obs"] == slopes.loc["matched", "n_obs"]


def test_matched_versions_share_dates_when_one_fit_is_degenerate(market):
    prices, factors, industries, caps = market
    scores = factors["value"]
    scores.iloc[0] = np.log(caps.iloc[0])
    cfg = BacktestConfig(versions=("raw", "neutralized"))
    r = run_backtest(prices, scores, config=cfg, industries=industries, market_caps=caps)
    raw = r.case("factor")
    cleaned = r.case("factor", version="neutralized")
    assert raw.samples.ic_valid.iloc[0] and not raw.samples.ic_matched.iloc[0]
    assert raw.samples.ic_matched.equals(cleaned.samples.ic_matched)
    assert raw.samples.fmb_matched_valid_standalone.equals(
        cleaned.samples.fmb_matched_valid_standalone
    )
    assert raw.comparison.loc["matched", "n_obs"] == cleaned.comparison.loc["matched", "n_obs"]
    assert raw.comparison.loc["full", "n_obs"] > raw.comparison.loc["matched", "n_obs"]


def test_partial_asset_mismatch_stops_before_cleaning(market):
    prices, factors, *_ = market
    factors["momentum"] = factors["momentum"].rename(columns={"a": "unknown_stock"})
    factors["value"] = factors["value"].rename(columns={"b": "unknown_value"})
    with pytest.raises(ValueError, match="missing from prices") as exc:
        run_backtest(prices, factors, config=BacktestConfig(versions=("neutralized",)))
    assert "unknown_stock" in str(exc.value)
    assert "unknown_value" in str(exc.value)


def test_warn_reports_required_data_across_entire_batch_once(market):
    prices, factors, industries, caps = market
    prices.iloc[4, 0] = np.nan
    factors["value"].iloc[5, 0] = np.nan
    factors["value"] = factors["value"].iloc[:, :-1]
    weights = prices * 0 + 1
    weights.iloc[4, 0] = 1
    industries = industries.astype("Int64")
    industries.iloc[1, 1] = pd.NA
    caps.iloc[-1, -1] = np.nan
    weights.iloc[8, 0] = np.nan
    cfg = BacktestConfig(
        horizons=(1, 5, 10),
        versions=("raw", "neutralized"),
        aggregate_by_industry=True,
        missing_policy="warn",
    )
    with pytest.warns(UserWarning) as caught, pytest.raises(ValueError, match="required data"):
        run_backtest(
            prices,
            factors,
            industries=industries,
            market_caps=caps,
            industry_weights=weights,
            config=cfg,
        )
    assert len(caught) == 1
    message = str(caught[0].message)
    for reason, row, col in (
        ("missing_industry", 1, "b"),
        ("missing_market_cap", -1, "l"),
        ("missing_industry_weight", 8, "a"),
    ):
        assert f"{reason} on {prices.index[row].date()} [{col}]" in message
    assert str(prices.index[4].date()) not in message
    assert str(prices.index[5].date()) not in message


@pytest.mark.parametrize("n", [5, 10])
def test_daily_capacity_uses_joint_mask_on_non_rebalance_and_final_dates(market, n):
    prices, factors, *_ = market
    scores = factors["momentum"].iloc[:, : n + 1].copy()
    scores.iloc[[2, -1], 0] = np.nan
    prices.iloc[[2, -1], 1] = np.nan
    cfg = BacktestConfig(n_groups=n, horizons=(5, 20), ic_sampling_frequency="monthly")
    with pytest.raises(ValueError, match=f"at least {n} assets") as exc:
        run_backtest(prices, scores, config=cfg)
    for date in prices.index[[2, -1]]:
        assert str(exc.value).count(f"{date.date()} has {n - 1}") == 1


def test_coverage_rechecked_after_exclusion_and_neutralization(market):
    prices, factors, industries, caps = market
    caps.iloc[3, :3] = np.nan
    caps.iloc[4] = 1
    with pytest.raises(ValueError, match="at least 10") as exc:
        run_backtest(
            prices,
            factors,
            industries=industries,
            market_caps=caps,
            config=BacktestConfig(
                versions=("raw", "neutralized"), n_groups=10, missing_policy="exclude"
            ),
        )
    message = str(exc.value)
    assert f"value/neutralized on {prices.index[3].date()} has 9" in message
    assert f"momentum/neutralized on {prices.index[4].date()} has 0 (rank_deficient)" in message
    assert "/raw" not in message


def test_exact_deciles_and_unneeded_data_do_not_trigger_warnings(market):
    prices, factors, industries, caps = market
    scores = factors["value"]
    scores.iloc[0, 0] = np.nan
    prices.iloc[0, 1] = np.nan
    cfg = BacktestConfig(n_groups=10, min_assets=12, horizon=1, cleaning="standard")
    case = run_backtest(
        prices, scores, config=cfg, industries=industries * np.nan, market_caps=caps * np.nan
    ).case("factor")
    assert case.quality.n_available.iloc[0] == 10
    assert pd.isna(case.scores.iloc[0, 0])
    first = case.portfolio.rebalances.iloc[0]
    assert first.status == "invested" and first.n_eligible == 10
    assert all(first[f"n_Q{i}"] == 1 for i in range(1, 11))
    buys = case.portfolio.fills.query("signal_date == @prices.index[0]")
    assert set(buys.asset) == set(scores.columns[2:])
    assert not case.samples.ic_valid.iloc[0]


@pytest.mark.parametrize("separate", [True, False])
def test_industry_portfolio_and_labels_use_supplied_industry_closes(market, separate):
    stocks, factors, _, _ = market
    stocks = stocks.iloc[:10]
    scores = factors["value"].iloc[:10].copy()
    scores[:] = np.arange(12)
    names = list("ABCDEF")
    industries = pd.DataFrame([np.repeat(names, 2)] * len(stocks), stocks.index, stocks.columns)
    weights = scores * 0 + 1
    weights.iloc[:, 1::2] = 3
    industry_px = pd.DataFrame(100.0, stocks.index, names)
    industry_px.iloc[2:, -1] = 125
    industry_px.iloc[3, -1] = np.nan
    scores.iloc[1, -1] = np.nan
    stocks = stocks.copy()
    stocks.iloc[2, -1] = np.nan
    inputs = stocks if separate else pd.concat([stocks, industry_px], axis=1)
    result = run_backtest(
        inputs,
        scores,
        industries=industries,
        industry_weights=weights,
        industry_prices=industry_px.iloc[::-1] if separate else None,
        config=BacktestConfig(horizon=1, aggregate_by_industry=True, benchmark="universe"),
    )
    case = result.case("factor")
    assert result.labels[1].columns.tolist() == names
    assert result.labels[1].iloc[0, -1] == pytest.approx(0.25)
    assert pd.isna(result.labels[1].iloc[1, -1])
    np.testing.assert_allclose(case.scores.F.iloc[:3], [10.75, 10, 10])
    assert case.quality.n_available.iloc[3] == 5
    assert set(case.portfolio.holdings.asset) == set(names)
    assert case.portfolio.returns.Q1.iloc[0] == pytest.approx(0.125)
    sale = case.portfolio.fills.query("group=='Q1' and side=='sell' and asset=='F'").iloc[-1]
    assert sale.price == 125
    assert sale.price_date == stocks.index[2]
    assert sale.execution_date == stocks.index[3]
    assert result.data_quality_summary.previous_close_sales.item() == 2
    pd.testing.assert_frame_equal(result.inputs["factor"], scores, check_names=False)


def test_aggregation_validates_industry_prices_and_counts_industries(market):
    prices, factors, industries, caps = market
    cfg = BacktestConfig(aggregate_by_industry=True)
    kwargs = dict(industries=industries, industry_weights=caps, config=cfg)
    with pytest.raises(ValueError, match="price columns for industries"):
        run_backtest(prices, factors, **kwargs)
    industry_prices = pd.DataFrame(100.0, prices.index, columns=range(3))
    with pytest.raises(ValueError, match="has 3"):
        run_backtest(prices, factors, industry_prices=industry_prices, **kwargs)


def test_exclusion_only_removes_a_holding_for_the_affected_signal(market):
    prices, factors, industries, _ = market
    prices = prices.iloc[:6]
    scores = factors["value"].iloc[:6].copy()
    scores[:] = np.arange(12)
    industries = industries.iloc[:6].astype("Int64")
    industries.iloc[1, -1] = pd.NA
    cfg = BacktestConfig(
        horizon=1, versions=("neutralized",), neutralize_size=False, missing_policy="exclude"
    )
    case = run_backtest(prices, scores, industries=industries, config=cfg).case("factor")
    trades = case.portfolio.fills.query("asset=='l' and group=='Baseline'").head(3)
    assert trades.side.tolist() == ["buy", "sell", "buy"]
    assert trades.execution_date.tolist() == prices.index[1:4].tolist()
    assert case.exclusions.asset.tolist() == ["l"]
    assert case.quality.n_available.tolist() == [12, 11, 12, 12, 12, 12]
