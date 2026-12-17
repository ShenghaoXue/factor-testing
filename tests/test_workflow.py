import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from statsmodels.stats.multitest import multipletests

from factor_testing import (
    BacktestConfig,
    export_results,
    forward_returns,
    run_backtest,
)
from momentum_example import direct_momentum, load_momentum_project, main, synthetic_example


@pytest.fixture
def data():
    prices, factors, *_ = synthetic_example()
    return prices.head(120), {key: panel.head(120) for key, panel in factors.items()}


def test_bhy_families_start_from_hac_and_do_not_include_controls(data):
    prices, factors = data
    controls = {"size": np.log(prices)}
    cfg = BacktestConfig(alpha=0.1, nw_lags=4)
    result = run_backtest(prices, factors, controls=controls, config=cfg)
    for frame in (
        result.rank_ic_summary,
        result.fama_macbeth_summary,
        result.portfolio_summary.xs("Q1-Q5", level="portfolio_leg"),
    ):
        reject, adjusted, *_ = multipletests(frame.nw_pvalue, alpha=0.1, method="fdr_by")
        assert frame.nw_lags.eq(4).all()
        assert frame.family_size.eq(3).all()
        np.testing.assert_allclose(frame.bhy_pvalue, adjusted)
        np.testing.assert_array_equal(frame.bhy_reject, reject)
    for name, regression in result.regressions.items():
        assert list(regression.summary.index) == ["intercept", name, "size"]
        assert regression.summary.loc[name, "mean"] == result.fama_macbeth_summary.loc[name, "mean"]


def test_exported_tables_can_be_joined_by_name_and_date(data, tmp_path):
    prices, factors = data
    result = run_backtest(prices, factors, controls={"control": np.log(prices)})
    export_results(result, tmp_path)
    assert json.loads((tmp_path / "config.json").read_text())["horizon"] == 10
    daily = pd.read_csv(tmp_path / "regressions.csv", parse_dates=["date"])
    assert "control_control" in daily
    assert not daily.duplicated(["factor_name", "date"]).any()
    slopes = daily.groupby("factor_name", sort=False).slope.mean()
    np.testing.assert_allclose(slopes, result.fama_macbeth_summary["mean"], atol=1e-14)
    holdings = pd.read_csv(tmp_path / "holdings.csv")
    assert holdings.signal_date.lt(holdings.rebalance_date).all()
    weights = holdings.groupby(["factor_name", "group", "rebalance_date"]).weight.sum()
    np.testing.assert_allclose(weights, 1)
    for table in ("daily_returns", "nav", "rebalances"):
        assert set(pd.read_csv(tmp_path / f"{table}.csv").factor_name) == set(factors)


def test_demo_command_creates_summaries_and_plot(tmp_path):
    main(["--demo", "--summary-only", "--plot", "--output", str(tmp_path)])
    assert pd.read_csv(tmp_path / "rank_ic_summary.csv").family_size.eq(3).all()
    assert (tmp_path / "report.png").read_bytes().startswith(b"\x89PNG")
    assert not (tmp_path / "nav.csv").exists()


def test_unusable_factor_is_visible_in_the_planned_family(data):
    prices, factors = data
    factors["empty"] = prices * np.nan
    result = run_backtest(prices, factors)
    assert result.rank_ic_summary.family_size.eq(4).all()
    assert result.fama_macbeth_summary.loc["empty", "n_obs"] == 0
    assert not result.fama_macbeth_summary.loc["empty", "bhy_reject"]
    assert pd.isna(result.portfolio_summary.loc[("empty", "Q1"), "bhy_pvalue"])


def test_sparse_factor_uses_latest_prior_signal_without_filling_daily_tests(data):
    prices, factors = data
    sparse = next(iter(factors.values())).iloc[::7]
    result = run_backtest(prices, sparse)
    assert result.rank_ic.dropna().index.isin(sparse.index).all()
    p = result.portfolios["factor"]
    for date, row in p.rebalances.query("status == 'invested'").iterrows():
        assert row.signal_date == sparse.index[sparse.index < date].max()


def test_malformed_panels_and_schedule_are_rejected(data):
    prices, factors = data
    with pytest.raises(ValueError, match="unique"):
        forward_returns(pd.concat([prices, prices.head(1)]))
    with pytest.raises(ValueError, match="unique"):
        forward_returns(pd.concat([prices, prices], axis=1))
    with pytest.raises(ValueError, match="nonpositive"):
        forward_returns(-prices)
    with pytest.raises(ValueError, match="numeric row"):
        forward_returns(prices.reset_index(drop=True))
    with pytest.raises(ValueError, match="no dates or assets"):
        run_backtest(prices, prices.rename(columns=lambda s: f"x_{s}"))
    with pytest.raises(ValueError, match="trading sessions"):
        run_backtest(prices, factors, rebalance_dates=["1999-01-01"])
    with pytest.raises(ValueError, match="distinct"):
        run_backtest(prices, factors, controls=factors)
    with pytest.raises(ValueError, match="at least one"):
        run_backtest(prices, {})


def test_missing_source_explains_how_to_run_the_demo(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="--demo"):
        load_momentum_project(tmp_path)


def test_example_selects_five_day_panels_and_respects_the_common_endpoint(data, tmp_path):
    prices, _ = data
    prices = prices.iloc[:, :6].copy()
    codes = [f"{i:06d}" for i in range(6)]
    prices.columns = [f"{code}.SI" for code in codes]
    data_dir = tmp_path / "real_data"
    data_dir.mkdir()
    quotes = (
        prices.rename_axis("日期")
        .reset_index()
        .melt(id_vars="日期", var_name="指数代码", value_name="收盘价")
    )
    quotes.to_csv(data_dir / "data_index_daily_quote.csv", index=False)
    pd.DataFrame({"IndexCode": codes, "IndustryNameE": list("abcdef")}).to_csv(
        data_dir / "data_industry_sw1.csv", index=False
    )
    folder = tmp_path / "outputs" / "factors" / "indexes"
    (folder / "cleaned").mkdir(parents=True)
    rows = []
    for h in (5, 10):
        path = folder / "cleaned" / f"x{h}.pkl"
        direct_momentum(prices.iloc[:-h], h).to_pickle(path)
        rows.append((f"x{h}", h, "raw_momentum", path.relative_to(tmp_path).as_posix()))
    manifest = pd.DataFrame(
        rows, columns=["factor_name", "lookback_days", "variant", "cleaned_path"]
    )
    manifest.to_csv(folder / "factor_manifest.csv", index=False)

    output = tmp_path / "results"
    main(["--source", str(tmp_path), "--output", str(output)])
    assert pd.read_csv(output / "rank_ic_summary.csv").factor_name.tolist() == ["x5"]
    assert set(pd.read_csv(output / "holdings.csv").asset_name) == set("abcdef")
    close, panels, _, _ = load_momentum_project(tmp_path, all_factors=True)
    assert len(close) == len(prices) - 10
    assert all(x.index.equals(close.index) for x in panels.values())
    assert list(load_momentum_project(tmp_path, factor_names=["x10"])[1]) == ["x10"]
    with pytest.raises(ValueError, match="Unknown"):
        load_momentum_project(tmp_path, factor_names=["x60"])
    manifest.loc[0, "cleaned_path"] = "../outside/cleaned/x5.pkl"
    manifest.to_csv(folder / "factor_manifest.csv", index=False)
    with pytest.raises(ValueError, match="Unexpected cleaned panel"):
        load_momentum_project(tmp_path)
