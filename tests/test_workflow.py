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
    result = run_backtest(
        prices, factors, controls=controls, config=cfg, primary_models=["controlled"]
    )
    for frame in (
        result.rank_ic_summary,
        result.fama_macbeth_summary.xs("controlled", level="model"),
        result.portfolio_summary.xs(("gross", "Q1-Q5"), level=("basis", "portfolio_leg")),
    ):
        reject, adjusted, *_ = multipletests(frame.nw_pvalue, alpha=0.1, method="fdr_by")
        assert frame.nw_lags.eq(4).all()
        assert frame.family_size.eq(3).all()
        np.testing.assert_allclose(frame.bhy_pvalue, adjusted)
        np.testing.assert_array_equal(frame.bhy_reject, reject)
    for name, models in result.regressions.items():
        regression = models["controlled"]
        assert list(regression.summary.index) == ["intercept", name, "size"]
        assert (
            regression.summary.loc[name, "mean"]
            == result.fama_macbeth_summary.loc[(name, "raw", 10, "controlled"), "mean"]
        )


def test_exported_tables_can_be_joined_by_name_and_date(data, tmp_path):
    prices, factors = data
    result = run_backtest(prices, factors, controls={"control": np.log(prices)})
    export_results(result, tmp_path, png=False)
    for name in factors:
        folder = tmp_path / "factors" / name / "raw" / "horizon_10"
        daily = pd.read_csv(folder / "regression_results.csv", parse_dates=["date"])
        assert "control" in daily.term.values
        assert not daily.duplicated(["factor_name", "model", "term", "date"]).any()
        slope = daily.loc[
            (daily.term == name) & (daily.model == "controlled"), "coefficient"
        ].mean()
        np.testing.assert_allclose(
            slope,
            result.fama_macbeth_summary.loc[(name, "raw", 10, "controlled"), "mean"],
            atol=1e-14,
        )
        holdings = pd.read_csv(folder / "holdings.csv")
        assert holdings.signal_date.lt(holdings.rebalance_date).all()
        weights = holdings.groupby(["factor_name", "group", "date"]).weight.sum()
        np.testing.assert_allclose(weights, 1)
        for table in ("daily_returns", "nav", "schedule"):
            assert set(pd.read_csv(folder / f"{table}.csv").factor_name) == {name}


@pytest.mark.parametrize("options", [[], ["--demo"]])
def test_demo_command_creates_summaries_and_plot(tmp_path, options):
    main([*options, "--summary-only", "--plot", "--output", str(tmp_path)])
    assert pd.read_csv(tmp_path / "summary" / "rank_ic_summary.csv").family_size.eq(3).all()
    assert (tmp_path / "report.png").read_bytes().startswith(b"\x89PNG")
    assert not (tmp_path / "nav.csv").exists()


@pytest.mark.parametrize("selection", [["--all"], ["--factor", "value"]])
def test_saved_factor_selection_requires_a_source(selection, capsys):
    with pytest.raises(SystemExit, match="2"):
        main(selection)
    assert "require --source" in capsys.readouterr().err


def test_constant_factor_is_visible_in_the_planned_family(data):
    prices, factors = data
    factors["empty"] = prices * 0.0
    result = run_backtest(prices, factors)
    assert result.rank_ic_summary.family_size.eq(4).all()
    assert result.fama_macbeth_summary.loc[("empty", "raw", 10, "standalone"), "n_obs"] == 0
    assert not result.fama_macbeth_summary.loc[("empty", "raw", 10, "standalone"), "bhy_reject"]
    assert pd.isna(result.portfolio_summary.loc[("empty", "raw", 10, "gross", "Q1"), "bhy_pvalue"])


def test_sparse_factor_is_never_silently_forward_filled(data):
    prices, factors = data
    sparse = next(iter(factors.values())).iloc[::7]
    with pytest.raises(ValueError, match=f"{prices.index[1].date()} has 0"):
        run_backtest(prices, sparse)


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
    with pytest.raises(ValueError, match="missing from prices"):
        run_backtest(prices, prices.rename(columns=lambda s: f"x_{s}"))
    with pytest.raises(ValueError, match="trading sessions"):
        run_backtest(prices, factors, config=BacktestConfig(ic_sampling_frequency=["1999-01-01"]))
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
    assert pd.read_csv(output / "summary" / "rank_ic_summary.csv").factor_name.tolist() == ["x5"]
    assert set(
        pd.read_csv(output / "factors" / "x5" / "raw" / "horizon_10" / "holdings.csv").asset_name
    ) == set("abcdef")
    close, panels, _, _ = load_momentum_project(tmp_path, all_factors=True)
    # Ten lookback sessions at the start and ten unavailable dates at the end.
    assert close.index.equals(prices.index[10:-10])
    assert all(x.index.equals(close.index) for x in panels.values())
    assert list(load_momentum_project(tmp_path, factor_names=["x10"])[1]) == ["x10"]
    with pytest.raises(ValueError, match="Unknown"):
        load_momentum_project(tmp_path, factor_names=["x60"])
    manifest.loc[0, "cleaned_path"] = "../outside/cleaned/x5.pkl"
    manifest.to_csv(folder / "factor_manifest.csv", index=False)
    with pytest.raises(ValueError, match="Unexpected cleaned panel"):
        load_momentum_project(tmp_path)
