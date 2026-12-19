"""Check the exported experiment against the same tables used in a notebook."""

import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from factor_testing import BacktestConfig, export_results, plot_factor, run_backtest


@pytest.fixture(scope="module")
def inputs():
    rng = np.random.default_rng(564)
    dates = pd.bdate_range("2024-01-01", periods=51)
    columns = [f"asset_{i}" for i in range(12)]

    def panel():
        return pd.DataFrame(rng.normal(size=(len(dates), 12)), index=dates, columns=columns)

    prices = 100 * np.exp(panel().cumsum() / 70)
    industries = pd.DataFrame({s: "AB"[i % 2] for i, s in enumerate(columns)}, index=dates)
    return prices, panel(), industries, np.exp(panel())


@pytest.fixture(scope="module")
def run(inputs):
    prices, factor, industries, caps = inputs
    return run_backtest(
        prices,
        {"momentum": factor},
        industries=industries,
        market_caps=caps,
        config=BacktestConfig(
            horizons=(1, 5),
            versions=("raw", "neutralized"),
            primary_horizon=5,
            execution_lag=2,
            ic_sampling_frequency=2,
            buy_cost_bps=5,
        ),
    )


def test_hybrid_csv_export(run, tmp_path):
    names = {col: col.upper() for col in run.cases["momentum", "raw", 1].scores.columns}
    export_results(run, tmp_path, asset_names=names, png=False)
    assert not list(tmp_path.rglob("*.png"))
    summaries = tmp_path / "summary"
    assert {p.stem for p in summaries.glob("*.csv")} == {
        "rank_ic_summary",
        "fama_macbeth_summary",
        "portfolio_summary",
        "robustness_summary",
        "data_quality_summary",
    }
    ic_summary = pd.read_csv(summaries / "rank_ic_summary.csv")
    assert set(ic_summary["version"]) == {"raw", "neutralized"}
    assert len(ic_summary) == 4
    assert ic_summary["family_size"].eq(4).all()
    for (name, version, horizon), case in run.cases.items():
        folder = tmp_path / "factors" / name / version / f"horizon_{horizon:02d}"
        for file in folder.glob("*.csv"):
            frame = pd.read_csv(file)
            assert frame.factor_name.eq(name).all()
            assert frame.horizon.eq(horizon).all()
            assert frame.version.eq(version).all()
        holdings = pd.read_csv(folder / "holdings.csv")
        assert holdings.asset_name.eq(holdings.asset.map(names)).all()
        assert "asset_name" not in case.portfolio.holdings
        nav = pd.read_csv(folder / "nav.csv")
        np.testing.assert_allclose(nav.loc[nav.basis == "net", "Q1"], case.portfolio.net_nav.Q1)
        np.testing.assert_allclose(nav.loc[nav.basis == "gross", "Q1"], case.portfolio.nav.Q1)
        ic = pd.read_csv(folder / "rank_ic.csv")
        np.testing.assert_allclose(ic.rank_ic, case.rank_ic, equal_nan=True)
        np.testing.assert_allclose(ic.cumulative_ic, case.rank_ic.cumsum(), equal_nan=True)
        estimates = pd.read_csv(folder / "regression_results.csv")
        for model, fit in case.regressions.items():
            values = estimates.loc[(estimates.model == model) & (estimates.term == name)]
            np.testing.assert_allclose(values.coefficient, fit.coefficients[name], equal_nan=True)
        for file in (
            "samples",
            "ic_comparison",
            "regression_comparison",
            "schedule",
            "orders",
            "fills",
            "turnover",
            "cash",
            "data_quality",
            "exclusions",
        ):
            assert (folder / f"{file}.csv").is_file()


def test_summary_only(run, tmp_path):
    export_results(run, tmp_path, summary_only=True)
    assert {p.name for p in tmp_path.iterdir()} == {"config.json", "summary"}
    assert json.loads((tmp_path / "config.json").read_text())["execution_lag"] == 2
    with pytest.raises(ValueError, match="CSV"):
        export_results(run, tmp_path, csv=False, png=False)


def test_png_only_and_overview(run, tmp_path):
    export_results(run, tmp_path, csv=False)
    assert not list(tmp_path.rglob("*.csv"))
    root = tmp_path / "factors" / "momentum"
    assert {p.name for p in (root / "comparison").iterdir()} == {
        "ic_decay.png",
        "neutralization_comparison.png",
    }
    assert len(list(root.rglob("*.png"))) == 5 * 4 + 2
    for file in root.rglob("*.png"):
        with Image.open(file) as image:
            assert image.format == "PNG"
            assert image.width > image.height > 500
            image.verify()
    fig = plot_factor(run, "momentum")
    assert any("5-session" in t.get_text() for t in fig.texts)
    with pytest.raises(KeyError):
        plot_factor(run, "momentum", horizon=20)


def test_portable_case_paths_and_empty_series(inputs, tmp_path):
    prices, factor, *_ = inputs
    names = ["../abc", "a/b", "A_B", "X" * 300, "动量", "NUL"]
    run = run_backtest(prices, {name: factor for name in names})
    export_results(run, tmp_path, png=False)
    mapping = json.loads((tmp_path / "config.json").read_text())["factor_directories"]
    assert len({v.casefold() for v in mapping.values()}) == len(names)
    for name in names:
        folder = tmp_path / "factors" / mapping[name]
        assert folder.resolve().parent == (tmp_path / "factors").resolve()
        assert pd.read_csv(folder / "raw/horizon_10/rank_ic.csv").factor_name.eq(name).all()

    empty = run_backtest(prices, {"empty": factor * np.nan})
    export_results(empty, tmp_path / "empty")
    assert len(list((tmp_path / "empty").rglob("*.png"))) == 5
    assert plot_factor(empty, "empty").axes
