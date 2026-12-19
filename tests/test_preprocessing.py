"""Checks against the notebook cleaner and an independent dummy-variable regression."""

import numpy as np
import pandas as pd
import pytest

from factor_testing.config import BacktestConfig
from factor_testing.preprocessing import clean_cross_section, neutralize, prepare_factors


@pytest.fixture
def panels():
    dates = pd.date_range("2025-01-02", periods=4, name="date")
    assets = [f"asset{i:02d}" for i in range(15)]
    rng = np.random.default_rng(74)
    scores = pd.DataFrame(rng.normal(size=(4, 15)), index=dates, columns=assets)
    industries = pd.DataFrame(
        [list("AAAAABBBBBCCCCC")] * 4, index=dates, columns=assets, dtype="string"
    )
    caps = pd.DataFrame(np.exp(rng.normal(size=(4, 15))), index=dates, columns=assets)
    return scores, industries, caps


def test_notebook_preset_matches_reference_without_mutating_input(panels):
    scores, _, _ = panels
    scores.iloc[0, 0] = 1e6
    scores.iloc[0, -1] = np.nan
    scores.iloc[1] = np.nan
    scores.iloc[2] = 5.0
    scores.iloc[3, 1:] = np.nan
    original = scores.copy()
    day = scores.iloc[0]
    m, s = day.median(), day.std()
    expected = day.clip(m - 3 * s, m + 3 * s).fillna(m)
    expected = (expected - expected.mean()) / expected.std()
    prepared = prepare_factors(scores, BacktestConfig(cleaning="notebook"))["raw"]
    pd.testing.assert_frame_equal(scores, original)
    pd.testing.assert_frame_equal(prepared.scores, clean_cross_section(scores))
    pd.testing.assert_series_equal(prepared.scores.iloc[0], expected)
    assert prepared.scores.iloc[1].isna().all()
    assert prepared.scores.iloc[2:].eq(0).all().all()
    assert prepared.quality.n_score_imputed.tolist() == [1, 0, 0, 14]
    assert prepared.quality.coverage_after.tolist() == [1, 0, 1, 1]
    assert prepared.quality.status.tolist() == ["ok", "no_scores", "constant", "constant"]


def test_custom_cleaning_toggles_and_unmodified_raw_default(panels):
    scores, _, _ = panels
    scores.iloc[0, 0] = np.nan
    scores.iloc[1, 0] = 1000
    scores.iloc[2] = 8.0
    scores.iloc[2, 1] = np.nan
    raw = prepare_factors(scores, BacktestConfig())["raw"]
    pd.testing.assert_frame_equal(raw.scores, scores)
    cfg = BacktestConfig(cleaning="custom", imputation="mean")
    filled = prepare_factors(scores, cfg)["raw"]
    assert filled.scores.iloc[0, 0] == pytest.approx(scores.iloc[0].mean())
    assert filled.scores.iloc[1, 0] == 1000
    assert filled.quality.iloc[0].coverage_before == pytest.approx(14 / 15)
    clipped = clean_cross_section(scores, winsorize_sigma=1, imputation="none", standardize=False)
    assert clipped.iloc[1, 0] == pytest.approx(scores.iloc[1].median() + scores.iloc[1].std())
    centered = clean_cross_section(scores, winsorize_sigma=None, imputation="none")
    pd.testing.assert_frame_equal(centered.isna(), scores.isna())
    assert centered.iloc[2].dropna().eq(0).all()
    assert centered.iloc[1].std() == pytest.approx(1)


@pytest.mark.parametrize("method", ["median", "mean"])
def test_neutralization_matches_dummy_regression_and_local_imputation(panels, method):
    scores, industries, caps = panels
    caps.iloc[0, :5] = [np.nan, 1, 4, 30, 120]
    caps.iloc[0, 5] = -1
    caps.iloc[0, 10:] = np.nan
    industries.iloc[0, 8] = pd.NA
    snapshot = caps.copy()
    cfg = BacktestConfig(versions=("raw", "neutralized"), market_cap_imputation=method)
    versions = prepare_factors(
        scores,
        cfg,
        industries=industries.iloc[::-1, ::-1],
        market_caps=caps.iloc[::-1, ::-1],
    )
    pd.testing.assert_frame_equal(versions["raw"].scores, scores)
    pd.testing.assert_frame_equal(caps, snapshot)
    output = versions["neutralized"]
    d = scores.index[0]
    observed = caps.loc[d].where(caps.loc[d] > 0)
    filled = observed.fillna(observed.groupby(industries.loc[d]).transform(method))
    valid = filled.notna() & industries.loc[d].notna()
    X = np.column_stack(
        [
            np.ones(valid.sum()),
            np.log(filled[valid]),
            industries.loc[d, valid].eq("B").to_numpy(dtype=float),
        ]
    )
    y = scores.loc[d, valid].to_numpy()
    expected = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    np.testing.assert_allclose(output.scores.loc[d, valid], expected, atol=1e-12)
    assert output.scores.loc[d, ~valid].isna().all()
    assert output.quality.loc[d, "n_cap_imputed"] == 2
    assert output.quality.loc[d, "n_excluded"] == 6
    assert output.quality.loc[d, "n_invalid_cap"] == 1
    assert output.quality.log_cap_corr.abs().max() < 1e-12
    assert output.quality.max_abs_industry_mean.max() < 1e-12
    assert output.quality.exposure_r_squared.max() < 1e-12
    by_industry = output.exclusions.query("date == @d").set_index("industry")
    assert by_industry.loc["C", "reason"] == "no_valid_industry_cap"
    assert by_industry.loc["C", "n_excluded"] == 5
    assert by_industry.loc["A", "n_cap_imputed"] == 1
    assert "missing_industry" in by_industry.reason.to_list()


@pytest.mark.parametrize("order", ["clean_first", "neutralize_first"])
def test_order_controls_fit_population_and_post_clean_exposure(panels, order):
    scores, industries, caps = panels
    scores.iloc[0, 0] = np.nan
    scores.iloc[0, 1] = 1000
    industries.iloc[0, 2] = pd.NA
    caps.iloc[1, :5] = np.nan
    scores.iloc[2] = np.nan
    cfg = BacktestConfig(
        versions=("neutralized",),
        preprocessing_order=order,
        cleaning="custom",
        winsorize_sigma=0.8,
        imputation="median",
        standardize=True,
    )
    prepared = neutralize(scores, cfg, industries=industries, market_caps=caps)
    result = prepared.scores
    assert pd.isna(result.iloc[0, 2])
    assert result.iloc[1, :5].isna().all()
    assert result.iloc[2].isna().all()
    assert np.isfinite(result.iloc[0, 0])
    row = prepared.quality.iloc[0]
    assert row.n_valid == 14
    assert row.n_score_imputed == 1
    if order == "clean_first":
        assert row.n_fit == 14
        assert row.exposure_r_squared < 1e-12
    else:
        assert row.n_fit == 13
        assert row.exposure_r_squared > 1e-4
        assert row.max_abs_industry_mean > 0.01


def test_degenerate_exposure_matrix_is_unavailable(panels):
    scores, industries, caps = panels
    industries.iloc[0] = scores.columns
    caps.iloc[1] = 2
    caps.iloc[2] = np.nan
    scores.iloc[3] = np.log(caps.iloc[3])
    fit = neutralize(scores, BacktestConfig(), industries=industries, market_caps=caps)
    assert fit.quality.status.tolist() == [
        "saturated",
        "rank_deficient",
        "insufficient_assets",
        "constant",
    ]
    assert fit.scores.iloc[:3].isna().all().all()
    assert fit.scores.iloc[3].eq(0).all()


def test_industry_and_size_only_fits(panels):
    scores, industries, caps = panels
    fit = neutralize(scores, BacktestConfig(neutralize_size=False), industries=industries)
    for d in scores.index:
        expected = scores.loc[d] - scores.loc[d].groupby(industries.loc[d]).transform("mean")
        pd.testing.assert_series_equal(fit.scores.loc[d], expected)
    caps.iloc[0, 0] = np.nan
    fit = neutralize(scores, BacktestConfig(neutralize_industry=False), market_caps=caps)
    assert fit.quality.log_cap_corr.abs().max() < 1e-12
    assert pd.isna(fit.scores.iloc[0, 0])
    assert fit.quality.iloc[0].n_valid == 14


def test_auxiliary_panel_validation(panels):
    scores, industries, caps = panels
    cfg = BacktestConfig(versions=("neutralized",))
    with pytest.raises(ValueError, match="industries"):
        prepare_factors(scores, cfg, market_caps=caps)
    with pytest.raises(ValueError, match="market_caps"):
        prepare_factors(scores, cfg, industries=industries)
    with pytest.raises(ValueError, match="unique"):
        neutralize(scores, cfg, industries=pd.concat([industries, industries]), market_caps=caps)
    with pytest.raises(ValueError, match="common"):
        neutralize(scores, cfg, industries=industries.add_prefix("x"), market_caps=caps)
