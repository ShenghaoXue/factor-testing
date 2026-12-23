"""Independent checks of daily cleaning, exposure screening and aggregation."""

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


def test_standard_preset_matches_reference_without_mutating_input(panels):
    scores, _, _ = panels
    scores.iloc[0, 0] = 1e6
    scores.iloc[0, -1] = np.nan
    scores.iloc[1] = np.nan
    scores.iloc[2] = 5.0
    scores.iloc[3, 1:] = np.nan
    original = scores.copy()
    day = scores.iloc[0]
    m, s = day.median(), day.std()
    expected = day.clip(m - 3 * s, m + 3 * s)
    expected = (expected - expected.mean()) / expected.std()
    prepared = prepare_factors(scores, BacktestConfig(cleaning="standard"))["raw"]
    pd.testing.assert_frame_equal(scores, original)
    pd.testing.assert_frame_equal(prepared.scores, clean_cross_section(scores))
    pd.testing.assert_series_equal(prepared.scores.iloc[0], expected)
    assert prepared.scores.iloc[1].isna().all()
    assert prepared.scores.iloc[2].eq(0).all()
    assert prepared.scores.iloc[3, 0] == 0.0
    pd.testing.assert_frame_equal(prepared.scores.isna(), original.isna())
    assert prepared.quality.coverage_after.tolist() == [14 / 15, 0, 1, 1 / 15]
    assert prepared.quality.status.tolist() == ["ok", "no_scores", "constant", "constant"]


def test_custom_cleaning_toggles_and_unmodified_raw_default(panels):
    scores, _, _ = panels
    scores.iloc[0, 0] = np.nan
    scores.iloc[1, 0] = 1000
    scores.iloc[2] = 8.0
    scores.iloc[2, 1] = np.nan
    raw = prepare_factors(scores, BacktestConfig())["raw"]
    pd.testing.assert_frame_equal(raw.scores, scores)
    assert raw.quality.iloc[0].coverage_before == pytest.approx(14 / 15)
    clipped = clean_cross_section(scores, winsorize_sigma=1, standardize=False)
    assert clipped.iloc[1, 0] == pytest.approx(scores.iloc[1].median() + scores.iloc[1].std())
    centered = clean_cross_section(scores, winsorize_sigma=None)
    pd.testing.assert_frame_equal(centered.isna(), scores.isna())
    assert centered.iloc[2].dropna().eq(0).all()
    assert centered.iloc[1].std() == pytest.approx(1)


def test_neutralization_matches_dummy_regression_and_local_exclusion(panels):
    scores, industries, caps = panels
    caps.iloc[0, :5] = [np.nan, 1, 4, 30, 120]
    caps.iloc[0, 5] = -1
    caps.iloc[0, 10:] = np.nan
    industries.iloc[0, 8] = pd.NA
    snapshot = caps.copy()
    cfg = BacktestConfig(versions=("raw", "neutralized"), missing_policy="exclude")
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
    valid = observed.notna() & industries.loc[d].notna()
    X = np.column_stack(
        [
            np.ones(valid.sum()),
            np.log(observed[valid]),
            industries.loc[d, valid].eq("B").to_numpy(dtype=float),
        ]
    )
    y = scores.loc[d, valid].to_numpy()
    expected = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    np.testing.assert_allclose(output.scores.loc[d, valid], expected, atol=1e-12)
    assert output.scores.loc[d, ~valid].isna().all()
    assert output.quality.loc[d, "n_missing_market_cap"] == 6
    assert output.quality.loc[d, "n_excluded"] == 8
    assert output.quality.loc[d, "n_invalid_market_cap"] == 1
    assert output.quality.log_cap_corr.abs().max() < 1e-12
    assert output.quality.max_abs_industry_mean.max() < 1e-12
    assert output.quality.exposure_r_squared.max() < 1e-12
    assert output.exclusions.reason.value_counts().to_dict() == {
        "missing_industry": 1,
        "missing_market_cap": 6,
        "invalid_market_cap": 1,
    }
    assert output.exclusions.date.eq(d).all()
    assert set(output.exclusions.asset) == set(scores.columns[~valid])
    assert output.scores.iloc[1:].notna().all().all()


@pytest.mark.parametrize(("cleaning", "sigma"), [("standard", 3.0), ("custom", 0.8)])
def test_cleaning_precedes_neutralization_and_preserves_orthogonality(panels, cleaning, sigma):
    scores, industries, caps = panels
    scores.iloc[0, 0] = np.nan
    scores.iloc[0, 1] = 1000
    industries.iloc[0, 2] = pd.NA
    scores.iloc[0, 2] = 1e6  # An excluded asset must not influence the clipping bounds.
    caps.iloc[1, :5] = np.nan
    scores.iloc[2] = np.nan
    cfg = BacktestConfig(
        versions=("neutralized",),
        cleaning=cleaning,
        winsorize_sigma=sigma if cleaning == "custom" else None,
        standardize=True,
        missing_policy="exclude",
    )
    prepared = neutralize(scores, cfg, industries=industries, market_caps=caps)
    day = scores.index[0]
    x = scores.loc[day].where(industries.loc[day].notna()).dropna()
    width = sigma * x.std()
    clipped = x.clip(x.median() - width, x.median() + width)
    assert clipped.max() < x.max()
    y = ((clipped - clipped.mean()) / clipped.std()).to_numpy()
    design = np.column_stack(
        [
            pd.get_dummies(industries.loc[day, x.index], dtype=float),
            np.log(caps.loc[day, x.index]),
        ]
    )
    expected = y - design @ np.linalg.lstsq(design, y, rcond=None)[0]
    residuals = prepared.scores.loc[day, x.index].to_numpy()
    np.testing.assert_allclose(residuals, expected, atol=1e-12)
    np.testing.assert_allclose(design.T @ residuals, 0, atol=1e-12)
    assert prepared.scores.iloc[0, [0, 2]].isna().all()
    assert prepared.scores.iloc[1, :5].isna().all()
    assert prepared.scores.iloc[2].isna().all()
    row = prepared.quality.iloc[0]
    assert row.n_valid == row.n_fit == 13
    assert prepared.quality.exposure_r_squared.max() < 1e-12
    assert prepared.quality.max_abs_industry_mean.max() < 1e-12
    assert prepared.quality.log_cap_corr.abs().max() < 1e-12


def test_preprocessing_order_is_fixed():
    with pytest.raises(TypeError, match="preprocessing_order"):
        BacktestConfig(preprocessing_order="neutralize_first")


def test_degenerate_exposure_matrix_is_unavailable(panels):
    scores, industries, caps = panels
    industries.iloc[0] = scores.columns
    caps.iloc[1] = 2
    caps.iloc[2] = np.nan
    scores.iloc[3] = np.log(caps.iloc[3])
    fit = neutralize(
        scores, BacktestConfig(missing_policy="exclude"), industries=industries, market_caps=caps
    )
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
    fit = neutralize(
        scores,
        BacktestConfig(neutralize_industry=False, missing_policy="exclude"),
        market_caps=caps,
    )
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
    with (
        pytest.warns(UserWarning, match="missing_industry"),
        pytest.raises(ValueError, match="missing_industry"),
    ):
        neutralize(scores, cfg, industries=industries.add_prefix("x"), market_caps=caps)
    with pytest.raises(ValueError, match="industry_weights"):
        prepare_factors(scores, BacktestConfig(aggregate_by_industry=True), industries=industries)
    with pytest.raises(ValueError, match="nonnegative"):
        prepare_factors(
            scores,
            BacktestConfig(aggregate_by_industry=True),
            industries=industries,
            industry_weights=-caps,
        )


def test_weighted_aggregation_handles_changing_members_and_missing_data(panels):
    scores, industries, weights = panels
    weights[:] = 1.0
    scores.iloc[:, :5] = [1, 2, 3, 4, 5]
    weights.iloc[:, :5] = [0, 2, 3, 4, 5]
    weights.iloc[1, 1] = np.nan
    scores.iloc[1, 2] = np.nan
    industries.iloc[1, 3] = pd.NA
    industries.iloc[2, 4] = "B"
    weights.iloc[3, :5] = 0
    result = prepare_factors(
        scores,
        BacktestConfig(aggregate_by_industry=True, missing_policy="exclude"),
        industries=industries.iloc[::-1, ::-1],
        industry_weights=weights.iloc[::-1, ::-1],
    )["raw"]
    np.testing.assert_allclose(result.scores.A, [54 / 14, 5, 29 / 9, np.nan], equal_nan=True)
    assert result.scores.B.iloc[2] == pytest.approx(
        np.average(scores.iloc[2, 4:10], weights=[5, 1, 1, 1, 1, 1])
    )
    assert result.quality.n_excluded.tolist() == [0, 2, 0, 0]
    assert result.quality.n_valid.tolist() == [3, 3, 3, 2]
    assert set(result.exclusions.reason) == {"missing_industry", "missing_industry_weight"}


def test_clip_and_scale_constituents_then_neutralize_then_weight():
    dates = pd.bdate_range("2025-05-01", periods=2, name="date")
    cols = pd.RangeIndex(24)
    names = np.repeat(list("ABCDEFGHIJKL"), 2)
    industries = pd.DataFrame([names, names], dates, cols)
    pairs = np.array([*range(1, 12), 10_000.0])
    scores = pd.DataFrame([np.repeat(pairs, 2)] * 2, dates, cols)
    scores.iloc[:, ::2] = 0
    weights = pd.DataFrame([np.tile([1, 3], 12), np.ones(24)], dates, cols)
    cfg = BacktestConfig(
        versions=("neutralized",),
        neutralize_size=False,
        aggregate_by_industry=True,
        cleaning="standard",
    )
    result = prepare_factors(scores, cfg, industries=industries, industry_weights=weights)[
        "neutralized"
    ]
    # For a pair of cleaned scores, a 1:3 weighted mean of the residuals
    # equals one quarter of the difference between the two scores.
    x = scores.iloc[0]
    clipped = x.clip(x.median() - 3 * x.std(), x.median() + 3 * x.std())
    assert clipped.max() < x.max()
    z = ((clipped - clipped.mean()) / clipped.std()).to_numpy()
    np.testing.assert_allclose(result.scores.iloc[0], (z[1::2] - z[::2]) / 4)
    assert result.scores.iloc[1].eq(0).all()
    assert result.quality.status.tolist() == ["ok", "constant"]


@pytest.mark.parametrize("size", [False, True])
def test_equal_industry_weights_cannot_rank_roundoff_after_neutralization(panels, size):
    scores, industries, caps = panels
    scores = 1 + scores * 0.005
    cfg = BacktestConfig(
        versions=("neutralized",),
        neutralize_size=size,
        aggregate_by_industry=True,
        cleaning="standard",
    )
    result = prepare_factors(
        scores,
        cfg,
        industries=industries,
        market_caps=caps,
        industry_weights=caps * 0 + 0.2,
    )["neutralized"]
    assert result.quality.status.eq("constant").all()
    assert result.scores.eq(0).all().all()


def test_zero_weight_constituent_still_participates_in_neutralization(panels):
    scores, industries, weights = panels
    weights.iloc[:, 0] = 0
    cfg = BacktestConfig(
        versions=("neutralized",),
        neutralize_size=False,
        aggregate_by_industry=True,
    )
    result = prepare_factors(
        scores,
        cfg,
        industries=industries,
        industry_weights=weights,
    )["neutralized"]
    for d in scores.index:
        members = industries.loc[d].eq("A")
        x = scores.loc[d, members]
        expected = np.average(x - x.mean(), weights=weights.loc[d, members])
        assert result.scores.at[d, "A"] == pytest.approx(expected)
