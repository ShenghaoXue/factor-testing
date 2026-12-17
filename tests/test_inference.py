import numpy as np
import pandas as pd
import pytest
from scipy import stats
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.multitest import multipletests

from factor_testing import bhy, calculate_rank_ic, fama_macbeth, newey_west


@pytest.mark.parametrize("lags", [0, 1, 9, 25])
def test_newey_west_matches_intercept_only_hac(lags):
    rng = np.random.default_rng(52)
    x = np.convolve(rng.normal(size=210), np.ones(10), mode="valid")
    result = newey_west(x, lags)
    fit = OLS(x, np.ones(len(x))).fit(
        cov_type="HAC", cov_kwds={"maxlags": lags, "use_correction": True}, use_t=True
    )
    np.testing.assert_allclose(
        result[["mean", "nw_se", "nw_t", "nw_pvalue"]],
        [fit.params[0], fit.bse[0], fit.tvalues[0], fit.pvalues[0]],
        rtol=1e-12,
    )
    np.testing.assert_allclose(result[["iid_t", "iid_pvalue"]], stats.ttest_1samp(x, 0))
    if lags == 0:
        assert result.nw_se == pytest.approx(result.iid_se)


def test_hac_preserves_session_gaps_and_observed_count():
    # Observed residuals are -1, +1, 0. Only the final pair is adjacent.
    dates = pd.bdate_range("2024-01-01", periods=4)
    x = pd.Series([0.0, np.nan, 2.0, 1.0], index=dates)
    result = newey_west(x.iloc[::-1], 1)
    assert result.n_obs == 3
    assert result.nw_se == pytest.approx(np.sqrt(2 / 6))
    assert result.nw_se != pytest.approx(newey_west(x.dropna(), 1).nw_se)
    assert newey_west(range(100), horizon=10).nw_lags == 9
    assert newey_west(range(100)).nw_lags == 4
    assert newey_west([1, 2], 100).nw_lags == 1


@pytest.mark.parametrize("x", [[], [1], [np.nan, np.nan], [0] * 5, [0.1] * 3])
def test_insufficient_or_constant_series_has_no_test(x):
    result = newey_west(x)
    assert result[["iid_t", "nw_t", "iid_pvalue", "nw_pvalue"]].isna().all()


def test_bhy_matches_statsmodels_and_keeps_missing_in_family():
    raw = pd.Series([0.045, np.nan, 0.001, 0.017, 0.001, 0.9], index=list("fedcba"))
    result = bhy(raw, alpha=0.025)
    reject, adjusted, *_ = multipletests(raw.fillna(1), alpha=0.025, method="fdr_by")
    adjusted[1] = np.nan
    np.testing.assert_allclose(result.bhy_pvalue, adjusted)
    np.testing.assert_array_equal(result.bhy_reject, reject)
    pd.testing.assert_index_equal(result.index, raw.index)
    assert result.family_size.eq(len(raw)).all()
    assert bhy([0.05]).bhy_reject.item()
    assert bhy([]).empty
    assert not bhy([np.nan]).bhy_reject.item()


@pytest.mark.parametrize("bad", [[-0.01], [np.inf], [1.001], pd.Series([0, 1], index=["x", "x"])])
def test_invalid_bhy_input(bad):
    with pytest.raises(ValueError):
        bhy(bad)


def test_rank_ic_filters_paired_values_before_ranking():
    dates = pd.bdate_range("2020-01-01", periods=3)
    x = pd.DataFrame([[1, 2, 2, 3, 4, np.nan], [1] * 6, [1, 2, 3, 4, 5, 6]], index=dates)
    y = pd.DataFrame([[5, 2, 3, np.nan, 4, 0], range(6), [1, 2, 3] + [np.nan] * 3], index=dates)
    ic = calculate_rank_ic(x, y.iloc[::-1, ::-1], min_assets=4)
    expected = stats.spearmanr([1, 2, 2, 4], [5, 2, 3, 4]).statistic
    assert ic.iloc[0] == pytest.approx(expected)
    assert ic.iloc[1:].isna().all()


@pytest.mark.parametrize("n_factors", [1, 2, 3])
def test_daily_coefficients_and_inference_match_separate_ols(n_factors):
    rng = np.random.default_rng(78)
    dates = pd.bdate_range("2020-01-01", periods=40)
    assets = list("abcdefghijk")
    panels = {
        f"x{i}": pd.DataFrame(rng.normal(size=(40, 11)), index=dates, columns=assets)
        for i in range(n_factors)
    }
    y = panels["x0"] * 0.08 + rng.normal(0, 0.01, (40, 11))
    y.iloc[3, 1] = np.nan
    panels["x0"].iloc[3, 5] = np.nan
    panels["x0"] = panels["x0"].iloc[::-1, ::-1]
    fit = fama_macbeth(panels, y, nw_lags=3)
    assert fit.diagnostics.iloc[3].n_assets == 9
    for date in dates:
        design = pd.DataFrame({k: frame.loc[date] for k, frame in panels.items()})
        design.insert(0, "intercept", 1)
        oracle = OLS(y.loc[date], design.loc[assets], missing="drop").fit()
        np.testing.assert_allclose(fit.coefficients.loc[date], oracle.params, atol=1e-12)
        assert fit.diagnostics.loc[date, "r_squared"] == pytest.approx(oracle.rsquared)
    pd.testing.assert_series_equal(
        fit.summary.loc["x0"], newey_west(fit.coefficients.x0, 3), check_names=False
    )


def test_fama_macbeth_skips_unidentified_dates_and_weights_dates_equally():
    dates = pd.date_range("2024-01-01", periods=4)
    x = pd.DataFrame([range(8), range(8), [3] * 8, range(8)], index=dates, dtype=float)
    y = x.mul([1, 3, 2, 0], axis=0) + 7
    y.iloc[1, 5:] = np.nan
    y.iloc[3, 4:] = np.nan
    fit = fama_macbeth({"signal": x}, y)
    assert fit.diagnostics.status.tolist() == ["ok", "ok", "rank_deficient", "insufficient_assets"]
    assert fit.summary.loc["signal", "mean"] == pytest.approx(2)
    assert fit.summary.loc["intercept", "mean"] == pytest.approx(7)
    singular = fama_macbeth({"x": x, "y": 2 * x}, y)
    assert singular.coefficients.isna().all().all()
    assert singular.summary.n_obs.eq(0).all()


@pytest.mark.parametrize("terms", [1, 2])
def test_flat_returns_do_not_produce_a_spurious_slope_test(terms):
    dates = pd.bdate_range("2024-01-01", periods=50)
    rng = np.random.default_rng(23)
    xs = {f"x{i}": pd.DataFrame(rng.normal(size=(50, 31)), index=dates) for i in range(terms)}
    y = pd.DataFrame(0.1, index=dates, columns=range(31))
    y.iloc[1, 0] = np.nan
    fit = fama_macbeth(xs, y)
    assert fit.coefficients["x0"].eq(0).all()
    assert fit.diagnostics.r_squared.isna().all()
    assert pd.isna(fit.summary.loc["x0", "nw_pvalue"])
