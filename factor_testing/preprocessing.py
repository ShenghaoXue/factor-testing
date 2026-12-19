"""Date-by-date cleaning, exposure residualization and coverage diagnostics."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import BacktestConfig
from .panels import aligned, dates, panel


@dataclass
class PreparedFactor:
    """The scores to test, a daily audit and a breakdown by industry.

    eligible records the exposure screen independently of score availability.
    Use scores.notna() for the final ranking universe.
    """

    scores: pd.DataFrame
    quality: pd.DataFrame
    exclusions: pd.DataFrame
    eligible: pd.DataFrame


_AUDIT_COLUMNS = [
    "date",
    "industry",
    "n_assets",
    "n_excluded",
    "n_cap_imputed",
    "n_invalid_cap",
    "n_score_imputed",
    "industry_mean",
    "reason",
]


def _clean_row(values, config):
    """Clean a writable row in place. Only finite values are eligible for scaling."""
    if config.cleaning == "none":
        return
    valid = np.isfinite(values)
    observed = values[valid]
    if not observed.size:
        return
    if config.cleaning == "notebook":
        sigma, impute, scale = 3, "median", True
    else:
        sigma, impute, scale = config.winsorize_sigma, config.imputation, config.standardize
    median = np.median(observed)
    if sigma is not None and observed.size > 1:
        width = sigma * observed.std(ddof=1)
        if width > 0:
            values[valid] = observed.clip(median - width, median + width)
    if impute != "none":
        values[~valid] = median if impute == "median" else values[valid].mean()
        valid[:] = True
    if scale:
        x = values[valid]
        values[valid] = (x - x.mean()) / x.std(ddof=1) if np.ptp(x) else 0.0


def clean_cross_section(
    scores: pd.DataFrame,
    *,
    winsorize_sigma: float | None = 3.0,
    imputation: str = "median",
    standardize: bool = True,
) -> pd.DataFrame:
    """Clean date-by-asset scores, using the notebook preset by default.

    Set winsorize_sigma=None, imputation="none" or standardize=False to
    disable individual transformations. Mean imputation uses clipped values.
    """
    cfg = BacktestConfig(
        cleaning="custom",
        winsorize_sigma=winsorize_sigma,
        imputation=imputation,
        standardize=standardize,
    )
    return _clean_scores(panel(scores, "scores"), cfg)


def _clean_scores(scores, config):
    if config.cleaning == "none":
        return scores.copy()
    data = scores.to_numpy(copy=True)
    for row in data:
        _clean_row(row, config)
    return pd.DataFrame(data, index=scores.index, columns=scores.columns)


def _quality(scores, result, eligible):
    observed = scores.count(axis=1)
    valid = result.count(axis=1)
    n = scores.shape[1]
    return pd.DataFrame(
        {
            "n_assets": n,
            "n_observed": observed,
            "n_eligible": eligible.sum(axis=1),
            "n_valid": valid,
            "coverage_before": observed / n,
            "coverage_after": valid / n,
            "n_score_imputed": (scores.isna() & result.notna()).sum(axis=1),
            "n_excluded": (~eligible).sum(axis=1),
            "n_cap_imputed": 0,
            "n_invalid_cap": 0,
            "status": np.select(
                [valid == 0, result.max(axis=1) == result.min(axis=1)],
                ["no_scores", "constant"],
                default="ok",
            ),
            "log_cap_corr": np.nan,
            "exposure_r_squared": np.nan,
            "max_abs_industry_mean": np.nan,
        },
        index=scores.index,
    )


def _industry_panel(scores, industries):
    if not isinstance(industries, pd.DataFrame) or industries.empty:
        raise ValueError("Supply a date-by-asset industries panel for industry neutralization")
    cols = industries.columns
    if isinstance(cols, pd.MultiIndex) or cols.hasnans or not cols.is_unique:
        raise ValueError("industries must have unique, non-missing asset labels")
    labels = industries.copy()
    labels.index = dates(labels.index)
    if labels.index.intersection(scores.index).empty or cols.intersection(scores.columns).empty:
        raise ValueError("industries has no dates or assets in common with scores")
    return labels.reindex_like(scores).to_numpy(dtype=object)


def _cap_data(caps, groups, method):
    """Return log cap, the imputation mask and nonpositive-input flags."""
    invalid = caps <= 0
    caps = np.where(invalid, np.nan, caps)
    need = np.isnan(caps)
    if need.any():
        # A missing industry (code -1) cannot provide or receive an industry statistic.
        by = np.where(groups < 0, np.nan, groups)
        replacements = pd.Series(caps).groupby(by).transform(method).to_numpy()
        caps[need] = replacements[need]
    return np.log(caps), need & np.isfinite(caps), invalid


def _residual(y, groups, log_cap):
    """Exact OLS via projection onto industry means, then within-industry log size."""
    counts = np.bincount(groups)
    if len(y) <= np.count_nonzero(counts) + int(log_cap is not None):
        return None, "saturated"

    def demean(x):
        totals = np.bincount(groups, weights=x)
        return x - totals[groups] / counts[groups]

    residual = demean(y)
    if log_cap is not None:
        x = demean(log_cap)
        tol = np.finfo(float).eps * len(y) * max(1, np.abs(log_cap).max())
        if np.linalg.norm(x) <= tol:
            return None, "rank_deficient"
        residual -= x * ((x @ residual) / (x @ x))
    # A perfectly explained score must not turn rounding noise into a ranking.
    if np.linalg.norm(residual) <= np.finfo(float).eps * len(y) * np.linalg.norm(y):
        residual.fill(0)
    return residual, "ok"


def _fit_row(values, eligible, groups, log_cap, config):
    """Apply configured transformations only to observations passing the exposure screen."""
    result = np.full(len(values), np.nan)
    y = values[eligible].copy()
    if config.preprocessing_order == "clean_first":
        _clean_row(y, config)
    use = np.isfinite(y)
    n = int(use.sum())
    if n < config.min_assets:
        return result, "insufficient_assets", n
    fit_groups = groups[eligible][use] if config.neutralize_industry else np.zeros(n, dtype=int)
    size = log_cap[eligible][use] if log_cap is not None else None
    residual, status = _residual(y[use], fit_groups, size)
    if residual is None:
        return result, status, n
    y[use] = residual
    if config.preprocessing_order == "neutralize_first":
        _clean_row(y, config)
    result[eligible] = y
    return result, "constant" if np.ptp(y[np.isfinite(y)]) == 0 else status, n


def _exposure_stats(output, groups, log_cap, config):
    """Re-fit on the final sample, including any post-fit cleaning or imputation."""
    keep = np.isfinite(output)
    y = output[keep]
    corr = r2 = np.nan
    if len(y) and np.ptp(y):
        size = log_cap[keep] if log_cap is not None else None
        if size is not None and np.ptp(size):
            corr = np.corrcoef(size, y)[0, 1]
        g = groups[keep] if config.neutralize_industry else np.zeros(len(y), dtype=int)
        residual, _ = _residual(y, g, size)
        if residual is not None:
            r2 = max(0.0, 1 - (residual @ residual) / np.square(y - y.mean()).sum())
    return corr, r2


def _industry_audit(date, labels, groups, values, result, eligible, cap_imputed, invalid, config):
    """Include excluded industries as well as retained ones for auditability."""
    rows = []
    max_mean = np.nan
    missing = groups < 0
    if missing.any():
        groups = np.where(missing, len(labels), groups)
        labels = [*labels, None]
    valid = np.isfinite(result)
    n_assets = np.bincount(groups)
    n_excluded = np.bincount(groups[~eligible], minlength=len(labels))
    n_valid = np.bincount(groups[valid], minlength=len(labels))
    sums = np.bincount(groups[valid], weights=result[valid], minlength=len(labels))
    n_score_fill = np.bincount(groups[valid & np.isnan(values)], minlength=len(labels))
    n_cap_fill = np.bincount(groups[cap_imputed], minlength=len(labels))
    n_invalid = np.bincount(groups[invalid], minlength=len(labels))
    for i, label in enumerate(labels):
        reason = ""
        if label is None and config.neutralize_industry:
            reason = "missing_industry"
        elif n_excluded[i]:
            reason = "no_valid_industry_cap"
        mean = np.nan
        if n_valid[i] and label is not None:
            mean = sums[i] / n_valid[i]
            max_mean = np.fmax(max_mean, abs(mean))
        rows.append(
            (
                date,
                label,
                n_assets[i],
                n_excluded[i],
                n_cap_fill[i],
                n_invalid[i],
                n_score_fill[i],
                mean,
                reason,
            )
        )
    return rows, max_mean


def neutralize(
    scores: pd.DataFrame,
    config: BacktestConfig,
    *,
    industries: pd.DataFrame | None = None,
    market_caps: pd.DataFrame | None = None,
) -> PreparedFactor:
    """Residualize per date against the selected exposures, with an audit trail.

    Size-only fits can omit industry labels. Without labels, missing market caps
    have no same-industry peers and are excluded.
    """
    if not (config.neutralize_industry or config.neutralize_size):
        raise ValueError("Select at least one neutralization exposure")
    scores = panel(scores, "scores")
    sectors = None
    if config.neutralize_industry or industries is not None:
        sectors = _industry_panel(scores, industries)
    caps = None
    if config.neutralize_size:
        if market_caps is None:
            raise ValueError("Supply market_caps for size neutralization")
        caps = aligned(market_caps, scores, "market_caps").to_numpy()
    output = np.empty(scores.shape)
    eligible = np.ones(scores.shape, dtype=bool)
    records = []
    audit = []
    for i, (date, values) in enumerate(zip(scores.index, scores.to_numpy(), strict=True)):
        if sectors is None:
            groups, labels = np.full(len(values), -1), []
        else:
            groups, labels = pd.factorize(sectors[i], sort=False)
        if config.neutralize_industry:
            eligible[i] = groups >= 0
        log_cap = None
        imputed = invalid = np.zeros(len(values), dtype=bool)
        if caps is not None:
            log_cap, imputed, invalid = _cap_data(caps[i], groups, config.market_cap_imputation)
            eligible[i] &= np.isfinite(log_cap)

        output[i], status, n_fit = _fit_row(values, eligible[i], groups, log_cap, config)
        corr, r2 = _exposure_stats(output[i], groups, log_cap, config)
        rows, max_mean = _industry_audit(
            date, labels, groups, values, output[i], eligible[i], imputed, invalid, config
        )
        records.append((imputed.sum(), invalid.sum(), status, n_fit, corr, r2, max_mean))
        audit.extend(rows)

    result = pd.DataFrame(output, index=scores.index, columns=scores.columns)
    mask = pd.DataFrame(eligible, index=scores.index, columns=scores.columns)
    quality = _quality(scores, result, mask)
    columns = [
        "n_cap_imputed",
        "n_invalid_cap",
        "status",
        "n_fit",
        "log_cap_corr",
        "exposure_r_squared",
        "max_abs_industry_mean",
    ]
    quality[columns] = pd.DataFrame(records, index=scores.index, columns=columns)
    exclusions = pd.DataFrame(audit, columns=_AUDIT_COLUMNS)
    return PreparedFactor(result, quality, exclusions, mask)


def prepare_factors(
    scores: pd.DataFrame,
    config: BacktestConfig,
    *,
    industries: pd.DataFrame | None = None,
    market_caps: pd.DataFrame | None = None,
) -> dict[str, PreparedFactor]:
    """Prepare the requested versions independently, preserving the input scores."""
    prepared = {}
    for version in config.versions:
        if version == "neutralized":
            prepared[version] = neutralize(
                scores, config, industries=industries, market_caps=market_caps
            )
        else:
            raw = panel(scores, "scores")
            result = _clean_scores(raw, config)
            eligible = pd.DataFrame(True, index=raw.index, columns=raw.columns)
            prepared[version] = PreparedFactor(
                result,
                _quality(raw, result, eligible),
                pd.DataFrame(columns=_AUDIT_COLUMNS),
                eligible,
            )
    return prepared
