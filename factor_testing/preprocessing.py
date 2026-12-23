"""Daily exposure checks, score cleaning, neutralization and weighted aggregation."""

import warnings
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from .config import BacktestConfig
from .panels import labeled_panel, panel


@dataclass
class PreparedFactor:
    """Final scores, daily diagnostics, exclusions and the input exposure mask.

    When aggregating, eligible refers to constituents and scores to industries.
    """

    scores: pd.DataFrame
    quality: pd.DataFrame
    exclusions: pd.DataFrame
    eligible: pd.DataFrame


def clean_cross_section(
    scores: pd.DataFrame,
    *,
    winsorize_sigma: float | None = 3.0,
    standardize: bool = True,
) -> pd.DataFrame:
    """Clip around the daily median, then standardize observed scores only."""
    cfg = BacktestConfig(
        cleaning="custom", winsorize_sigma=winsorize_sigma, standardize=standardize
    )
    return _clean_scores(panel(scores, "scores"), cfg)


def _clean_scores(scores, config):
    if config.cleaning == "none":
        return scores.copy()
    sigma, scale = config.winsorize_sigma, config.standardize
    if config.cleaning == "standard":
        sigma, scale = 3.0, True
    data = scores.to_numpy(copy=True)
    for row in data:
        valid = np.isfinite(row)
        x = row[valid]
        if not x.size:
            continue
        if sigma is not None and x.size > 1:
            median = np.median(x)
            width = sigma * x.std(ddof=1)
            x = x.clip(median - width, median + width)
        if scale:
            x = (x - x.mean()) / x.std(ddof=1) if np.ptp(x) else 0.0
        row[valid] = x
    return pd.DataFrame(data, index=scores.index, columns=scores.columns)


def _auxiliary(index, assets, config, industries, market_caps, industry_weights):
    """Align and screen required fields once across all candidates and horizons."""
    neutral = "neutralized" in config.versions
    required = {}
    if config.aggregate_by_industry or (neutral and config.neutralize_industry):
        required["industries"] = industries
    if neutral and config.neutralize_size:
        required["market_caps"] = market_caps
    if config.aggregate_by_industry:
        required["industry_weights"] = industry_weights

    absent = [name for name, frame in required.items() if frame is None]
    if absent:
        raise ValueError("Supply the required daily panels for " + ", ".join(absent))

    data, problems = {}, {}
    for name, frame in required.items():
        parse = labeled_panel if name == "industries" else panel
        data[name] = parse(frame, name).reindex(index=index, columns=assets)
    if "industries" in data:
        problems["missing_industry"] = data["industries"].isna()
    if "market_caps" in data:
        problems["missing_market_cap"] = data["market_caps"].isna()
        problems["invalid_market_cap"] = data["market_caps"].le(0)
    if "industry_weights" in data:
        if data["industry_weights"].lt(0).to_numpy().any():
            raise ValueError("industry_weights must be nonnegative")
        problems["missing_industry_weight"] = data["industry_weights"].isna()

    if config.missing_policy == "warn":
        details = []
        for reason, mask in problems.items():
            missing = mask.to_numpy()
            for i in np.flatnonzero(missing.any(axis=1)):
                labels = ", ".join(map(str, assets[missing[i]]))
                details.append(f"{reason} on {index[i].date()} [{labels}]")
        if details:
            message = "Missing or invalid required data. " + " | ".join(details)
            warnings.warn(message, UserWarning, stacklevel=3)
            raise ValueError(message)
    return data, problems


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


def _neutralize(scores, labels, caps, config):
    """Project the cleaned scores on the requested exposures before aggregation."""
    output = np.full(scores.shape, np.nan)
    records = []
    for i, row in enumerate(scores.to_numpy()):
        valid = np.isfinite(row)
        n = int(valid.sum())
        if n < config.min_assets:
            records.append((n, "insufficient_assets"))
            continue
        groups = (
            pd.factorize(labels[i, valid])[0] if config.neutralize_industry else np.zeros(n, int)
        )
        size = np.log(caps[i, valid]) if config.neutralize_size else None
        residual, status = _residual(row[valid], groups, size)
        if residual is not None:
            output[i, valid] = residual
        records.append((n, status))
    return (
        pd.DataFrame(output, index=scores.index, columns=scores.columns),
        pd.DataFrame(records, index=scores.index, columns=["n_fit", "fit_status"]),
    )


def _exposure_stats(scores, labels, caps, config):
    """Measure remaining exposure at the last stage with constituent-level scores."""
    records = []
    for i, row in enumerate(scores.to_numpy()):
        valid = np.isfinite(row)
        y = row[valid]
        corr = r2 = max_mean = np.nan
        groups = np.zeros(len(y), int)
        if len(y) and config.neutralize_industry:
            groups = pd.factorize(labels[i, valid])[0]
            means = np.bincount(groups, weights=y) / np.bincount(groups)
            max_mean = np.abs(means).max()
        if len(y) and np.ptp(y):
            size = np.log(caps[i, valid]) if config.neutralize_size else None
            if size is not None and np.ptp(size):
                corr = np.corrcoef(size, y)[0, 1]
            residual, _ = _residual(y, groups, size)
            if residual is not None:
                r2 = max(0.0, 1 - (residual @ residual) / np.square(y - y.mean()).sum())
        records.append((corr, r2, max_mean))
    return pd.DataFrame(
        records,
        index=scores.index,
        columns=["log_cap_corr", "exposure_r_squared", "max_abs_industry_mean"],
    )


def _aggregate(scores, labels, weights, *, industry_neutral):
    """Take a weighted mean within each day's industry using surviving constituents."""
    codes, names = pd.factorize(labels.ravel(), sort=False)
    codes = codes.reshape(scores.shape)
    result = np.full((len(scores), len(names)), np.nan)
    for i, row in enumerate(scores.to_numpy()):
        keep = np.isfinite(row)
        groups = codes[i, keep]
        w = weights[i, keep]
        values = row[keep]
        totals = np.bincount(groups, weights=w, minlength=len(names))
        if industry_neutral:
            # Residuals sum to zero within each industry. Subtracting its
            # minimum weight from the numerator leaves the mean unchanged
            # and makes equal-weight results exactly zero.
            minimum = np.full(len(names), np.inf)
            np.minimum.at(minimum, groups, w)
            w = w - minimum[groups]
        elif len(values) and np.ptp(values) == 0:
            result[i, totals > 0] = values[0]
            continue
        sums = np.bincount(groups, weights=values * w, minlength=len(names))
        np.divide(sums, totals, out=result[i], where=totals > 0)
    return pd.DataFrame(result, index=scores.index, columns=pd.Index(names))


def _prepare_version(raw, config, neutral, data, problems):
    aggregate = config.aggregate_by_industry
    need_labels = aggregate or (neutral and config.neutralize_industry)
    need_caps = neutral and config.neutralize_size
    labels = data["industries"].loc[:, raw.columns].to_numpy(object) if need_labels else None
    caps = data["market_caps"].loc[:, raw.columns].to_numpy() if need_caps else None
    eligible = pd.DataFrame(True, index=raw.index, columns=raw.columns)
    quality = pd.DataFrame(index=raw.index)
    quality["n_assets"] = raw.shape[1]
    quality["n_observed"] = raw.count(axis=1)
    excluded = []
    for reason, mask in problems.items():
        if (reason == "missing_industry" and not need_labels) or (
            reason in ("missing_market_cap", "invalid_market_cap") and not need_caps
        ):
            continue
        bad = mask.loc[:, raw.columns]
        eligible &= ~bad
        quality["n_" + reason] = bad.sum(axis=1)
        ix, jx = np.nonzero(bad.to_numpy())
        if len(ix):
            excluded.append(
                pd.DataFrame(
                    {
                        "date": raw.index[ix],
                        "asset": raw.columns[jx],
                        "industry": labels[ix, jx] if labels is not None else None,
                        "reason": reason,
                    }
                )
            )

    # Clean the fit sample first. Clipping residuals could reintroduce
    # exposure to industry or log size after the projection.
    constituents = _clean_scores(raw.where(eligible), config)
    if neutral:
        constituents, fit = _neutralize(constituents, labels, caps, config)
        quality["n_fit"] = fit.n_fit
    result = constituents
    if aggregate:
        weights = data["industry_weights"].loc[:, raw.columns].to_numpy()
        result = _aggregate(
            constituents, labels, weights, industry_neutral=neutral and config.neutralize_industry
        )
    quality["n_eligible"] = eligible.sum(axis=1)
    quality["n_excluded"] = (~eligible).sum(axis=1)
    quality["n_output_assets"] = result.shape[1]
    quality["n_valid"] = result.count(axis=1)
    quality["coverage_before"] = quality.n_observed / raw.shape[1]
    quality["coverage_after"] = quality.n_valid / result.shape[1]
    quality["status"] = np.select(
        [quality.n_valid.eq(0), result.max(axis=1).eq(result.min(axis=1))],
        ["no_scores", "constant"],
        default="ok",
    )
    if neutral:
        quality["status"] = quality.status.where(fit.fit_status.eq("ok"), fit.fit_status)
        stats = _exposure_stats(constituents, labels, caps, config)
        quality = pd.concat([quality, stats], axis=1)
    else:
        quality[["log_cap_corr", "exposure_r_squared", "max_abs_industry_mean"]] = np.nan
    exclusions = (
        pd.concat(excluded, ignore_index=True)
        if excluded
        else pd.DataFrame(columns=["date", "asset", "industry", "reason"])
    )
    return PreparedFactor(result, quality, exclusions, eligible)


def prepare_batch(factors, config, *, industries, market_caps, industry_weights):
    """Prepare validated score panels on a common daily trading calendar."""
    calendar = next(iter(factors.values())).index
    assets = pd.Index([asset for x in factors.values() for asset in x.columns]).unique()
    data, problems = _auxiliary(calendar, assets, config, industries, market_caps, industry_weights)
    return {
        name: {
            version: _prepare_version(scores, config, version == "neutralized", data, problems)
            for version in config.versions
        }
        for name, scores in factors.items()
    }


def prepare_factors(
    scores: pd.DataFrame,
    config: BacktestConfig,
    *,
    industries: pd.DataFrame | None = None,
    market_caps: pd.DataFrame | None = None,
    industry_weights: pd.DataFrame | None = None,
) -> dict[str, PreparedFactor]:
    """Screen exposures, clean scores, neutralize and aggregate in that fixed order."""
    return prepare_batch(
        {"factor": panel(scores, "scores")},
        config,
        industries=industries,
        market_caps=market_caps,
        industry_weights=industry_weights,
    )["factor"]


def neutralize(
    scores: pd.DataFrame,
    config: BacktestConfig,
    *,
    industries: pd.DataFrame | None = None,
    market_caps: pd.DataFrame | None = None,
    industry_weights: pd.DataFrame | None = None,
) -> PreparedFactor:
    """Prepare just the residualized version using the selected exposures."""
    return prepare_factors(
        scores,
        replace(config, versions=("neutralized",)),
        industries=industries,
        market_caps=market_caps,
        industry_weights=industry_weights,
    )["neutralized"]
