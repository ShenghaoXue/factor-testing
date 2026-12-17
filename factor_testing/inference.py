"""Inference on dated estimates and collections of related hypotheses."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from .panels import aligned, check_integer, panel


def newey_west(
    values: pd.Series | Sequence[float],
    lags: int | None = None,
    *,
    horizon: int = 1,
) -> pd.Series:
    """Test a time-series mean against zero with Bartlett HAC and IID errors.

    Supply one row per session. Missing observations carry zero score at their
    original positions, so a gap does not turn distant sessions into neighbors.
    The small-sample factor is n / (n - 1). Both p-values use t(n - 1).
    """
    check_integer(horizon, "horizon")
    if lags is not None:
        check_integer(lags, "lags", 0)
    series = pd.Series(values, dtype=float)
    if isinstance(series.index, pd.DatetimeIndex):
        if not series.index.is_unique or series.index.hasnans:
            raise ValueError("Use at most one observation per date")
        series = series.sort_index()
    x = series.to_numpy()
    if np.isinf(x).any():
        raise ValueError("Infinite observations are invalid")
    positions = np.flatnonzero(~np.isnan(x))
    n = len(positions)
    observed = x[positions]
    mean = observed.mean() if n else np.nan
    if lags is None:
        lags = max(horizon - 1, int(4 * (n / 100) ** (2 / 9)))
    lags = min(lags, int(positions[-1] - positions[0])) if n else 0
    std = iid_se = nw_se = np.nan
    if n > 1:
        # For an intercept-only OLS, each score is the demeaned observation.
        residual = np.zeros_like(x)
        residual[positions] = observed - mean
        if np.ptp(observed) == 0:
            residual.fill(0)
        ss = residual @ residual
        std = np.sqrt(ss / (n - 1))
        iid_se = std / np.sqrt(n)
        meat = ss
        for lag in range(1, lags + 1):
            weight = 1 - lag / (lags + 1)
            meat += 2 * weight * (residual[lag:] @ residual[:-lag])
        nw_se = np.sqrt(max(0.0, meat) / (n * (n - 1)))

    def test(se: float) -> tuple[float, float]:
        if not se > 0:
            return np.nan, np.nan
        t = mean / se
        return t, 2 * stats.t.sf(abs(t), df=n - 1)

    iid_t, iid_p = test(iid_se)
    nw_t, nw_p = test(nw_se)
    return pd.Series(
        {
            "n_obs": n,
            "mean": mean,
            "std": std,
            "iid_se": iid_se,
            "iid_t": iid_t,
            "iid_pvalue": iid_p,
            "nw_lags": lags,
            "nw_se": nw_se,
            "nw_t": nw_t,
            "nw_pvalue": nw_p,
        }
    )


def bhy(pvalues: pd.Series | Sequence[float], alpha: float = 0.05) -> pd.DataFrame:
    """Benjamini–Hochberg–Yekutieli FDR adjustment for one family of tests.

    A missing p-value counts in the planned family as p=1, remains missing
    in the output, and can never be rejected.
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    p = pd.Series(pvalues, dtype=float)
    if not p.index.is_unique:
        raise ValueError("Hypothesis labels must be unique")
    if not p.dropna().between(0, 1).all():
        raise ValueError("p-values must be between 0 and 1")
    adjusted = pd.Series(
        stats.false_discovery_control(p.fillna(1).to_numpy(), method="by"),
        index=p.index,
    ).where(p.notna())
    return pd.DataFrame(
        {
            "pvalue": p,
            "bhy_pvalue": adjusted,
            "bhy_reject": adjusted.le(alpha),
            "family_size": len(p),
        }
    )


@dataclass
class FamaMacBethResult:
    """One row per date in coefficients and diagnostics, one per term in summary."""

    coefficients: pd.DataFrame
    diagnostics: pd.DataFrame
    summary: pd.DataFrame


def _single_slope(x: np.ndarray, y: np.ndarray, valid: np.ndarray, counts: np.ndarray):
    """Vectorized OLS with an intercept for the common single-factor case."""

    first = valid.argmax(axis=1)

    def center(z):
        # Work relative to one observed value. A constant row (including a
        # repeated decimal like 0.1) then has exactly zero centered variation.
        origin = z[np.arange(len(z)), first]
        shifted = np.where(valid, z - origin[:, None], 0)
        offset = shifted.sum(axis=1) / counts.clip(min=1)
        return origin + offset, np.where(valid, shifted - offset[:, None], 0)

    mx, dx = center(x)
    my, dy = center(y)
    xx = (dx * dx).sum(axis=1)
    xy = (dx * dy).sum(axis=1)
    yy = (dy * dy).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        slope = np.where(xx > 0, xy / xx, np.nan)
        r2 = np.where(yy > 0, slope * xy / yy, np.nan)
    return np.column_stack((my - slope * mx, slope)), r2


def fama_macbeth(
    factors: Mapping[str, pd.DataFrame],
    forward_returns: pd.DataFrame,
    *,
    min_assets: int = 5,
    nw_lags: int | None = None,
    horizon: int = 1,
) -> FamaMacBethResult:
    """Fit daily joint cross-sectional OLS, then test the mean of each coefficient.

    Each input panel holds known characteristics or pre-estimated exposures.
    Return labels must already match signal dates. The horizon only affects
    the automatic Newey–West bandwidth. Each estimable date has equal weight.
    """
    if not factors or "intercept" in factors:
        raise ValueError("Supply at least one factor and reserve 'intercept' for the constant")
    check_integer(min_assets, "min_assets", 2)
    y = panel(forward_returns, "forward_returns")
    xs = [aligned(frame, y, name).to_numpy() for name, frame in factors.items()]
    values = y.to_numpy()
    valid = np.isfinite(values)
    for x in xs:
        valid &= np.isfinite(x)
    counts = valid.sum(axis=1)
    terms = ["intercept", *factors]
    enough = counts >= max(min_assets, len(terms) + 1)
    if len(xs) == 1:
        beta, r2 = _single_slope(xs[0], values, valid, counts)
        beta[~enough] = np.nan
        r2[~enough] = np.nan
    else:
        beta = np.full((len(y), len(terms)), np.nan)
        r2 = np.full(len(y), np.nan)
        for i in np.flatnonzero(enough):
            target = values[i, valid[i]]
            design = np.column_stack([np.ones(len(target)), *(x[i, valid[i]] for x in xs)])
            coef, _, rank, _ = np.linalg.lstsq(design, target, rcond=None)
            if rank < len(terms):
                continue
            if np.ptp(target) == 0:
                beta[i, 0] = target[0]
                beta[i, 1:] = 0
                continue
            beta[i] = coef
            tss = np.sum((target - target.mean()) ** 2)
            if tss > 0:
                r2[i] = 1 - np.sum((target - design @ coef) ** 2) / tss
    coefficients = pd.DataFrame(beta, index=y.index, columns=terms)
    status = np.select(
        [~enough, coefficients.isna().any(axis=1)],
        ["insufficient_assets", "rank_deficient"],
        default="ok",
    )
    diagnostics = pd.DataFrame(
        {"n_assets": counts, "r_squared": r2, "status": status}, index=y.index
    )
    summary = pd.DataFrame(
        {term: newey_west(coefficients[term], nw_lags, horizon=horizon) for term in terms}
    ).T.rename_axis("term")
    return FamaMacBethResult(coefficients, diagnostics, summary)
