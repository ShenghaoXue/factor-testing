"""Observation calendars, actual overlap and non-overlapping sensitivity analyses."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import Sampling
from .inference import newey_west
from .panels import dates
from .portfolios import get_rebalance_dates


def observation_dates(
    calendar: pd.DatetimeIndex, frequency: Sampling, when: str
) -> pd.DatetimeIndex:
    if isinstance(frequency, int):
        return calendar[::frequency]
    if isinstance(frequency, str):
        return get_rebalance_dates(calendar, frequency, when)
    selected = dates(frequency).sort_values()
    if not selected.isin(calendar).all():
        raise ValueError("Custom observations must be trading sessions")
    return calendar[calendar.isin(selected)]


@dataclass(frozen=True)
class ObservationPlan:
    """Offsets are positions in the chosen sample, including unestimable observations."""

    dates: pd.DatetimeIndex
    overlap_lags: int
    offsets: tuple[np.ndarray, ...]

    @classmethod
    def build(cls, calendar: pd.DatetimeIndex, selected: pd.DatetimeIndex, horizon: int):
        positions = calendar.get_indexer(selected)
        if not len(positions):
            return cls(selected, 0, ())
        # A fixed execution lag shifts every window by the same amount. Two
        # windows meeting at a single close have no daily return in common.
        following = np.searchsorted(positions, positions + horizon)
        max_overlap = int((following - np.arange(len(positions)) - 1).max())
        offsets = []
        for i in range(following[0]):
            take = []
            while i < len(positions):
                take.append(i)
                i = following[i]
            offsets.append(np.asarray(take))
        return cls(selected, max_overlap, tuple(offsets))

    def flags(self, prefix):
        return {
            f"{prefix}_offset_{i}": self.dates.isin(self.dates[indices])
            for i, indices in enumerate(self.offsets)
        }


def describe(values, plan, lags, *, rank_ic=False):
    """Retain actual sample dates and missing slots on the scheduled clock."""
    stats = newey_west(values, lags, horizon=plan.overlap_lags + 1).to_dict()
    stats.update(
        first_date=values.first_valid_index(),
        last_date=values.last_valid_index(),
        n_scheduled=len(values),
        overlap_lags=plan.overlap_lags,
    )
    if rank_ic:
        stats["icir"] = stats["mean"] / stats["std"] if stats["std"] > 0 else np.nan
        stats["positive_rate"] = values.dropna().gt(0).mean()
    return stats


def robustness(values, plan, lags):
    """One row per offset with descriptive comparisons across dependent offsets."""
    rows = []
    for i, idx in enumerate(plan.offsets):
        subset = values.iloc[idx]
        stats = newey_west(subset, lags, horizon=1).to_dict()
        rows.append(
            dict(
                offset=i,
                **stats,
                first_date=subset.first_valid_index(),
                last_date=subset.last_valid_index(),
                n_scheduled=len(idx),
            )
        )
    if not rows:
        return []
    distribution = {}
    for name in ("mean", "nw_t", "nw_pvalue"):
        estimates = np.array([s[name] for s in rows])
        estimates = estimates[np.isfinite(estimates)]
        distribution[f"{name}_offset_count"] = len(estimates)
        for key, func in (
            ("min", np.min),
            ("median", np.median),
            ("max", np.max),
            ("mean", np.mean),
        ):
            distribution[f"{name}_offset_{key}"] = func(estimates) if estimates.size else np.nan
    full = values.mean()
    signs = [np.sign(row["mean"]) for row in rows if np.isfinite(row["mean"])]
    distribution["sign_consistency"] = (
        np.mean(np.array(signs) == np.sign(full)) if signs and np.isfinite(full) else np.nan
    )
    return [{**r, **distribution} for r in rows]
