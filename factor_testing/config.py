"""Configuration for the statistical and execution calendars."""

from dataclasses import dataclass
from math import isfinite
from numbers import Integral, Real

from .panels import check_integer, dates

FREQUENCIES = {1: "daily", 5: "weekly", 10: "bi-weekly", 20: "monthly"}
Sampling = str | int | tuple[str, ...]


def _sampling(value, name):
    if isinstance(value, str):
        if value in FREQUENCIES.values() or (name == "fmb" and value == "match_ic"):
            return value
        raise ValueError(f"Invalid {name} sampling frequency {value!r}")
    if isinstance(value, Integral):
        check_integer(value, name)
        return int(value)
    try:
        parsed = dates(value).sort_values()
    except TypeError as exc:
        raise ValueError(f"Expected a period, interval or dates for {name}") from exc
    if parsed.empty:
        raise ValueError(f"Empty {name} schedule")
    return tuple(parsed.strftime("%Y-%m-%d"))


@dataclass(frozen=True)
class BacktestConfig:
    """Use horizons for a batch, or horizon for the single-horizon shorthand.

    Select cleaning independently of versions. The raw version skips neutralization.
    The neutralized version fits exposures after any enabled cleaning.
    """

    horizon: int | None = None
    horizons: tuple[int, ...] = ()
    primary_horizon: int | None = None
    execution_lag: int = 1
    ic_sampling_frequency: Sampling = "daily"
    fmb_sampling_frequency: Sampling = "match_ic"
    ic_when: str = "last"
    fmb_when: str = "last"
    rolling_window: int = 20
    min_assets: int = 5
    nw_lags: int | None = None
    alpha: float = 0.05
    family_mode: str = "batch"
    versions: tuple[str, ...] = ("raw",)
    cleaning: str = "none"
    winsorize_sigma: float | None = None
    standardize: bool = False
    neutralize_industry: bool = True
    neutralize_size: bool = True
    aggregate_by_industry: bool = False
    missing_policy: str = "warn"
    rebalance_timing: str = "next_period_start"
    n_groups: int = 5
    tie_method: str = "preserve"
    benchmark: str = "eligible"
    buy_cost_bps: float = 0
    sell_cost_bps: float = 0
    annualization: int = 252
    retain_audit: bool = True

    @property
    def frequency(self) -> str:
        """Calendar frequency for the active horizon."""
        return FREQUENCIES[self.horizon]

    def __post_init__(self):
        hs = tuple(self.horizons)
        if not hs and self.horizon is None:
            hs = (10,)
        elif not hs:
            hs = (self.horizon,)
        for h in hs:
            check_integer(h, "horizon")
            if h not in FREQUENCIES:
                raise ValueError("Supported horizons are 1, 5, 10 and 20 trading sessions")
        if len(set(hs)) != len(hs):
            raise ValueError("Choose distinct horizons")
        for value in [self.horizon, self.primary_horizon]:
            if value is not None:
                check_integer(value, "horizon")
                if value not in hs:
                    raise ValueError("The selected horizon must be in horizons")
        active = self.primary_horizon or hs[0]
        if self.horizon is not None and self.horizon != active:
            raise ValueError("Conflicting horizon and primary_horizon")
        object.__setattr__(self, "horizons", tuple(map(int, hs)))
        object.__setattr__(self, "horizon", int(active))
        versions = tuple(self.versions)
        if (
            not versions
            or len(set(versions)) != len(versions)
            or set(versions) - {"raw", "neutralized"}
        ):
            raise ValueError("Select raw, neutralized, or both once each")
        object.__setattr__(self, "versions", versions)
        if "neutralized" in versions and not (self.neutralize_size or self.neutralize_industry):
            raise ValueError("Request at least one neutralization exposure")
        check_integer(self.n_groups, "n_groups")
        if self.n_groups not in (5, 10):
            raise ValueError("n_groups must be 5 or 10")
        for field in ("min_assets", "annualization", "execution_lag", "rolling_window"):
            check_integer(getattr(self, field), field, 2 if field == "min_assets" else 1)
        if self.nw_lags is not None:
            check_integer(self.nw_lags, "nw_lags", 0)
        for field in (
            "standardize",
            "neutralize_industry",
            "neutralize_size",
            "aggregate_by_industry",
            "retain_audit",
        ):
            if not isinstance(getattr(self, field), bool):
                raise ValueError(f"{field} must be boolean")
        for field in ("buy_cost_bps", "sell_cost_bps", "alpha", "winsorize_sigma"):
            v = getattr(self, field)
            if field == "winsorize_sigma" and v is None:
                continue
            if isinstance(v, bool) or not isinstance(v, Real) or not isfinite(v) or v < 0:
                raise ValueError(f"{field} must be a finite nonnegative number")
        if self.winsorize_sigma == 0:
            raise ValueError("winsorize_sigma must be positive or None")
        if self.sell_cost_bps >= 10000:
            raise ValueError("Sales must have positive net proceeds")
        if not 0 < self.alpha < 1:
            raise ValueError("alpha must be between 0 and 1")
        for name in ("ic", "fmb"):
            field = name + "_sampling_frequency"
            object.__setattr__(self, field, _sampling(getattr(self, field), name))
        choices = {
            "ic_when": ("first", "last"),
            "fmb_when": ("first", "last"),
            "family_mode": ("individual", "batch", "by_horizon", "combined"),
            "cleaning": ("none", "standard", "custom"),
            "missing_policy": ("warn", "exclude"),
            "rebalance_timing": ("period_end", "next_period_start"),
            "tie_method": ("preserve", "ordinal"),
            "benchmark": ("eligible", "universe", "external"),
        }
        for field, options in choices.items():
            if getattr(self, field) not in options:
                raise ValueError(f"{field} must be one of {options}")
