"""Run a synthetic momentum example or load saved signals with --source."""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

from factor_testing import (
    BacktestConfig,
    clean_cross_section,
    export_results,
    plot_factor,
    run_backtest,
)

PROJECT = Path(__file__).resolve().parent
DIRECT = "direct_industry_momentum_lb005_neut_none"


def _trim_warmup(prices, factors):
    """Drop only leading lookback rows. Leave any later coverage gaps for validation."""
    starts = [frame.first_valid_index() for frame in factors.values()]
    if None in starts:
        raise ValueError("A selected momentum panel has no usable scores")
    start = max(starts)
    return prices.loc[start:], {key: frame.loc[start:] for key, frame in factors.items()}


def load_momentum_project(
    root: Path,
    *,
    factor_names: list[str] | None = None,
    all_factors: bool = False,
    include_warmup: bool = False,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], pd.DataFrame, dict[str, str]]:
    """Read saved panels from a trusted directory. Loading pickle files can execute code."""
    root = Path(root).expanduser().resolve()
    factor_dir = root / "outputs" / "factors"
    paths = sorted(factor_dir.glob("*/factor_manifest.csv"))
    if not paths:
        raise FileNotFoundError(f"No manifests below {factor_dir}. Set --source or try --demo.")
    manifest = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    manifest = manifest.set_index("factor_name")
    if not manifest.index.is_unique or manifest.index.hasnans:
        raise ValueError("All manifest entries need a unique factor name")
    if factor_names is not None:
        if all_factors or len(set(factor_names)) != len(factor_names):
            raise ValueError("Choose distinct factors or request all factors")
        missing = set(factor_names).difference(manifest.index)
        if missing:
            raise ValueError(f"Unknown factors: {sorted(missing)}")
        manifest = manifest.loc[factor_names]
    elif not all_factors:
        manifest = manifest.loc[
            manifest["lookback_days"].eq(5) & manifest["variant"].eq("raw_momentum")
        ]
    if manifest.empty:
        raise ValueError("The manifest selection contains no factors")

    data = root / "real_data"
    quotes = pd.read_csv(
        data / "data_index_daily_quote.csv",
        usecols=["指数代码", "日期", "收盘价"],
        dtype={"指数代码": str},
        parse_dates=["日期"],
    )
    prices = quotes.pivot(index="日期", columns="指数代码", values="收盘价").sort_index()
    industries = pd.read_csv(
        data / "data_industry_sw1.csv",
        usecols=["IndexCode", "IndustryNameE"],
        dtype={"IndexCode": str},
    )
    codes = industries["IndexCode"].str.zfill(6) + ".SI"
    asset_names = dict(zip(codes, industries["IndustryNameE"], strict=True))
    factors = {}
    for name, relative_path in manifest["cleaned_path"].items():
        path = (root / relative_path).resolve()
        if (
            not path.is_relative_to(factor_dir)
            or path.parent.name != "cleaned"
            or path.suffix != ".pkl"
        ):
            raise ValueError(f"Unexpected cleaned panel path for {name}")
        frame = pd.read_pickle(path)
        # Newer pandas reads date-only CSVs at microsecond resolution. The
        # saved panels use nanoseconds. Keep the same calendar type in reports.
        frame.index = pd.DatetimeIndex(frame.index).as_unit(prices.index.unit)
        frame.columns = frame.columns.astype(prices.columns.dtype)
        factors[name] = frame
    # End comparisons at the last date covered by every selected factor.
    end = min(pd.Timestamp(x.index.max()) for x in factors.values())
    prices = prices.loc[:end]
    panels = {name: frame.loc[frame.index <= end] for name, frame in factors.items()}
    if not include_warmup:
        prices, panels = _trim_warmup(prices, panels)
    return prices, panels, manifest, asset_names


def direct_momentum(prices: pd.DataFrame, lookback: int = 5) -> pd.DataFrame:
    """Construct the direct signal and clean only observed daily scores."""
    if lookback < 1:
        raise ValueError("lookback must be positive")
    prices = prices.sort_index()
    raw = prices / prices.shift(lookback)
    return clean_cross_section(raw).rename_axis(prices.index.name)


def synthetic_example():
    """Generate reproducible artificial prices for a fresh checkout without research data."""
    rng = np.random.default_rng(73)
    dates = pd.bdate_range("2016-01-04", periods=1500)
    innovations = rng.normal(0.0002, 0.009, (len(dates), 20))
    innovations += rng.normal(0, 0.006, (len(dates), 1))
    prices = pd.DataFrame(
        100 * np.exp(innovations.cumsum(axis=0)),
        index=dates,
        columns=[f"asset_{i:02d}" for i in range(20)],
    )
    factors = {f"synthetic_momentum_{h}d": direct_momentum(prices, h) for h in (5, 10, 30)}
    prices, factors = _trim_warmup(prices, factors)
    manifest = pd.DataFrame({"lookback_days": [5, 10, 30]}, index=list(factors))
    return prices, factors, manifest.rename_axis("factor_name"), {}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--source", type=Path, help="Trusted directory of saved momentum data")
    source.add_argument("--demo", action="store_true", help="Use synthetic data (default)")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--factor", action="append", help="Exact manifest name, repeat for a family"
    )
    selection.add_argument("--all", action="store_true", help="Test the full manifest family")
    parser.add_argument(
        "--horizon",
        type=int,
        choices=(1, 5, 10, 20),
        action="append",
        help="Forward sessions, repeat for a joint comparison (default 10)",
    )
    parser.add_argument("--primary-horizon", type=int, choices=(1, 5, 10, 20))
    parser.add_argument("--lag", type=int, default=1, help="Execution lag in trading sessions")
    parser.add_argument(
        "--timing", choices=("period_end", "next_period_start"), default="next_period_start"
    )
    choices = ("daily", "weekly", "bi-weekly", "monthly")
    parser.add_argument("--ic-frequency", choices=choices, default="daily")
    parser.add_argument("--fmb-frequency", choices=(*choices, "match_ic"), default="match_ic")
    parser.add_argument("--groups", type=int, choices=(5, 10), default=5)
    parser.add_argument("--tie-method", choices=("preserve", "ordinal"), default="preserve")
    parser.add_argument("--buy-cost-bps", type=float, default=0)
    parser.add_argument("--sell-cost-bps", type=float, default=0)
    parser.add_argument(
        "--nw-lags", type=int, default=None, help="Override the automatic HAC lag count"
    )
    parser.add_argument("--alpha", type=float, default=0.05, help="BHY false discovery rate")
    parser.add_argument("--output", type=Path, help="Output directory for this run")
    parser.add_argument(
        "--summary-only", action="store_true", help="Omit detailed time series and holdings"
    )
    parser.add_argument(
        "--plot", action="store_true", help="Export per-case charts and a primary overview"
    )
    args = parser.parse_args(argv)
    if args.source is None:
        if args.factor or args.all:
            parser.error("--factor and --all require --source")
        prices, factors, manifest, names = synthetic_example()
        label = "demo"
    else:
        prices, factors, manifest, names = load_momentum_project(
            args.source, factor_names=args.factor, all_factors=args.all
        )
        label = "all_factors" if args.all else "custom" if args.factor else "momentum"
    output = args.output or PROJECT / "outputs" / label
    config = BacktestConfig(
        horizons=tuple(args.horizon or [10]),
        primary_horizon=args.primary_horizon,
        nw_lags=args.nw_lags,
        alpha=args.alpha,
        execution_lag=args.lag,
        rebalance_timing=args.timing,
        n_groups=args.groups,
        ic_sampling_frequency=args.ic_frequency,
        fmb_sampling_frequency=args.fmb_frequency,
        buy_cost_bps=args.buy_cost_bps,
        sell_cost_bps=args.sell_cost_bps,
        tie_method=args.tie_method,
        retain_audit=not args.summary_only,
    )
    result = run_backtest(prices, factors, config=config)
    if args.plot:
        os.environ.setdefault("MPLCONFIGDIR", str(PROJECT / "outputs" / ".matplotlib"))
    export_results(
        result, output, asset_names=names or None, summary_only=args.summary_only, png=args.plot
    )
    manifest.to_csv(output / "factor_manifest.csv")
    if args.plot:
        name = DIRECT if DIRECT in factors else next(iter(factors))
        title = "Five-day momentum across SW1 industries" if name == DIRECT else None
        figure = plot_factor(result, name, title=title)
        figure.savefig(output / "report.png", dpi=150)
    print(f"{len(factors)} factors  |  {prices.shape[1]} assets  |  {len(prices)} sessions")
    for test, table in (
        ("Rank IC", result.rank_ic_summary),
        ("Fama–MacBeth slope", result.fama_macbeth_summary),
    ):
        print(f"\n{test}  |  {table.bhy_reject.sum()} BHY rejections at {config.alpha:.1%}")
        print(
            table[["n_obs", "mean", "nw_lags", "nw_t", "nw_pvalue", "bhy_pvalue"]].to_string(
                max_rows=12
            )
        )
    print(f"\nSaved results in {output.resolve()}")


if __name__ == "__main__":
    main()
