"""Export a completed experiment without running the diagnostics again."""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from .backtest import BacktestResult, FactorResult

_SUMMARIES = (
    "rank_ic_summary",
    "fama_macbeth_summary",
    "portfolio_summary",
    "robustness_summary",
    "data_quality_summary",
)


def _factor_directories(result: BacktestResult) -> dict[str, str]:
    """Keep portable names readable and disambiguate case and Unicode collisions."""
    used = set()
    directories = {}
    for name, _, _ in result.cases:
        if name in directories:
            continue
        slug = re.sub(r"[^\w.-]+", "_", unicodedata.normalize("NFC", name)).strip("._")
        if not slug or re.fullmatch(r"(?i)(con|prn|aux|nul|com\d|lpt\d)(\..*)?", slug):
            slug = "factor"
        # Leave room for collision suffixes on filesystems with a 255-byte limit.
        slug = slug.encode("utf-8")[:180].decode("utf-8", "ignore").rstrip(".")
        directory = slug
        i = 1
        while directory.casefold() in used:
            i += 1
            directory = f"{slug}-{i}"
        used.add(directory.casefold())
        directories[name] = directory
    return directories


def _regression_tables(case: FactorResult) -> Iterator[tuple[str, pd.DataFrame]]:
    """Long format keeps arbitrary factor and control names out of the CSV headers."""
    estimates = []
    terms = []
    for model, fit in case.regressions.items():
        for term, coefficients in fit.coefficients.items():
            estimates.append(
                fit.diagnostics.assign(model=model, term=term, coefficient=coefficients)
                .rename_axis("date")
                .reset_index()
            )
        terms.append(fit.summary.rename_axis("term").reset_index().assign(model=model))
    if estimates:
        yield "regression_results", pd.concat(estimates, ignore_index=True)
        yield "regression_terms", pd.concat(terms, ignore_index=True)


def _case_tables(case: FactorResult) -> Iterator[tuple[str, pd.DataFrame]]:
    portfolio = case.portfolio
    ic = pd.DataFrame(
        {
            "rank_ic": case.rank_ic,
            "cumulative_ic": case.rank_ic.cumsum(),
            "rolling_ic": case.rolling_ic,
            "n_assets": case.samples["ic_n_assets"].reindex(case.rank_ic.index),
        }
    )
    yield "rank_ic", ic.rename_axis("date").reset_index()
    yield "samples", case.samples.rename_axis("date").reset_index()
    yield "ic_comparison", case.comparison.reset_index()
    yield "regression_comparison", case.regression_comparison.reset_index()
    yield from _regression_tables(case)
    yield "data_quality", case.quality.rename_axis("date").reset_index()
    yield "exclusions", case.exclusions
    planned = portfolio.rebalances.reindex(case.schedule)
    yield "schedule", planned.rename_axis("rebalance_date").reset_index()
    for filename, gross, net in (
        ("daily_returns", portfolio.returns, portfolio.net_returns),
        ("nav", portfolio.nav, portfolio.net_nav),
    ):
        yield (
            filename,
            pd.concat({"gross": gross, "net": net}, names=["basis", "date"]).reset_index(),
        )
    for filename in ("holdings", "orders", "fills", "turnover", "cash"):
        yield filename, getattr(portfolio, filename)


def _write_case(
    directory: Path, key: tuple[str, str, int], case: FactorResult, asset_names: Mapping | None
) -> None:
    for filename, table in _case_tables(case):
        # Avoid copying large position histories or modifying the in-memory result.
        frame = table.copy(deep=False)
        identifiers = zip(("factor_name", "version", "horizon"), key, strict=True)
        for i, (column, value) in enumerate(identifiers):
            frame.insert(i, column, value)
        if asset_names is not None and "asset" in frame:
            frame["asset_name"] = frame["asset"].map(asset_names)
        frame.to_csv(directory / f"{filename}.csv", index=False)


def _save_plots(directory: Path, figures: Iterator) -> None:
    for filename, figure in figures:
        directory.mkdir(parents=True, exist_ok=True)
        figure.savefig(directory / f"{filename}.png", dpi=144)
        figure.clear()


def export_results(
    result: BacktestResult,
    directory: str | Path,
    *,
    asset_names: Mapping | None = None,
    summary_only: bool = False,
    csv: bool = True,
    png: bool = True,
) -> None:
    """Write config, experiment summaries and a directory per factor, version and horizon.

    Set png=False to use the CSV exporter without Matplotlib. Set csv=False for
    images and run metadata alone. Summary-only mode skips the entire factors tree.
    Use a separate experiment directory for each run to preserve prior outputs.
    """
    if not csv and (summary_only or not png):
        raise ValueError("Choose CSV output or enable PNGs with summary_only=False")
    if png and not summary_only:
        from .plots import case_plots, comparison_plots

    root = Path(directory)
    directories = _factor_directories(result)
    metadata = {
        **result.metadata,
        "factor_directories": directories,
        "exports": {"summary_only": summary_only, "csv": csv, "png": png and not summary_only},
    }
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    if csv:
        summary = root / "summary"
        summary.mkdir(exist_ok=True)
        for filename in _SUMMARIES:
            getattr(result, filename).to_csv(summary / f"{filename}.csv")
    if summary_only:
        return

    for key, case in result.cases.items():
        name, version, horizon = key
        target = root / "factors" / directories[name] / version / f"horizon_{horizon:02d}"
        if csv:
            target.mkdir(parents=True, exist_ok=True)
            _write_case(target, key, case, asset_names)
        if png:
            _save_plots(target, case_plots(result, key))
    if png:
        for name, folder in directories.items():
            _save_plots(root / "factors" / folder / "comparison", comparison_plots(result, name))


def plot_factor(
    result: BacktestResult,
    name: str,
    *,
    version: str | None = None,
    horizon: int | None = None,
    title: str | None = None,
):
    """Return a standalone overview figure suitable for display in Jupyter."""
    from .plots import overview

    cfg = result.config
    if version is None:
        version = cfg.versions[0]
    if horizon is None:
        horizon = cfg.horizon
    key = (name, version, horizon)
    if key not in result.cases:
        raise KeyError(f"No results for {key}")
    return overview(result, key, title)
