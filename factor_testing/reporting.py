"""CSV exports and an optional Matplotlib report for a completed run."""

import json
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from .backtest import BacktestResult


def export_results(
    result: BacktestResult,
    directory: str | Path,
    *,
    asset_names: Mapping | None = None,
    summary_only: bool = False,
) -> None:
    """Write summaries plus auditable daily results under one output directory."""
    output = Path(directory)
    output.mkdir(parents=True, exist_ok=True)
    (output / "config.json").write_text(
        json.dumps(asdict(result.config), indent=2) + "\n", encoding="utf-8"
    )
    result.rank_ic_summary.to_csv(output / "rank_ic_summary.csv")
    result.fama_macbeth_summary.to_csv(output / "fama_macbeth_summary.csv")
    result.portfolio_summary.to_csv(output / "portfolio_summary.csv")
    terms = pd.concat(
        {name: fit.summary for name, fit in result.regressions.items()},
        names=["factor_name"],
    )
    terms.to_csv(output / "regression_terms.csv")
    if summary_only:
        return

    result.rank_ic.to_csv(output / "rank_ic.csv")
    result.schedule.to_series().to_csv(output / "schedule.csv", index=False)
    # Stream one candidate at a time so exporting a large manifest does not
    # require another copy of every holding and daily regression in memory.
    for i, (name, portfolio) in enumerate(result.portfolios.items()):
        fit = result.regressions[name]
        beta = fit.coefficients.copy()
        beta.columns = ["intercept", "slope", *(f"control_{c}" for c in beta.columns[2:])]
        holdings = portfolio.holdings.copy()
        if asset_names is not None:
            holdings["asset_name"] = holdings["asset"].map(asset_names)
        tables = {
            "regressions": beta.join(fit.diagnostics).reset_index(),
            "holdings": holdings,
            "rebalances": portfolio.rebalances.reset_index(),
            "daily_returns": portfolio.returns.reset_index(),
            "nav": portfolio.nav.reset_index(),
        }
        for filename, table in tables.items():
            table.insert(0, "factor_name", name)
            table.to_csv(
                output / f"{filename}.csv", index=False, mode="w" if i == 0 else "a", header=i == 0
            )


def plot_factor(result: BacktestResult, name: str, *, title: str | None = None):
    """Build a one-page figure for one factor. Matplotlib is only needed here."""
    from matplotlib.dates import AutoDateLocator, ConciseDateFormatter
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    portfolio = result.portfolios[name]
    nav = portfolio.nav
    if nav.empty:
        raise ValueError(f"No invested periods to plot for {name}")
    ic = result.rank_ic_summary.loc[name]
    slope = result.fama_macbeth_summary.loc[name]
    metrics = result.portfolio_summary.loc[name]
    q1 = metrics.loc["Q1"]
    base = metrics.loc["Baseline", "annualized_return"]
    groups = [f"Q{i + 1}" for i in range(result.config.n_groups)]
    navy, teal, muted, orange = "#162F46", "#00796F", "#51697B", "#C35A21"
    fig = Figure(figsize=(13, 9), facecolor="white")
    heading = title or name.replace("_", " ")
    fig.text(0.07, 0.94, heading, fontsize=min(19, 1150 / len(heading)), color=navy, weight="bold")
    family_size = int(ic["family_size"])
    family = "1 candidate" if family_size == 1 else f"{family_size} candidates"
    fig.text(
        0.07,
        0.907,
        f"Portfolio from {nav.index[0]:%d %b %Y} to {nav.index[-1]:%d %b %Y}     /     "
        f"{result.config.horizon}-session forward returns     /     "
        f"{family} per BHY family",
        color=muted,
        fontsize=10,
    )

    def inference_note(row):
        p = row.bhy_pvalue
        if pd.isna(p):
            return "Test unavailable"
        adjusted = "< 0.001" if p < 0.001 else f"{p:.3f}"
        return f"NW t {row.nw_t:.2f}   ·   BHY p {adjusted}"

    entries = [
        (
            "Mean Rank IC",
            f"{ic['mean']:.4f}" if ic.n_obs else "—",
            inference_note(ic),
        ),
        (
            "Fama–MacBeth slope",
            f"{slope['mean'] * 1e4:.2f} bp" if slope.n_obs else "—",
            inference_note(slope),
        ),
        ("Q1 annualized return", f"{q1.annualized_return:.2%}", f"Baseline {base:.2%}"),
        ("Q1 maximum drawdown", f"{q1.max_drawdown:.2%}", f"Sharpe ratio {q1.sharpe:.2f}"),
    ]
    for x, (label, value, note) in zip((0.07, 0.295, 0.535, 0.76), entries, strict=True):
        fig.text(x, 0.855, label, color=muted, fontsize=10)
        fig.text(x, 0.812, value, color=navy, fontsize=19, weight="bold")
        fig.text(x, 0.781, note, color=muted, fontsize=10)

    def axis(bounds, heading, *, dated=True):
        ax = fig.add_axes(bounds)
        ax.set_title(heading, loc="left", pad=13, fontsize=12, weight="bold", color=navy)
        ax.spines[:].set_visible(False)
        ax.tick_params(colors=muted, labelsize=9, length=0, pad=7)
        ax.grid(axis="y", color="#E1E9EB", lw=0.8)
        ax.set_axisbelow(True)
        if dated:
            locator = AutoDateLocator(minticks=4, maxticks=8)
            ax.xaxis.set_major_locator(locator)
            ax.xaxis.set_major_formatter(ConciseDateFormatter(locator))
            ax.margins(x=0)
        return ax

    wealth = axis([0.07, 0.443, 0.88, 0.247], "Growth of one unit of capital")
    for leg, color in zip(("Q1", "Baseline", "Q1-Baseline"), (teal, navy, orange), strict=True):
        wealth.plot(nav.index, nav[leg], label=leg, color=color, lw=1.4)
    wealth.legend(
        loc="lower right",
        bbox_to_anchor=(1, 1.02),
        ncol=3,
        frameon=False,
        labelcolor=navy,
        borderaxespad=0,
    )
    cumulative = axis([0.07, 0.115, 0.4, 0.21], "Cumulative Rank IC")
    series = result.rank_ic[name].dropna().cumsum()
    cumulative.axhline(0, color=muted, lw=0.8)
    if series.empty:
        cumulative.text(
            0.5,
            0.5,
            "No valid Rank IC observations",
            ha="center",
            color=muted,
            transform=cumulative.transAxes,
        )
        cumulative.set_axis_off()
    else:
        cumulative.plot(series.index, series, color=teal, lw=1.6)
    bars = axis([0.565, 0.115, 0.385, 0.21], "Annualized return by group", dated=False)
    bars.bar(
        groups,
        metrics.loc[groups, "annualized_return"],
        width=0.65,
        color=[teal] + ["#92ABBA"] * (len(groups) - 1),
    )
    bars.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=1))
    bars.axhline(0, color=muted, lw=0.8)
    fig.text(
        0.07,
        0.035,
        "Returns exclude trading costs. Q1-Baseline compounds daily return differences.",
        color=muted,
        fontsize=9,
    )
    return fig
