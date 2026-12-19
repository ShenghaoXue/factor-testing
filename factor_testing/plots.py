"""Matplotlib figures built directly from the experiment tables."""

import numpy as np
import pandas as pd
from matplotlib.dates import AutoDateLocator, ConciseDateFormatter
from matplotlib.figure import Figure
from matplotlib.font_manager import fontManager
from matplotlib.ticker import PercentFormatter

from .config import FREQUENCIES

INK, TEXT, GRID = "#163452", "#526B80", "#DFE8ED"
TEAL, COPPER, BLUE = "#00796D", "#BF5727", "#365FBB"
_CJK = ("Noto Sans CJK SC", "PingFang SC", "Heiti TC", "Microsoft YaHei", "SimHei")
_AVAILABLE = {font.name for font in fontManager.ttflist}
_LABEL_FONT = ["DejaVu Sans"] + [name for name in _CJK if name in _AVAILABLE][:1]


def _figure(title, context, footer, *, overview=False):
    fig = Figure(figsize=(12, 8.4 if overview else 5.8), facecolor="white")
    label = dict(parse_math=False, family=_LABEL_FONT)
    fig.text(0.09, 0.92, title, color=INK, size=19, weight="bold", **label)
    fig.text(0.09, 0.866, context, color=TEXT, size=10, **label)
    fig.text(0.09, 0.041, footer, color=TEXT, size=9, **label)
    return fig


def _axis(fig, ylabel, *, xlabel="Trading date", bounds=(0.09, 0.21, 0.875, 0.545), dated=True):
    ax = fig.add_axes(bounds)
    ax.set_ylabel(ylabel, labelpad=9, fontsize=10, color=TEXT)
    ax.set_xlabel(xlabel, labelpad=10, fontsize=10, color=TEXT)
    ax.spines[:].set_visible(False)
    ax.tick_params(colors=TEXT, length=0, labelsize=9, pad=6)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.margins(x=0.015, y=0.1)
    if dated:
        locator = AutoDateLocator(minticks=3, maxticks=7 if bounds[2] > 0.5 else 4)
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(ConciseDateFormatter(locator))
    return ax


def _unavailable(ax, text="No valid observations for this sample"):
    ax.set_axis_off()
    ax.text(0.5, 0.5, text, transform=ax.transAxes, ha="center", va="center", color=TEXT)


def _short_sample(ax, dates):
    """Keep ticks on trading dates even when there is only one close."""
    if 0 < len(dates) <= 6:
        ax.set_xticks(dates, dates.strftime("%d %b %Y"))
        ax.set_xlim(dates[0] - pd.Timedelta(hours=12), dates[-1] + pd.Timedelta(hours=12))


def _legend(ax):
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0, 1.02),
        ncol=5,
        columnspacing=1.6,
        frameon=False,
        fontsize=9,
        borderaxespad=0,
        labelcolor=INK,
    )


def _label(name, limit):
    label = " ".join(name.split())
    if len(label) > limit:
        return f"{label[: limit // 2]}…{label[-(limit // 2 - 1) :]}"
    return label


def _context(key):
    name, version, h = key
    return f"{_label(name, 60)}    /    {version.capitalize()}    /    {h}-session forward return"


def _fmt(value, pattern=".3f"):
    return format(value, pattern) if pd.notna(value) else "—"


def _cumulative(ax, ic):
    if not ic.notna().any():
        _unavailable(ax, "No valid Rank IC observations")
        return
    cumulative = ic.cumsum()
    ax.axhline(0, color=TEXT, lw=0.75)
    ax.fill_between(ic.index, 0, cumulative, color=TEAL, alpha=0.09)
    ax.plot(cumulative, color=TEAL, lw=1.7, marker="o" if ic.count() < 10 else None)
    _short_sample(ax, ic.index)


def _wealth(ax, nav, n, *, gross=None):
    if not nav.notna().any().any():
        _unavailable(ax, "No invested periods")
        return
    # De-emphasize intermediate groups while keeping both tails and the benchmark visible.
    for i in range(2, n):
        ax.plot(nav[f"Q{i}"], color="#B0C2CF", lw=1, label="Middle groups" if i == 2 else None)
    ax.plot(nav["Baseline"], color=INK, lw=1.5, ls="--", label="Benchmark")
    ax.plot(nav[f"Q{n}"], color=COPPER, lw=1.6, label=f"Q{n} · lowest")
    if gross is not None and not gross["Q1"].equals(nav["Q1"]):
        ax.plot(gross["Q1"], color=BLUE, lw=1.4, ls=":", label="Q1 · gross")
    ax.plot(nav["Q1"], color=TEAL, lw=2, label="Q1 · highest")
    _short_sample(ax, nav.index)
    if len(nav) == 1:
        for line in ax.lines:
            line.set_marker("o")
    _legend(ax)


def case_plots(result, key):
    """Yield individual figures, so exports keep only one figure live at a time."""
    case = result.cases[key]
    cfg = result.config
    context = _context(key)
    ic, p = case.rank_ic, case.portfolio
    stats = result.rank_ic_summary.loc[key]
    details = (
        f"{int(stats.n_obs):,} observations     •     Mean Rank IC {_fmt(stats['mean'], '.4f')}"
        f"     •     Newey–West t {_fmt(stats.nw_t, '.2f')}"
        f"     •     BHY p {_fmt(stats.bhy_pvalue, '.4f')}"
    )
    fig = _figure("Cumulative Rank IC", context, details)
    _cumulative(_axis(fig, "Sum of Rank IC", xlabel="Signal date"), ic)
    yield "cumulative_ic", fig

    fig = _figure("Rolling Rank IC", context, details)
    ax = _axis(fig, "Spearman correlation", xlabel="Signal date")
    if ic.notna().any():
        ax.axhline(0, color=TEXT, lw=0.75)
        ax.scatter(ic.index, ic, color="#98B0C3", s=10, alpha=0.56, label="Observed Rank IC")
        rolling = case.rolling_ic
        if rolling.notna().any():
            ax.plot(rolling, color=TEAL, lw=2, label=f"{cfg.rolling_window}-observation mean")
        else:
            ax.plot(
                [], [], color=TEAL, label=f"No complete {cfg.rolling_window}-observation window"
            )
        _short_sample(ax, ic.index)
        _legend(ax)
    else:
        _unavailable(ax)
    yield "rolling_ic", fig

    portfolio_note = (
        f"{FREQUENCIES[key[2]].capitalize()} rebalance     •     "
        f"{cfg.rebalance_timing.replace('_', ' ')}     •     "
        f"{cfg.benchmark} benchmark     •     Buy / sell costs "
        f"{cfg.buy_cost_bps:g} / {cfg.sell_cost_bps:g} bps"
    )
    fig = _figure("Portfolio value after costs", context, portfolio_note)
    _wealth(_axis(fig, "Net asset value (starts at 1)"), p.net_nav, cfg.n_groups, gross=p.nav)
    yield "nav", fig

    fig = _figure("Drawdown after costs", context, portfolio_note)
    ax = _axis(fig, "Return from prior peak")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    _wealth(ax, p.net_nav / p.net_nav.cummax().clip(lower=1) - 1, cfg.n_groups)
    yield "drawdown", fig

    # Long samples contain thousands of largely coincident rebalance spikes.
    # Show their monthly totals and retain the daily fill-level series in CSV.
    monthly = len(p.net_nav) > 252
    fig = _figure(
        "Monthly one-way turnover" if monthly else "Daily one-way turnover", context, portfolio_note
    )
    ax = _axis(fig, "Sum of daily turnover" if monthly else "Fraction of pre-trade NAV")
    if p.turnover.empty:
        _unavailable(ax, "No trading activity")
    else:
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        for leg, color in (("Baseline", INK), (f"Q{cfg.n_groups}", COPPER), ("Q1", TEAL)):
            points = p.turnover[p.turnover["group"] == leg]
            if points.empty:
                continue
            if monthly:
                points = points.groupby(points["date"].dt.to_period("M")).agg(
                    date=("date", "last"), turnover=("turnover", "sum")
                )
            ax.plot(
                points["date"],
                points["turnover"],
                color=color,
                lw=1,
                label=leg,
                alpha=0.8,
                marker=".",
                markersize=4,
            )
        ax.set_ylim(bottom=0)
        _short_sample(ax, pd.DatetimeIndex(p.turnover["date"].unique()))
        _legend(ax)
    yield "turnover", fig


def comparison_plots(result, name):
    """Compare horizons on shared dates and versions on matched assets."""
    cfg = result.config
    horizons = sorted(cfg.horizons)
    versions = cfg.versions
    for filename, sample, title, note, enabled in (
        (
            "ic_decay",
            "common_dates",
            "Rank IC across horizons",
            "Common signal dates within each version",
            len(horizons) > 1,
        ),
        (
            "neutralization_comparison",
            "matched",
            "Rank IC before and after neutralization",
            "Matched eligible observations within each horizon",
            len(versions) > 1,
        ),
    ):
        if not enabled:
            continue
        fig = _figure(title, _label(name, 80), note)
        ax = _axis(fig, "Mean Rank IC", xlabel="Forward horizon (trading sessions)", dated=False)
        positions = np.arange(len(horizons))
        width = 0.65 / len(versions)
        ax.axhline(0, color=TEXT, lw=0.9)
        for i, version in enumerate(versions):
            means = [
                result.cases[name, version, h].comparison.loc[sample, "mean"] for h in horizons
            ]
            bars = ax.bar(
                positions + width * (i - (len(versions) - 1) / 2),
                means,
                width=width * 0.93,
                color=TEAL if version == "raw" else BLUE,
                label=version.capitalize(),
            )
            ax.bar_label(bars, labels=[_fmt(m, ".4f") for m in means], padding=4, color=TEXT)
            for bar, mean in zip(bars, means, strict=True):
                if pd.isna(mean):
                    ax.annotate(
                        "N/A",
                        (bar.get_x() + bar.get_width() / 2, 0),
                        ha="center",
                        xytext=(0, 4),
                        textcoords="offset points",
                        color=TEXT,
                    )
        ax.set_xticks(positions, horizons)
        ax.margins(x=0.12, y=0.18)
        _legend(ax)
        yield filename, fig


def overview(result, key, title):
    """One-page notebook overview of primary inference and net portfolios."""
    case = result.cases[key]
    n = result.config.n_groups
    ic = result.rank_ic_summary.loc[key]
    regressions = result.fama_macbeth_summary.xs(key, level=("factor_name", "version", "horizon"))
    primary = regressions[regressions.primary_model]
    slope = (primary if not primary.empty else regressions).iloc[0]
    footer = (
        f"Regression model · {_label(slope.name, 30)}     •     "
        f"{FREQUENCIES[key[2]].capitalize()} rebalance     •     "
        f"{result.config.benchmark} benchmark     •     Net of costs"
    )
    fig = _figure(_label(title or "Factor diagnostics", 48), _context(key), footer, overview=True)
    portfolio = result.portfolio_summary.loc[(*key, "net", "Q1")]

    def test(row):
        return f"NW t {_fmt(row.nw_t, '.2f')}     BHY p {_fmt(row.bhy_pvalue, '.4f')}"

    entries = [
        ("Mean Rank IC", _fmt(ic["mean"], ".4f"), test(ic)),
        ("Fama–MacBeth slope (bp)", _fmt(slope["mean"] * 10_000, ".4g"), test(slope)),
        (
            "Q1 annualized return",
            _fmt(portfolio.annualized_return, ".2%"),
            f"Sharpe {_fmt(portfolio.sharpe, '.2f')}",
        ),
        (
            "Q1 maximum drawdown",
            _fmt(portfolio.max_drawdown, ".2%"),
            f"{int(portfolio.n_obs):,} observations",
        ),
    ]
    for x, (label, value, caption) in zip((0.09, 0.32, 0.55, 0.78), entries, strict=True):
        fig.text(x, 0.79, label, fontsize=10, color=TEXT)
        fig.text(x, 0.742, value, fontsize=19, weight="bold", color=INK)
        fig.text(x, 0.704, caption, fontsize=9, color=TEXT)
    _wealth(
        _axis(fig, "Net asset value", bounds=(0.09, 0.385, 0.875, 0.22)), case.portfolio.net_nav, n
    )
    _cumulative(
        _axis(fig, "Sum of Rank IC", bounds=(0.09, 0.15, 0.875, 0.125), xlabel="Signal date"),
        case.rank_ic,
    )
    return fig
