"""Run candidate panels on fixed label windows and separate observation calendars."""

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from numbers import Integral, Real

import numpy as np
import pandas as pd

from .config import FREQUENCIES, BacktestConfig
from .families import FamilyKey, adjust_families
from .inference import FamaMacBethResult, fama_macbeth
from .panels import aligned, calculate_rank_ic, forward_returns, panel
from .portfolios import PortfolioResult, get_rebalance_dates, risk_metrics, simulate_portfolios
from .preprocessing import prepare_batch
from .sampling import ObservationPlan, describe, observation_dates, robustness

CaseKey = tuple[str, str, int]
CASE_INDEX = ["factor_name", "version", "horizon"]


@dataclass
class FactorResult:
    scores: pd.DataFrame
    quality: pd.DataFrame
    exclusions: pd.DataFrame
    rank_ic: pd.Series
    rolling_ic: pd.Series
    regressions: dict[str, FamaMacBethResult]
    schedule: pd.DatetimeIndex
    portfolio: PortfolioResult
    samples: pd.DataFrame
    comparison: pd.DataFrame
    regression_comparison: pd.DataFrame


@dataclass
class BacktestResult:
    config: BacktestConfig
    metadata: dict
    inputs: dict[str, pd.DataFrame]
    labels: dict[int, pd.DataFrame]
    cases: dict[CaseKey, FactorResult]
    rank_ic_summary: pd.DataFrame
    fama_macbeth_summary: pd.DataFrame
    portfolio_summary: pd.DataFrame
    robustness_summary: pd.DataFrame
    data_quality_summary: pd.DataFrame

    def case(self, name, *, version=None, horizon=None):
        """Select a detailed result. Defaults to the first version and primary horizon."""
        return self.cases[
            name,
            version or self.config.versions[0],
            self.config.horizon if horizon is None else horizon,
        ]

    @property
    def rank_ic(self):
        return pd.DataFrame({name: self.case(name).rank_ic for name in self.inputs})

    @property
    def portfolios(self):
        return {name: self.case(name).portfolio for name in self.inputs}

    @property
    def regressions(self):
        return {name: self.case(name).regressions for name in self.inputs}


def _table(rows, *levels):
    index = pd.MultiIndex.from_tuples(list(rows), names=CASE_INDEX + list(levels))
    table = pd.DataFrame(list(rows.values()), index=index)
    for field in ("n_obs", "nw_lags"):
        if field in table:
            table[field] = table[field].astype(int)
    return table


def _models(factors, controls, joint_models):
    """Standalone and controlled fits are per factor. Joint fits are shared."""
    names = [*factors, *controls]
    if any(not isinstance(n, str) or not n.strip() or n == "intercept" for n in names):
        raise ValueError("Use nonempty string names and reserve 'intercept'")
    if len(set(names)) != len(names):
        raise ValueError("Supply distinct names for factors and controls")
    for name, terms in joint_models.items():
        if not isinstance(name, str) or not name.strip() or name in ("standalone", "controlled"):
            raise ValueError("Joint models need distinct nonempty names")
        if (
            isinstance(terms, str)
            or len(terms) < 2
            or len(set(terms)) != len(terms)
            or not set(terms).issubset(factors)
        ):
            raise ValueError(f"Choose at least two distinct submitted factors for model {name}")
    for name in factors:
        yield "standalone", (name,), {}
        if controls:
            yield "controlled", (name,), controls
    for model, terms in joint_models.items():
        yield model, tuple(terms), controls


def _fit(panels, labels, plan, config):
    if not plan.dates.empty:
        return fama_macbeth(
            panels,
            labels.loc[plan.dates],
            min_assets=config.min_assets,
            nw_lags=config.nw_lags,
            horizon=plan.overlap_lags + 1,
        )
    # A short evaluation window can contain no complete calendar period.
    estimates = pd.DataFrame(index=plan.dates, columns=["intercept", *panels], dtype=float)
    diagnostics = pd.DataFrame(index=plan.dates, columns=["n_assets", "r_squared", "status"])
    stats = {name: describe(series, plan, config.nw_lags) for name, series in estimates.items()}
    return FamaMacBethResult(estimates, diagnostics, pd.DataFrame(stats).T.rename_axis("term"))


def _fits(scores, models, labels, plan, config):
    by_name = {name: {} for name in scores}
    for model, terms, controls in models:
        panels = {name: scores[name] for name in terms}
        fit = _fit({**panels, **controls}, labels, plan, config)
        for name in terms:
            by_name[name][model] = fit
    return by_name


def _rank(scores, labels, plan, minimum):
    if plan.dates.empty:
        return pd.Series(index=plan.dates, name="rank_ic", dtype=float)
    return calculate_rank_ic(scores, labels.loc[plan.dates], minimum)


def _sample_table(labels, config, ic, matched_ic, fits, matched_fits, name, ic_plan, fmb_plan):
    calendar = labels.index
    samples = pd.DataFrame(index=calendar)
    for prefix, plan in (("ic", ic_plan), ("fmb", fmb_plan)):
        samples[prefix + "_selected"] = calendar.isin(plan.dates)
        for column, flag in plan.flags(prefix).items():
            samples[column] = calendar.isin(plan.dates[flag])
    sessions = calendar.to_series()
    samples["entry"] = sessions.shift(-config.execution_lag)
    samples["exit"] = sessions.shift(-config.execution_lag - config.horizon)
    samples["ic_valid"] = ic.reindex(calendar).notna()
    samples["ic_matched_estimate"] = matched_ic
    for model, fit in fits.items():
        estimate = matched_fits[model].coefficients[name]
        samples[f"fmb_valid_{model}"] = fit.coefficients[name].reindex(calendar).notna()
        samples[f"fmb_matched_estimate_{model}"] = estimate
        samples[f"fmb_matched_assets_{model}"] = matched_fits[model].diagnostics.n_assets
    return samples


def _compare(series, matched, common, plan, cfg, *, ic=False):
    rows = {"full": series, "common_dates": series.where(common), "matched": matched}
    return pd.DataFrame.from_dict(
        {label: describe(x, plan, cfg.nw_lags, rank_ic=ic) for label, x in rows.items()},
        orient="index",
    ).rename_axis("sample")


def _common_samples(cases, plans, cfg):
    """Use like-for-like dates even when one version has constant residuals."""
    for (name, version, h), case in cases.items():
        siblings = [cases[name, version, k] for k in cfg.horizons]
        versions = [cases[name, v, h] for v in cfg.versions]
        ic_plan, fmb_plan = plans[h]
        common = pd.concat([s.samples["ic_valid"] for s in siblings], axis=1).all(axis=1)
        matched = (
            pd.concat([s.samples.ic_matched_estimate for s in versions], axis=1).notna().all(axis=1)
        )
        case.samples["ic_common"] = common
        case.samples["ic_matched"] = matched
        case.comparison = _compare(
            case.rank_ic,
            case.samples.loc[ic_plan.dates, "ic_matched_estimate"].where(matched),
            common,
            ic_plan,
            cfg,
            ic=True,
        )
        tables = {}
        for model, fit in case.regressions.items():
            common = pd.concat([s.samples[f"fmb_valid_{model}"] for s in siblings], axis=1).all(
                axis=1
            )
            case.samples[f"fmb_common_{model}"] = common
            column = f"fmb_matched_estimate_{model}"
            matched = pd.concat([s.samples[column] for s in versions], axis=1).notna().all(axis=1)
            case.samples[f"fmb_matched_valid_{model}"] = matched
            tables[model] = _compare(
                fit.coefficients[name],
                case.samples.loc[fmb_plan.dates, column].where(matched),
                common,
                fmb_plan,
                cfg,
            )
        case.regression_comparison = pd.concat(tables, names=["model", "sample"])


def _quality(case):
    table = case.quality
    q = table.filter(regex="^n_").sum().to_dict()
    for field in (
        "coverage_before",
        "coverage_after",
        "max_abs_industry_mean",
        "log_cap_corr",
        "exposure_r_squared",
    ):
        q[field] = table[field].mean()
    q["n_sessions"] = len(table)
    q["n_valid_ic"] = case.rank_ic.count()
    q["n_missing_labels"] = table["missing_endpoints"].sum()
    q["n_incomplete_sessions"] = int(case.samples.exit.isna().sum())
    q["n_unavailable_scores"] = table["n_valid"].eq(0).sum()
    q["n_partial_periods"] = case.portfolio.rebalances["partial_period"].sum()
    ledger = case.portfolio.cash
    q["previous_close_sales"] = case.portfolio.turnover.previous_close_sales.sum()
    q["terminal_stale_positions"] = ledger.loc[ledger.date == table.index[-1], "stale_count"].sum()
    return q


def _number(value):
    if isinstance(value, (tuple, list)):
        return [_number(v) for v in value]
    if isinstance(value, (bool, str)) or value is None:
        return value
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real):
        return float(value)
    raise TypeError(f"Unsupported setting {value!r}")


def _metadata(config, cases, models, primary, custom):
    first = next(iter(cases.values()))
    calendar = first.samples.index
    anchor = calendar[0] - pd.Timedelta(days=calendar[0].weekday())

    def iso(index):
        return index.strftime("%Y-%m-%d").tolist()

    return dict(
        **{key: _number(value) for key, value in asdict(config).items()},
        two_week_anchor=anchor.date().isoformat(),
        execution_price="close",
        missing_execution_price={"buy": "skip", "sell": "last_observed_close"},
        sample_start=calendar[0].date().isoformat(),
        sample_end=calendar[-1].date().isoformat(),
        ic_dates=iso(calendar[first.samples.ic_selected]),
        fmb_dates=iso(calendar[first.samples.fmb_selected]),
        portfolio_frequencies={str(h): FREQUENCIES[h] for h in config.horizons},
        rebalance_dates={str(h): iso(case.schedule) for (_, _, h), case in cases.items()},
        regression_models=[
            dict(name=model, candidates=list(terms), controls=list(ctrl), primary=model in primary)
            for model, terms, ctrl in models
        ],
        custom_families=custom,
        turnover_definition="(buys + sales) / (2 * pre-trade NAV)",
        comparison_dates="Intersection of estimable dates per factor, version and diagnostic/model",
    )


def _industry_closes(close, prepared, industry_prices):
    """Trade supplied industry closes, keeping constituent prices out of the benchmark."""
    industries = pd.Index(
        [
            label
            for versions in prepared.values()
            for label in next(iter(versions.values())).scores.columns
        ]
    ).unique()
    if industry_prices is not None:
        close = panel(industry_prices, "industry_prices", prices=True).reindex(index=close.index)
    missing = industries.difference(close.columns, sort=False)
    if len(missing):
        raise ValueError(f"Missing price columns for industries {missing.tolist()}")
    return close.loc[:, close.columns.isin(industries)]


def _check_coverage(close, prepared, n_groups):
    """Check every date once per final score panel, before building any horizon."""
    failures = []
    quoted = close.notna()
    for name, versions in prepared.items():
        for version, item in versions.items():
            scores = item.scores
            available = (scores.notna() & quoted[scores.columns]).sum(axis=1)
            item.quality["n_available"] = available
            for date, count in available[available < n_groups].items():
                status = item.quality.at[date, "status"]
                detail = "" if status == "ok" else f" ({status})"
                failures.append(f"{name}/{version} on {date.date()} has {int(count)}{detail}")
    if failures:
        raise ValueError(
            f"Each date needs at least {n_groups} assets with a score and a close. "
            + " | ".join(failures)
        )


def _prepare(close, factors, config, industries, market_caps, industry_weights, industry_prices):
    if not factors:
        raise ValueError("Supply at least one factor")
    inputs = {name: panel(frame, name) for name, frame in factors.items()}
    missing = {}
    for name, scores in inputs.items():
        if not scores.index.isin(close.index).all():
            raise ValueError(f"{name} contains dates outside the trading calendar")
        absent = scores.columns.difference(close.columns, sort=False)
        if len(absent):
            missing[name] = absent.tolist()
    if missing:
        raise ValueError(f"Factor assets missing from prices by candidate {missing}")

    aligned_scores = {}
    for name, scores in inputs.items():
        columns = close.columns[close.columns.isin(scores.columns)]
        daily = scores.reindex(index=close.index, columns=columns)
        if config.aggregate_by_industry:
            # Only priced constituents can contribute to a daily industry signal.
            daily = daily.where(close[columns].notna())
        aligned_scores[name] = daily
    prepared = prepare_batch(
        aligned_scores,
        config,
        industries=industries,
        market_caps=market_caps,
        industry_weights=industry_weights,
    )
    if config.aggregate_by_industry:
        close = _industry_closes(close, prepared, industry_prices)
    _check_coverage(close, prepared, config.n_groups)
    return inputs, prepared, close


def _build_cases(close, prepared, labels, cfg, models, plans, benchmark_prices):
    cases = {}
    for h in cfg.horizons:
        config = replace(cfg, horizon=h, horizons=(h,), primary_horizon=h)
        schedule = get_rebalance_dates(close.index, config.frequency, config.rebalance_timing)
        schedule = schedule[schedule.isin(close.index[config.execution_lag :])]
        ic_plan, fmb_plan = plans[h]
        future = labels[h]
        for version in cfg.versions:
            scores = {name: items[version].scores for name, items in prepared.items()}
            fits = _fits(scores, models, future, fmb_plan, cfg)
            # Neutralized observations are normally a subset. Test masks
            # explicitly in case cleaning produces different missing patterns.
            matched = {}
            for name, x in scores.items():
                mask = x.notna()
                for item in prepared[name].values():
                    mask &= item.scores.notna()
                matched[name] = x if mask.equals(x.notna()) else x.where(mask)
            identical = all(matched[name] is x for name, x in scores.items())
            matched_fits = fits if identical else _fits(matched, models, future, fmb_plan, cfg)
            for name, x in scores.items():
                item = prepared[name][version]
                ic = _rank(x, future, ic_plan, cfg.min_assets)
                matched_ic = (
                    ic
                    if matched[name] is x
                    else _rank(matched[name], future, ic_plan, cfg.min_assets)
                )
                samples = _sample_table(
                    future,
                    config,
                    ic,
                    matched_ic,
                    fits[name],
                    matched_fits[name],
                    name,
                    ic_plan,
                    fmb_plan,
                )
                valid = future[x.columns].notna() & x.notna()
                counts = valid.sum(axis=1)
                samples["ic_n_assets"] = counts.where(samples.ic_selected)
                samples["ic_matched_n_assets"] = (
                    (valid & matched[name].notna()).sum(axis=1).where(samples.ic_selected)
                )
                quality = item.quality.copy()
                quality["n_pairs"] = counts
                quality["missing_endpoints"] = (quality.n_valid - counts).where(
                    samples.exit.notna(), 0
                )
                quality["ic_status"] = np.select(
                    [
                        ~samples.ic_selected,
                        samples.exit.isna(),
                        counts < cfg.min_assets,
                        ~samples.ic_valid,
                    ],
                    ["not_sampled", "incomplete_horizon", "insufficient_assets", "constant_ranks"],
                    default="ok",
                )
                portfolio = simulate_portfolios(
                    close, x, schedule, config, benchmark_prices=benchmark_prices
                )
                cases[name, version, h] = FactorResult(
                    x,
                    quality,
                    item.exclusions,
                    ic,
                    ic.rolling(cfg.rolling_window).mean(),
                    fits[name],
                    schedule,
                    portfolio,
                    samples,
                    pd.DataFrame(),
                    pd.DataFrame(),
                )
    _common_samples(cases, plans, cfg)
    return cases


def _summarize(cases, plans, primary, cfg, family_key):
    ranks, slopes, metrics, quality, offsets = {}, {}, {}, {}, {}
    for key, case in cases.items():
        name, _, h = key
        ic_plan, fmb_plan = plans[h]
        ranks[key] = case.comparison.loc["full"].to_dict()
        ranks[key]["mean_assets"] = case.samples.loc[case.samples.ic_valid, "ic_n_assets"].mean()
        quality[key] = _quality(case)
        for row in robustness(case.rank_ic, ic_plan, cfg.nw_lags):
            offsets[(*key, "rank_ic", "rank_ic", row.pop("offset"))] = row
        for model, fit in case.regressions.items():
            entry = case.regression_comparison.loc[(model, "full")].to_dict()
            valid = fit.diagnostics.status.eq("ok")
            entry.update(
                primary_model=model in primary,
                mean_r_squared=fit.diagnostics.r_squared.mean(),
                mean_assets=fit.diagnostics.loc[valid, "n_assets"].mean(),
            )
            slopes[(*key, model)] = entry
            for row in robustness(fit.coefficients[name], fmb_plan, cfg.nw_lags):
                offsets[(*key, "fama_macbeth", model, row.pop("offset"))] = row
        p = case.portfolio
        amounts = p.turnover.groupby("group")[["turnover", "costs"]].sum()
        for basis, table in (("gross", p.returns), ("net", p.net_returns)):
            for leg, returns in table.items():
                stats = risk_metrics(returns, cfg.annualization, cfg.nw_lags).to_dict()
                stats.update(
                    first_date=returns.first_valid_index(), last_date=returns.last_valid_index()
                )
                if leg in amounts.index:
                    stats.update(
                        total_turnover=amounts.at[leg, "turnover"],
                        total_costs=amounts.at[leg, "costs"] if basis == "net" else 0.0,
                    )
                metrics[(*key, basis, leg)] = stats

    adjust_families(
        {"rank_ic": ranks, "fama_macbeth": slopes, "portfolio": metrics}, cfg, family_key
    )
    return (
        _table(ranks),
        _table(slopes, "model"),
        _table(metrics, "basis", "portfolio_leg"),
        _table(offsets, "diagnostic", "model", "offset"),
        _table(quality),
    )


def run_backtest(
    prices: pd.DataFrame,
    factors: Mapping[str, pd.DataFrame] | pd.DataFrame,
    *,
    config: BacktestConfig | None = None,
    industries: pd.DataFrame | None = None,
    market_caps: pd.DataFrame | None = None,
    industry_weights: pd.DataFrame | None = None,
    industry_prices: pd.DataFrame | None = None,
    controls: Mapping[str, pd.DataFrame] | None = None,
    joint_models: Mapping[str, Sequence[str]] | None = None,
    primary_models: Sequence[str] | None = None,
    benchmark_prices: pd.Series | None = None,
    family_key: FamilyKey | None = None,
) -> BacktestResult:
    """Run all requested horizons and versions as one experiment.

    Panels are indexed by trading date with assets as columns. For industry
    aggregation, provide daily constituent weights and industry closes either
    in industry_prices or as extra columns in prices. Controls use the final
    traded asset IDs.

    Every candidate gets a standalone fit and, if controls are supplied, a
    controlled fit. Named joint models use the same controls. By default all
    candidate slopes enter the regression family. Select primary_models to
    keep specific models descriptive. family_key maps a Hypothesis to a label.
    """
    cfg = config or BacktestConfig()
    close = panel(prices, "prices", prices=True)
    if isinstance(factors, pd.DataFrame):
        factors = {"factor": factors}
    inputs, prepared, close = _prepare(
        close, factors, cfg, industries, market_caps, industry_weights, industry_prices
    )
    controls = controls or {}
    aligned_controls = {key: aligned(x, close, key) for key, x in controls.items()}
    models = list(_models(factors, aligned_controls, joint_models or {}))
    available = {model for model, _, _ in models}
    primary = available if primary_models is None else set(primary_models)
    if not primary or not primary.issubset(available):
        raise ValueError("Select primary_models from the requested regressions")
    if cfg.benchmark == "external":
        if not isinstance(benchmark_prices, pd.Series):
            raise ValueError("Supply a Series of benchmark_prices for the external benchmark")
        benchmark_prices = panel(
            benchmark_prices.to_frame("benchmark"), "benchmark", prices=True
        ).iloc[:, 0]

    ic_dates = observation_dates(close.index, cfg.ic_sampling_frequency, cfg.ic_when)
    fmb_dates = (
        ic_dates
        if cfg.fmb_sampling_frequency == "match_ic"
        else observation_dates(close.index, cfg.fmb_sampling_frequency, cfg.fmb_when)
    )
    plans = {
        h: (
            ObservationPlan.build(close.index, ic_dates, h),
            ObservationPlan.build(close.index, fmb_dates, h),
        )
        for h in cfg.horizons
    }
    labels = {h: forward_returns(close, h, execution_lag=cfg.execution_lag) for h in cfg.horizons}
    cases = _build_cases(close, prepared, labels, cfg, models, plans, benchmark_prices)
    results = _summarize(cases, plans, primary, cfg, family_key)
    metadata = _metadata(cfg, cases, models, primary, family_key is not None)
    metadata["hypothesis_families"] = [
        {
            **dict(zip(frame.index.names, key, strict=True)),
            "diagnostic": diagnostic,
            "family_id": None if pd.isna(label) else label,
        }
        for diagnostic, frame in zip(
            ("rank_ic", "fama_macbeth", "portfolio"), results[:3], strict=True
        )
        for key, label in frame.family_id.items()
    ]
    return BacktestResult(cfg, metadata, inputs, labels, cases, *results)
