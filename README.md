# Factor diagnostics

Measure how a set of alpha scores relates to future returns. Compare Rank IC, Fama–MacBeth slopes and grouped portfolio performance independently. Run one or more horizons in the same experiment so the multiple-testing correction covers the candidates you searched.

The package consumes finished factors and historical closing prices. Signal construction, stock-to-industry aggregation and market-calendar preparation stay upstream. You can work entirely in memory, export CSV tables, or add PNG charts.

## First run

Use Python 3.10 or newer. From a checkout, run the synthetic example or open [the Jupyter walkthrough](examples/diagnostics.ipynb). Neither needs private research data.

```sh
python3 -m pip install -e '.[plot]'
python3 momentum_example.py --demo --horizon 5 --horizon 20 --plot --output outputs/my_demo
```

Open `outputs/my_demo/report.png` for the primary overview, then inspect `summary/rank_ic_summary.csv` and `summary/fama_macbeth_summary.csv`. Each row gives the effect, sample size and two-sided test results. The adjusted p-values account for the submitted research family. A test-level rejection is one piece of evidence. There is no overall pass/fail score.

### Python and Jupyter

```python
from factor_testing import BacktestConfig, export_results, plot_factor, run_backtest
from momentum_example import synthetic_example

prices, factors, _, _ = synthetic_example()
cfg = BacktestConfig(
    horizons=(1, 5, 10, 20),
    primary_horizon=5,
    ic_sampling_frequency="weekly",
    fmb_sampling_frequency="match_ic",
    rebalance_timing="next_period_start",
    n_groups=5,
    buy_cost_bps=5,
    sell_cost_bps=10,
)
run = run_backtest(prices, factors, config=cfg)
print(run.rank_ic_summary[["mean", "n_obs", "nw_t", "nw_pvalue", "bhy_pvalue"]])
print(run.fama_macbeth_summary[["mean", "nw_t", "family_size", "bhy_pvalue"]])

name = "synthetic_momentum_5d"
case = run.case(name, version="raw", horizon=5)
print(case.comparison)
print(case.portfolio.fills.head())
figure = plot_factor(run, name, horizon=5)
export_results(run, "outputs/my_experiment", csv=True, png=True)
```

Use a single DataFrame instead of a mapping to get the name `factor`. The single-horizon shorthand `BacktestConfig(horizon=5)` also works. The default horizon is ten sessions. If the primary horizon is omitted, the first requested horizon drives the overview.

### Your own data

All panels are pandas DataFrames with unique, timezone-naive trading dates as rows and unique asset IDs as columns. Supply a complete trading calendar in the price index and consistent price adjustments. A holiday is absent from the index. A missing quote for one security is NaN. Observed prices must be finite and positive.

Keep factor values, controls, industry labels and capitalization on the dates when they were known. The package sorts and aligns by label. Supply every available factor date. A missing signal row stays missing. Scores for an asset absent from a factor's columns are never manufactured by imputation.

```python
cfg = BacktestConfig(
    horizons=(5, 20),
    versions=("raw", "neutralized"),
    cleaning="notebook",
    preprocessing_order="clean_first",
    market_cap_imputation="median",
    ic_sampling_frequency=5,
    fmb_sampling_frequency="daily",
)
run = run_backtest(
    prices=closes,
    factors={"momentum": momentum, "value": value},
    config=cfg,
    industries=industry_codes,
    market_caps=capitalization,
    controls={"volatility": volatility},
    joint_models={"both": ("momentum", "value")},
    primary_models=("controlled",),
)
```

Here `closes`, the two scores, exposures and control are your aligned panels. To compare against an external index, set `benchmark="external"` and pass a positive, date-indexed Series as `benchmark_prices=` with a close for every active date.

## Preprocessing

The default is `versions=("raw",)` and `cleaning="none"`. **Raw** means no neutralization. It can still reflect cleaning if enabled. Original inputs are in `run.inputs`, processed values in `case.scores`. The package never reuses an excluded asset in a later imputation step.

- **Notebook preset.** For each date, clip at the original median ± three sample standard deviations, fill remaining eligible gaps with the original median and calculate a Z-score using the cleaned sample standard deviation. A nonempty constant cross-section becomes zero and an entirely missing cross-section stays missing.
- **Custom cleaning.** Set `cleaning="custom"` and select `winsorize_sigma` (positive number or `None`), `imputation` (`"none"`, `"mean"` or `"median"`) and `standardize` (boolean). The helper `clean_cross_section(scores)` applies the notebook defaults directly.
- **Neutralization.** Add `"neutralized"` to the selected versions. On each date, project scores on an intercept, industry indicators and log market capitalization. The implementation demeans within industries and then fits within-industry log size, equivalent to dummy-variable OLS. Use `neutralize_industry=False` or `neutralize_size=False` for a single exposure. A saturated or rank-deficient fit is flagged and unavailable.
- **Missing exposures.** Exclude missing required industry labels. Replace missing or nonpositive capitalization with the same-day industry median by default or the mean when selected. Take logs after imputation. Without valid industry peers, exclude that asset for the date. Size-only runs without an industry panel cannot impute missing caps.
- **Order and audit.** Choose `"clean_first"` or `"neutralize_first"`. The latter follows the notebook order. Review `case.quality` and `case.exclusions` for coverage, imputation counts, exclusion reasons, final industry means, log-size correlation and exposure R².

## Timing and samples

The signal on session `t` becomes tradable at close `t + L`. The default and minimum `execution_lag` is one trading session. For horizon `h`, the statistical label is `P[t+L+h] / P[t+L] - 1`. Prices are shifted on the full calendar before sampling. Either missing endpoint invalidates that asset's label. Intermediate missing quotes leave valid endpoints usable. Inspect `run.labels[h]`.

| Fixed horizon | Portfolio calendar | `period_end` | `next_period_start` (default) |
|---|---|---|---|
| 1 session | Daily | Session close | Next session close |
| 5 sessions | Weekly | Last session of week | First session of next week |
| 10 sessions | Biweekly | Last session in two-week block | First session in next block |
| 20 sessions | Monthly | Last session of month | First session of next month |

A Monday holiday moves a weekly start to Tuesday, then the following week's rebalance returns to Monday. The statistical label still covers exactly five sessions. Two-week blocks start on the Monday of the first price week. At the end of a truncated sample the calendar treats a period as complete only if the next weekday belongs to a new period. A holiday beyond the supplied sample cannot be inferred. For daily rebalancing the two conventions share the same interior dates.

**Sampling is independent of trading.** Set `ic_sampling_frequency` or `fmb_sampling_frequency` to `"daily"`, `"weekly"`, `"bi-weekly"`, `"monthly"`, a positive session interval, or explicit trading dates. Calendar sampling uses `ic_when` and `fmb_when` (`"first"` or `"last"`, default last). A weekly observation measures one cross-section. IC defaults to daily and regressions default to `"match_ic"`.

Each horizon uses all estimable dates for its main results. `case.comparison` and `case.regression_comparison` distinguish the full sample, the intersection of estimable dates across horizons and a comparison using eligible assets shared by the requested versions. Dates, paired counts, missing values and offset membership are in `case.samples`.

## Reading inference

- **Rank IC** is the cross-sectional Spearman correlation of matched scores and labels. Ties receive average ranks. The IC information ratio is the mean divided by the sample standard deviation. Cumulative IC sums observations. Rolling IC uses a full window of 20 scheduled observations by default. Insufficient or constant ranks give a missing IC.
- **[Fama–MacBeth](https://r.tidy-finance.org/reference/estimate_fama_macbeth.html)** fits OLS with an intercept on each selected date. The mean slope gives the average forward-return change per score unit. Each estimable date has equal weight. A fit requires at least `min_assets` (default five), full rank and more complete rows than coefficients. Every candidate has a `standalone` model. Supplying `controls` adds `controlled` fits. Named joint models include the selected candidates and the same controls. Inspect `case.regressions[model]` for coefficients, terms and dated fit status.
- **Newey–West** reports two-sided inference alongside conventional standard errors. Automatic Bartlett lags use the larger of the maximum label overlap in scheduled observations and `floor(4 × (n / 100)^(2/9))`, bounded by the observed span. The overlap floor is `ceil(h / s) - 1` for regular sampling every `s` sessions. Missing estimates retain their scheduled positions with zero residual contributions. The variance uses the `n / (n - 1)` multiplier and p-values use a t reference with `n - 1` degrees of freedom. Set `nw_lags` to override.
- **Robustness** starts a non-overlapping sample at each selected date in the first horizon window. Each sample advances to the first selected entry at or after the previous exit. A 20-session horizon sampled every five sessions produces four offsets. The offsets can share returns. Treat the reported estimate ranges and sign consistency as sensitivity checks.
- **[BHY correction](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.false_discovery_control.html)** uses SciPy's dependent-test procedure on Newey–West p-values. The default `family_mode="batch"` pools factors, versions and horizons separately for Rank IC, primary candidate slopes, and each portfolio leg and basis. With 20 candidates, two versions and four horizons, each primary diagnostic has 160 tests for one model per candidate. Controls, intercepts and supplementary comparisons stay outside the family. An untestable planned candidate counts as p = 1 internally and retains a missing reported p-value. Default `alpha=0.05`.

All candidate slopes enter by default. Use `primary_models` to restrict the regression family to prespecified models. Other options for `family_mode` are `"individual"`, `"by_horizon"` and `"combined"` (pool IC and slopes). A `family_key` function overrides that grouping and returns one string per primary hypothesis. For example, the following separates families by version while preserving separate portfolio legs.

```python
def family_key(test):
    return "/".join((test.diagnostic, test.version, test.basis, test.portfolio_leg))

result = run_backtest(prices, factors, config=BacktestConfig(horizons=(5, 20)), family_key=family_key)
```

Include the complete search in the same call. The software has no knowledge of omitted hypotheses or earlier runs.


## Close-to-close portfolio accounting

1. Select targets from the most recent permissible scores. Rank descending with Q1 highest and QN lowest. Use `n_groups=5` by default. Preserve ties at their average ranks, or choose `tie_method="ordinal"` to split ties in price-column order. Constant signals, insufficient assets and empty groups are flagged. Uninvestable allocations remain in cash after any executable liquidations.
2. Mark outgoing shares to the execution close. A Friday score used at Monday's close first earns Tuesday's price return. Reset to equal target weights at scheduled rebalances. Hold share quantities fixed between fills so weights drift.
3. A missing quote blocks a trade. Value existing shares at the last observed close and recognize the full intervening move when trading resumes. Buy only with available cash, reserve the allocation of a suspended buyer, and distribute deferred sale proceeds among the intended purchases. Two new equal positions split available cash equally. No borrowing or cash interest.
4. A new scheduled rebalance cancels unfilled instructions before calculating the replacement target from actual holdings. Track partial orders, scheduled dates, actual fills and delays. Value through the last observed close, including partial final periods and any remaining pending orders.
5. Internal benchmarks use the same execution rules. The default `benchmark="eligible"` holds all factor-eligible assets. `"universe"` includes every asset in the price panel. External index returns use the supplied closes directly.

### Performance and costs

Buy and sell fees are in basis points of executed notional and default to zero. Position sizing allows fractional shares and budgets for fees. **One-way turnover** is half the sum of purchases and sales divided by pre-trade NAV. Cash includes reservations. Gross daily returns add executed fees back to that day's net P&L. Net results include opening fees, if incurred, and subsequent trading costs.

Q1 minus QN compounds daily return differences as a diagnostic spread. For the net spread, the short side pays sell costs when opened and buy costs when covered. Q1 minus Baseline measures excess performance over the selected benchmark. The simulation omits financing, borrow fees and market impact. Risk summaries use 252 sessions per year by default, a zero risk-free rate, and initial capital of one in the drawdown peak.

## Output guide

```text
outputs/my_experiment/
    config.json
    summary/
        rank_ic_summary.csv
        fama_macbeth_summary.csv
        portfolio_summary.csv
        robustness_summary.csv
        data_quality_summary.csv
    factors/<name>/
        comparison/
            ic_decay.png
            neutralization_comparison.png
        <raw or neutralized>/horizon_05/
            rank_ic.csv, regression_results.csv, regression_terms.csv
            samples.csv, ic_comparison.csv, regression_comparison.csv
            data_quality.csv, exclusions.csv, schedule.csv
            holdings.csv, orders.csv, fills.csv, turnover.csv, cash.csv
            daily_returns.csv, nav.csv
            cumulative_ic.png, rolling_ic.png, nav.png, drawdown.png, turnover.png
```

Charts comparing versions or horizons appear when applicable. The turnover chart sums by month for long histories. The CSV preserves daily amounts. Holdings record each target, delayed fill and terminal snapshot. The share quantities persist until the next snapshot. `config.json` includes resolved schedules, controls, hypothesis assignments and the mapping from original factor names to safe directory names.

- Use `export_results(run, path, png=False)` for CSV only. This path works with the base install. Use `csv=False` for charts and metadata only.
- For large searches, set `retain_audit=False` on the configuration to skip collecting position, order and fill history. Use `summary_only=True` on export for five tables and metadata. Default runs keep the full audit.
- Use a different output directory for each experiment. Writing again replaces matching filenames and leaves unrelated prior files in place.

### Existing momentum research

The example reads cleaned panels from trusted local pickle files and never executes the research notebooks. It expects `real_data/data_index_daily_quote.csv`, `real_data/data_industry_sw1.csv`, and `outputs/factors/*/factor_manifest.csv` with relative `cleaned_path` entries. Only load trusted pickles because loading can execute code.

```sh
python3 momentum_example.py --source ../momentum_5day --plot
python3 momentum_example.py --all --summary-only --output outputs/all_candidates
python3 momentum_example.py --factor direct_industry_momentum_lb005_neut_none --horizon 5 --plot
```

The first command selects the six saved five-day raw-momentum variants and uses ten-session labels. The loader clips comparisons at the earliest selected panel endpoint. Existing panels can already reflect upstream neutralization. Here `raw` means the engine did no further residualization. The CLI writes CSV by default. Add `--plot` for charts and a primary overview. Run `python3 momentum_example.py --help` for sampling, execution and cost flags.

## Verification and migration

```sh
python3 -m pip install -e '.[test]'
python3 -m pytest -q
MOMENTUM_5DAY_ROOT=../momentum_5day python3 -m pytest -q tests/test_reference.py
```

The optional reference checks all saved Rank IC series and a complete direct-momentum run. Accounting tests use independent worked examples because notebook 03 restores equal weights every day.

When moving from 0.1, replace independent portfolio frequency and first/last settings with `horizons` and `rebalance_timing`. Use `run.cases[name, version, horizon]` for a detailed result and `case.regressions[model]` for a dated fit. Summary indexes now include version and horizon, plus model or gross/net basis and portfolio leg where applicable. The five summary files are under `summary/`.
