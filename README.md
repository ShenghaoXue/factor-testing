# Factor diagnostics

Measure how a set of alpha scores relates to future returns. Compare Rank IC, Fama–MacBeth slopes and grouped portfolio performance independently. Run one or more horizons in the same experiment so the multiple-testing correction covers the candidates you searched.

Supply daily factor scores and historical closes on a trading calendar. You can test individual assets or aggregate stock scores into industry signals using daily constituent weights and supplied industry closes. You can work entirely in memory, export CSV tables, or add PNG charts.

## First run

Use Python 3.10 or newer. Run the synthetic example or open the [interactive walkthrough](examples/diagnostics.ipynb). Both generate their own data.

```sh
python3 -m pip install -e '.[plot]'
python3 momentum_example.py --demo --horizon 5 --horizon 20 --plot --output outputs/my_demo
```

Open `outputs/my_demo/report.png` for the primary overview, then inspect `summary/rank_ic_summary.csv` and `summary/fama_macbeth_summary.csv`. Each row gives the effect, sample size and two-sided test results. The adjusted p-values account for the submitted research family. A test-level rejection is one piece of evidence. There is no overall pass/fail score.

### Python API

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

Use pandas DataFrames with one row per trading day, unique timezone-naive dates and unique asset IDs as columns. The price index defines the calendar. Omit weekends and holidays, keep missing observations as NaN and use consistently adjusted positive closes. Use only information available at each date, including historical listings, memberships and weights.

The engine aligns by label and checks **all factor columns** against the price columns before cleaning. It reports every unknown asset by factor. Extra price columns are allowed. Start the sample after any lookback warm-up. A missing factor row leaves that date with zero available scores.

```python
cfg = BacktestConfig(
    horizons=(5, 20),
    versions=("raw", "neutralized"),
    cleaning="standard",
    missing_policy="exclude",
    n_groups=5,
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

Here `closes`, both scores, exposures and the control are daily panels. To compare against an external index, set `benchmark="external"` and pass a positive, date-indexed Series as `benchmark_prices=` with a close for every active date.

## Preprocessing and coverage

Cleaning and neutralization are independently optional. When both are enabled, cleaning always runs first. Choose the following settings in `BacktestConfig`.

| Steps | `cleaning` | `versions` |
|---|---|---|
| Neither (default) | `"none"` | `("raw",)` |
| Cleaning only | `"standard"` | `("raw",)` |
| Neutralization only | `"none"` | `("neutralized",)` |
| Cleaning then neutralization | `"standard"` | `("neutralized",)` |

Use `versions=("raw", "neutralized")` to compare scores with and without neutralization in one run. Both versions use the same cleaning settings. Industry aggregation is independently optional and defaults to `False`.

`run.inputs` holds the supplied factors and `case.scores` holds the final scores. **Missing factors and prices stay missing.** No missing score or capitalization is replaced with a peer statistic.

1. **Check required auxiliary data.** Industry neutralization needs labels, size neutralization needs positive market caps, and aggregation needs labels and constituent weights. Supply one date-by-asset panel per required field. The check covers the union of factor assets across every trading date, including missing rows and columns. Unused fields, factor values and prices do not trigger auxiliary warnings.
   - `missing_policy="warn"` is the default. The engine issues one warning listing all affected dates, assets and fields and raises `ValueError` before any backtest runs.
   - `missing_policy="exclude"` omits each affected asset only on that date and only from versions requiring the missing field. The asset can return on the next valid signal. See `case.exclusions` for one row per asset, date and reason. An entirely omitted required panel is a configuration error.
2. **Choose a cleaning mode.** All three modes preserve missing scores. A constant cross-section becomes zero wherever observed when standardization is enabled.
   - `cleaning="none"` (default) leaves observed scores unchanged.
   - `cleaning="standard"` clips at the daily median ± three sample standard deviations, then subtracts the clipped mean and divides by the clipped sample standard deviation. The helper `clean_cross_section(scores)` applies the same two steps.
   - `cleaning="custom"` lets you choose clipping and standardization separately. Set `winsorize_sigma` to a positive multiplier or `None` (default, no clipping). Set `standardize=True` for z-scores or leave it at `False` (default). When both are enabled, clipping runs first.
3. **Neutralize if requested.** Include `"neutralized"` in `versions` to fit daily OLS on the scores from step 2 using industry indicators and log market cap. Set `neutralize_industry=False` for size alone or `neutralize_size=False` for industry alone. Saturated and rank-deficient fits produce unavailable scores. Cleaning always precedes the fit because clipping residuals can reintroduce exposure. The engine leaves residuals on their fitted scale, so their standard deviation can differ from one.
4. **Aggregate if requested.** Compute the weighted mean of surviving constituent scores in each industry using that day's labels and weights. The engine applies no further clipping or standardization.
5. **Check group coverage once before running any horizons.** Choose `n_groups=5` (default) or `n_groups=10`. Every supplied date must have at least that many final scores paired with same-day closes for each factor and version. This includes dates outside the rebalance schedule and the last dates without a complete forward label. A failure lists all affected dates and counts. The check counts industries after aggregation.

Inspect `case.quality.n_available` for daily portfolio eligibility and `case.quality.n_pairs` for scores matched to forward returns. OLS residuals are orthogonal to the selected exposures on the assets used for that day's fit. The exposure diagnostics refer to this sample. Weighted industry averages and smaller portfolios can have different exposures. A sufficient number of observations can still yield a constant signal or ties across group boundaries.

### Trading industry signals

```python
run = run_backtest(
    prices=stock_closes,
    factors=stock_scores,
    industries=daily_industry_codes,
    market_caps=stock_caps,
    industry_weights=constituent_weights,
    industry_prices=industry_closes,
    config=BacktestConfig(
        versions=("neutralized",),
        neutralize_industry=False,
        aggregate_by_industry=True,
        cleaning="standard",
        missing_policy="exclude",
        n_groups=5,
    ),
)
```

This example clips and standardizes daily stock scores, removes log-size exposure, then aggregates the residuals by industry. Supply nonnegative daily weights by stock, as fractions or percentages. Only constituents with a score, a same-day stock close and the required auxiliary data can contribute. The weighted sum is divided by the sum of surviving weights. An industry with zero total weight has a missing score. Equal weights after industry neutralization can make every industry score zero because the within-industry residuals sum to zero.

Industry close columns must match the industry codes. You can also include them as extra columns in `prices` and omit `industry_prices`. The engine uses the supplied industry closes for group eligibility, execution, the internal benchmark and forward labels. Regression controls should also use industry codes.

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

1. At each scheduled rebalance, rank assets with **both a score and a close on the signal date**. Q1 holds the highest scores and QN the lowest. The default preserves ties at their average ranks. Set `tie_method="ordinal"` to split ties in price-column order. A constant signal leaves the groups in cash. Ties can leave some groups empty.
2. **Sell at the execution close** when a holding drops out, including when its signal-day factor, price or both are missing. If the execution close is missing, sell immediately at the most recent earlier observed close. This also applies to a previously held target that has no execution quote. **This is optimistic.** A missing quote often indicates a trading suspension, so an immediate sale at the last price may be impossible in practice. The backtest makes proceeds available immediately and never waits for trading to resume.
3. Buy only at an observed execution close. Skip unavailable targets without changing the original signal ranks. Equal-weight the remaining names within each group after costs. A group with no executable targets holds cash. There are no outstanding instructions between rebalances.
4. Hold shares fixed between scheduled trades so weights drift. A Friday score used at Monday's close first earns Tuesday's return. Between executions, use the last observed close to value a held asset during a quote gap. A later price move affects the group only if it still holds that asset.
5. The default `benchmark="eligible"` applies the same rules to all eligible assets. `"universe"` ignores factor availability and uses assets with observed signal and execution closes in the traded price universe. An external index uses its own supplied closes.

For example, if Friday's score is missing and Monday's execution close is 82, the sale uses 82. If Monday's close is also missing and Thursday's 80 is the last observed price, the sale uses 80 on Monday. In `case.portfolio.fills`, filter for `price_date < execution_date` to audit these sales. The `previous_close_sales` count is available in turnover and the data quality summary even when detailed history is disabled.

### Performance and costs

Buy and sell fees are in basis points of executed notional and default to zero. Position sizing allows fractional shares and budgets for fees. **One-way turnover** is half the sum of purchases and sales divided by pre-trade NAV. Gross daily returns add executed fees back to that day's net P&L. Net results include opening fees, if incurred, and subsequent trading costs.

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

Charts comparing versions or horizons appear when applicable. The turnover chart sums by month for long histories. The CSV preserves daily amounts. Holdings record positions after each rebalance and at the end of the sample. The share quantities persist until the next snapshot. `config.json` includes resolved schedules, controls, hypothesis assignments and the mapping from original factor names to safe directory names.

- Use `export_results(run, path, png=False)` for CSV only. This path works with the base install. Use `csv=False` for charts and metadata only.
- For large searches, set `retain_audit=False` on the configuration to skip collecting position, order and fill history. Use `summary_only=True` on export for five tables and metadata. Default runs keep the full audit.
- Use a different output directory for each experiment. Writing again replaces matching filenames and leaves unrelated prior files in place.

### Optional saved momentum data

The example generates synthetic data by default. To load saved panels, pass a trusted data directory with `--source`. The loader expects `real_data/data_index_daily_quote.csv`, `real_data/data_industry_sw1.csv`, and `outputs/factors/*/factor_manifest.csv` with relative `cleaned_path` entries. Only load trusted pickles because loading can execute code.

```sh
python3 momentum_example.py --source /path/to/data --plot
python3 momentum_example.py --source /path/to/data --all --summary-only --output outputs/all_candidates
python3 momentum_example.py --source /path/to/data --factor direct_industry_momentum_lb005_neut_none --horizon 5 --plot
```

The first command selects the saved five-day raw-momentum variants and uses ten-session labels. The loader trims leading lookback rows to the latest first observation and ends comparisons at the earliest selected panel endpoint. Existing panels can already reflect upstream neutralization. Here `raw` means the engine did no further residualization. The CLI writes CSV by default. Add `--plot` for charts and a primary overview. Run `python3 momentum_example.py --help` for sampling, execution and cost flags.

## Verification and migration

```sh
python3 -m pip install -e '.[test]'
python3 -m pytest -q
```

The test suite uses synthetic inputs by default. To compare against saved data, set `MOMENTUM_5DAY_ROOT` to a trusted data directory containing the files above and `outputs/backtests/rankic_timeseries.csv`. The optional check covers all saved Rank IC series and a complete direct-momentum run.

The daily workflow replaces the former `preprocessing_order`, `imputation` and `market_cap_imputation` options. Remove those arguments and select `missing_policy` for auxiliary data. Orders fill on the scheduled day. Use `price_date` in fills and `previous_close_sales` in turnover to audit missing execution quotes.

When moving from 0.1, replace independent portfolio frequency and first/last settings with `horizons` and `rebalance_timing`. Use `run.cases[name, version, horizon]` for a detailed result and `case.regressions[model]` for a dated fit. Summary indexes now include version and horizon, plus model or gross/net basis and portfolio leg where applicable. The five summary files are under `summary/`.
