# Factor testing

Test cross-sectional signals against future returns, inspect the holdings behind each
portfolio, and compare inference before and after accounting for dependence. The Python
package takes date-by-asset pandas DataFrames. The example reads the existing
`momentum_5day` research folder without executing or modifying any notebooks.

## Run the five-day example

Use Python 3.10 or newer. From the repository root, install the package and plotting extra.

```sh
python3 -m pip install -e '.[plot]'
python3 momentum_example.py --plot
```

The default source is `../momentum_5day`. The example selects all six cleaned panels
with `lookback_days == 5` and `variant == "raw_momentum"` in the two manifests. The
chart focuses on `direct_industry_momentum_lb005_neut_none`. Its raw score is the
industry close divided by the close five sessions earlier. Notebook 02 clips each
day's scores at the median ± three sample standard deviations, fills gaps with
the median, then standardizes across industries. The example uses the saved scores.

Open `outputs/momentum_5day/report.png` and `rank_ic_summary.csv` in the same folder.
Each run overwrites its named output files. Use a different `--output` to retain
separate runs.

| Goal | Command |
| --- | --- |
| Run without private data | `python3 momentum_example.py --demo --plot` |
| Point to a different notebook folder | `python3 momentum_example.py --source /path/to/momentum_5day` |
| Test a five-session return horizon | `python3 momentum_example.py --horizon 5 --output outputs/h5` |
| Test all 252 manifest entries as one set of candidates | `python3 momentum_example.py --all --summary-only` |
| Choose an exact factor | `python3 momentum_example.py --factor stock_agg_momentum_lb005_neut_industry` |

Repeat `--factor` to define a comparison. Use `--nw-lags` and `--alpha` to override the
automatic lag count and 5% false discovery rate. Select the whole family you searched
before interpreting adjusted p-values. A single-factor run cannot correct for candidates
omitted from that run.

The loader needs `real_data/data_index_daily_quote.csv`, `real_data/data_industry_sw1.csv`,
and `outputs/factors/*/factor_manifest.csv` plus their `cleaned_path` files. **Only open
trusted projects**, since pandas pickle files can execute code. Research data, generated
reports, and Python environments are excluded from Git. The demo uses seeded synthetic prices.

## Use your own factors

Supply a unique, timezone-naive trading date per row and unique asset labels as columns.
Prices must be positive wherever present. Use consistent price adjustments and provide
scores and controls that were observable on their labeled dates. The package aligns
by date and asset name, sorts dates, and preserves the order of price columns for ties.

```python
from factor_testing import BacktestConfig, export_results, run_backtest
from momentum_example import synthetic_example

prices, factors, _, _ = synthetic_example()  # Replace with your own DataFrames.
config = BacktestConfig(horizon=10, frequency="bi-weekly", n_groups=5)
run = run_backtest(prices, factors, config=config)

print(run.rank_ic_summary[["mean", "iid_t", "nw_t", "nw_pvalue", "bhy_pvalue"]])
print(run.fama_macbeth_summary[["mean", "nw_se", "nw_t", "bhy_reject"]])
print(run.portfolio_summary.xs("Q1-Q5", level="portfolio_leg"))
print(run.portfolios["synthetic_momentum_5d"].holdings.head())
export_results(run, "outputs/my_run")
```

Pass one DataFrame as `factors` to test it under the label `factor`, or pass a mapping
of names to panels. `run_backtest` fits a separate regression for each candidate.
Use `controls={"log_size": log_size_panel}` for the same controls in every regression.
Controls have no effect on Rank IC or portfolio sorts. To estimate a **joint** model
of several signals, pass the panels together to `fama_macbeth`.

```python
from factor_testing import bhy, fama_macbeth, forward_returns

future = forward_returns(prices, horizon=10)
fit = fama_macbeth(factors, future, horizon=10)
print(fit.summary)      # Mean coefficient and time-series inference for every term.
print(fit.diagnostics)  # Cross-sectional sample size, R² and fit status by date.
print(bhy(fit.summary.loc[list(factors), "nw_pvalue"]))
```

## Timing and portfolio accounting

- **Signals and returns.** A score observed at close `t` predicts
  `P[t + 1 + h] / P[t + 1] - 1`. The default horizon `h` is ten trading sessions.
  The five-session lookback sets the signal, independently of the forward horizon.
  Daily tests use only matched, non-missing pairs. No prices are forward-filled.
- **Rebalancing.** Choose `daily`, `weekly`, `bi-weekly`, or `monthly`, with
  `when="first"` or `"last"`. The default schedule takes the first observed session
  in each two-week block anchored to the Monday of the first return week. Supply
  `rebalance_dates=` to override it with your own trading sessions.
- **Execution.** At a rebalance close, use the latest score row strictly before that
  date. The old portfolio earns the rebalance day's return. New positions earn returns
  starting on the following session through the next rebalance close, inclusive.
  The last period runs through the final price row. Sparse scores remain available
  until superseded. The example caps prices at the earliest panel endpoint.
- **Selection.** A member needs a score and a valid trade-date price. No future quote
  enters that decision. Q1 contains the highest scores unless `higher_is_better=False`.
  Ties follow price-column order and groups use `pandas.qcut` on ordinal ranks. A fully
  constant signal normally leaves the strategy in cash. The notebook example sets
  `constant_signal="rank"` for its ordering convention and flags these rebalances.
- **Weighting.** Constituents stay fixed within each holding period. Daily returns
  are equal-weight averages, implying daily restoration of equal weights. The baseline
  includes all common assets with a trade-date price. A missing return for a held
  asset or benchmark member raises an error. Resolve delistings and missing quotes
  upstream. After launch, insufficient scores put groups in zero-return cash.
- **Performance.** NAV compounds daily returns from one unit. A daily loss of 100%
  or more exhausts capital. Spreads compound daily return differences. Maximum
  drawdown is a positive loss magnitude and includes starting capital in the peak,
  so an initial decline can produce a larger drawdown than the notebook reports.
  Annualization defaults to 252 sessions and Sharpe uses a zero risk-free rate.
  Returns are gross of trading costs, slippage, financing, and short borrow fees.

## Reading the tests

1. **Rank IC** is the daily cross-sectional Spearman correlation with forward returns,
   with average ranks for ties. ICIR is the time-series mean divided by the sample
   standard deviation. A day with constant ranks or too few pairs is untestable.
2. **Fama–MacBeth** uses the supplied characteristics or pre-estimated exposures.
   Each date gets one cross-sectional OLS fit with an intercept. Coefficients are
   averaged with equal weight per estimable date. The slope measures forward return
   per unit of score. A regression needs at least `min_assets` complete rows and
   more observations than coefficients. Singular dates are flagged and excluded.
   See the [Fama–MacBeth regression description](https://r.tidy-finance.org/reference/estimate_fama_macbeth.html).
3. **Newey–West** adjusts the standard error of the mean IC, each coefficient, and
   each portfolio's daily return. The Bartlett kernel uses the larger of `h - 1`
   and `floor(4 × (n / 100)^(2/9))` lags by default, bounded by the observed span.
   Daily portfolio returns use `h = 1`. An explicit lag count overrides both rules.
   Missing dates retain their session positions with zero residual contributions.
   The variance includes the small-sample multiplier `n / (n - 1)`. Two-sided
   p-values use a t reference with `n - 1` degrees of freedom. Compare `iid_t` with
   `nw_t` to inspect the effect of dependence. The implementation is tested against
   [statsmodels HAC covariance](https://www.statsmodels.org/stable/generated/statsmodels.stats.sandwich_covariance.cov_hac.html).
4. **BHY** adjusts the Newey–West p-values using
   [SciPy's dependent-test procedure](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.false_discovery_control.html)
   (`method="by"`). Rank IC, primary slopes, and each named portfolio leg form
   separate families across the submitted factors. Untestable candidates count
   toward family size as p = 1 and retain missing reported p-values. A true
   `bhy_reject` means the adjusted p-value is at most `alpha`. To control a single
   family across several horizons or metrics, pass all their unadjusted
   `nw_pvalue` entries together to `bhy` with unique labels.

## Files and verification

| Output | Contents |
| --- | --- |
| `config.json`, `factor_manifest.csv` | Run settings and example inputs |
| `rank_ic_summary.csv`, `fama_macbeth_summary.csv` | One row per candidate with conventional, HAC, and BHY results |
| `portfolio_summary.csv` | Performance and mean-return tests for each group, baseline, and spread |
| `regression_terms.csv`, `regressions.csv` | Tests for all terms and dated estimates with regression diagnostics |
| `rank_ic.csv`, `daily_returns.csv`, `nav.csv` | Daily diagnostics and portfolio series |
| `schedule.csv`, `rebalances.csv`, `holdings.csv` | Trade dates, signal timestamps, eligibility, constituents, and weights |
| `report.png` | Optional chart for the direct five-day signal or the first selected factor |

Run the tests locally. The last command opts into comparing every factor's Rank IC,
NAV, Q1 holdings, and performance with the saved outputs of notebook 03.

```sh
python3 -m pip install -e '.[test]'
python3 -m pytest -q
MOMENTUM_5DAY_ROOT=../momentum_5day python3 -m pytest -q tests/test_reference.py
```
