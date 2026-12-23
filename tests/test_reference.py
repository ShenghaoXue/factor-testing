"""Optional comparison with saved momentum scores and Rank IC series."""

import os
from pathlib import Path

import pandas as pd
import pytest

from factor_testing import calculate_rank_ic, forward_returns, run_backtest
from momentum_example import DIRECT, direct_momentum, load_momentum_project


@pytest.mark.skipif(
    not os.getenv("MOMENTUM_5DAY_ROOT"),
    reason="Set MOMENTUM_5DAY_ROOT to a trusted reference dataset",
)
def test_saved_momentum_reference():
    root = Path(os.environ["MOMENTUM_5DAY_ROOT"]).expanduser()
    prices, panels, manifest, _ = load_momentum_project(root, all_factors=True, include_warmup=True)
    pd.testing.assert_frame_equal(direct_momentum(prices), panels[DIRECT])
    rank = pd.read_csv(
        root / "outputs" / "backtests" / "rankic_timeseries.csv", index_col=0, parse_dates=True
    )
    assert set(manifest.index) == set(rank.columns) == set(panels)
    labels = forward_returns(prices, horizon=10)
    # Compare every candidate without retaining hundreds of portfolio ledgers.
    for name, scores in panels.items():
        observed = calculate_rank_ic(scores, labels)
        pd.testing.assert_series_equal(
            observed.dropna(),
            rank[name].dropna(),
            check_names=False,
            check_freq=False,
            atol=1e-12,
            rtol=0,
        )
    # Verify the same IC through the full backtest, after the lookback period.
    start = panels[DIRECT].first_valid_index()
    run = run_backtest(prices.loc[start:], {DIRECT: panels[DIRECT].loc[start:]})
    pd.testing.assert_series_equal(
        run.rank_ic[DIRECT].dropna(), rank[DIRECT].dropna(), check_freq=False, atol=1e-12, rtol=0
    )
