"""Testing a ranking honestly: how well its order did, how sure we can be, and no peeking ahead."""

from __future__ import annotations

import datetime as _dt
from datetime import datetime

import numpy as np
import polars as pl
import pytest

from learntrade.quant.validation import (
    PurgedWalkForwardCV,
    confidence_range,
    rank_ic,
    rank_ic_by_date,
    return_stats,
    t_stat,
)

UTC = _dt.UTC


def test_ic_perfect_rank_correlation():
    x = np.arange(10, dtype=float)
    assert abs(rank_ic(x, x) - 1.0) < 1e-9


def test_ic_perfect_negative_correlation():
    x = np.arange(10, dtype=float)
    y = -x
    assert abs(rank_ic(x, y) + 1.0) < 1e-9


def test_ic_uncorrelated_near_zero():
    rng = np.random.default_rng(1)
    x = rng.normal(size=500)
    y = rng.normal(size=500)
    ic = rank_ic(x, y)
    assert abs(ic) < 0.15


def test_ic_too_few_samples_returns_nan():
    x = np.array([1.0, 2.0, 3.0])
    assert np.isnan(rank_ic(x, x[::-1]))


def test_ic_tstat_positive_series():
    assert np.isnan(t_stat(np.ones(20) * 0.08))       # no spread at all says nothing
    ic_arr = np.ones(20) * 0.05 + np.random.default_rng(2).normal(0, 0.02, 20)
    t = t_stat(ic_arr)
    assert not np.isnan(t)
    assert t > 0  # positive IC series → positive t


def test_block_bootstrap_ci_symmetry():
    # For a constant series, CI should be degenerate
    arr = np.ones(50) * 0.05
    lo, hi = confidence_range(arr)
    assert abs(lo - 0.05) < 1e-9
    assert abs(hi - 0.05) < 1e-9


def test_block_bootstrap_ci_ordering():
    rng = np.random.default_rng(42)
    arr = rng.normal(0.04, 0.03, 100)
    lo, hi = confidence_range(arr, ci=0.95, n_bootstrap=200)
    assert lo < hi
    assert lo < float(np.mean(arr)) < hi


def test_portfolio_metrics_all_zero_returns():
    r = np.zeros(252)
    m = return_stats(r)
    assert np.isnan(m["sharpe"])
    assert m["max_drawdown"] == pytest.approx(0.0, abs=1e-6)


def test_portfolio_metrics_monotone_growth():
    m = return_stats(np.tile([0.001, 0.002], 126))
    assert m["sharpe"] > 0
    assert m["max_drawdown"] == pytest.approx(0.0, abs=1e-4)


def test_portfolio_metrics_negative_returns():
    m = return_stats(np.array([0.10, -0.50, *[0.01, 0.0] * 5]))
    assert m["max_drawdown"] == pytest.approx(-0.5)
    assert return_stats(np.tile([-0.001, -0.002], 126))["sharpe"] < 0


def test_rank_ic_is_measured_day_by_day():
    """A day on which everything rose must not look like skill."""
    days = np.repeat(np.array(["2024-01-01", "2024-01-02"], dtype="datetime64[D]"), 6)
    scores = np.array([1, 2, 3, 4, 5, 6, 11, 12, 13, 14, 15, 16], dtype=float)
    returns = np.array([6, 5, 4, 3, 2, 1, 16, 15, 14, 13, 12, 11], dtype=float)
    assert rank_ic(scores, returns) > 0                 # pooled: looks good
    assert rank_ic_by_date(days, scores, returns) == pytest.approx([-1.0, -1.0])      # wrong every day


def _make_dates_series(n: int) -> pl.Series:
    base = datetime(2020, 1, 1, tzinfo=UTC)
    return pl.Series([base + _dt.timedelta(days=i) for i in range(n)])


def test_walk_forward_yields_folds():
    dates = _make_dates_series(600)
    # Duplicate each date 5 times (simulating 5 instruments per day)
    dates = pl.concat([dates] * 5)
    cv = PurgedWalkForwardCV(n_splits=3, embargo_bars=5, min_train_bars=50)
    folds = list(cv.split(dates, horizon_bars=10))
    assert len(folds) >= 1


def test_walk_forward_no_overlap():
    """Train and test indices must not overlap."""
    dates = _make_dates_series(600)
    dates = pl.concat([dates] * 3)
    cv = PurgedWalkForwardCV(n_splits=3, embargo_bars=20, min_train_bars=50)
    for fold in cv.split(dates, horizon_bars=20):
        overlap = set(fold.train_indices) & set(fold.test_indices)
        assert len(overlap) == 0, f"Fold {fold.fold_id} has overlapping indices"


def test_walk_forward_test_after_train():
    """Max train date must be strictly before min test date."""
    dates = _make_dates_series(600)
    dates = pl.concat([dates] * 2)
    all_dates_list = dates.to_list()
    cv = PurgedWalkForwardCV(n_splits=3, embargo_bars=20, min_train_bars=50)
    for fold in cv.split(dates, horizon_bars=20):
        max_train = str(max(all_dates_list[i] for i in fold.train_indices))
        min_test = str(min(all_dates_list[i] for i in fold.test_indices))
        assert max_train < min_test, f"Fold {fold.fold_id}: train bleeds into test"
