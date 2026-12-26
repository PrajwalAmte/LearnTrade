"""
How to test a ranking honestly.

``PurgedWalkForwardCV`` cuts history into periods where the model is always tested on days after the
ones it learned from. The other functions measure how well its order matched what happened, as the
"rank IC": the rank correlation between scores and later returns on one day (0 = chance, 1 = perfect).
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import polars as pl
from scipy.stats import spearmanr

_MIN_STOCKS = 5         # fewer than this on a day says nothing about an order


def rank_ic(scores: np.ndarray, returns: np.ndarray) -> float:
    """Rank correlation between scores and later returns; NaN with fewer than 5 stocks."""
    known = ~(np.isnan(scores) | np.isnan(returns))
    if known.sum() < _MIN_STOCKS:
        return float("nan")
    return float(spearmanr(scores[known], returns[known])[0])


def rank_ic_by_date(dates: np.ndarray, scores: np.ndarray, returns: np.ndarray) -> np.ndarray:
    """
    One rank IC per day.

    Pooling all days into one correlation would mix skill at picking stocks with whether the whole
    market rose, and make a year of days look like far more evidence than it is.
    """
    order = np.argsort(dates, kind="stable")
    _, first = np.unique(dates[order], return_index=True)
    daily = [rank_ic(s, r) for s, r in zip(np.split(scores[order], first[1:]),
                                           np.split(returns[order], first[1:]), strict=True)]
    return np.array([ic for ic in daily if not np.isnan(ic)])


def t_stat(daily_ic: np.ndarray, horizon_days: int = 1) -> float:
    """
    How many standard errors the average daily IC is above zero; 2 or more is unlikely to be luck.

    A 20-day forecast made today shares 19 of its 20 days with yesterday's, so consecutive days are
    not separate pieces of evidence. Dividing the number of days by the horizon corrects for that.
    """
    n = len(daily_ic) / max(horizon_days, 1)
    std = float(np.std(daily_ic, ddof=1)) if len(daily_ic) > 1 else 0.0
    return float(np.mean(daily_ic) / (std / np.sqrt(n))) if n >= 2 and std > 1e-12 else float("nan")


def confidence_range(daily: np.ndarray, min_block: int = 1, ci: float = 0.95,
                     n_bootstrap: int = 1000) -> tuple[float, float]:
    """95% range for the average, by resampling runs of consecutive days (at least ``min_block`` long,
    because neighbouring days resemble each other)."""
    n = len(daily)
    if n < 4:
        return float(np.mean(daily)), float(np.mean(daily))
    block = min(n, max(min_block, int(np.sqrt(n))))
    rng = np.random.default_rng(42)
    means = [float(np.mean(np.concatenate(
        [daily[s:s + block] for s in rng.integers(0, n - block + 1, size=n // block)])))
        for _ in range(n_bootstrap)]
    tail = 100 * (1 - ci) / 2
    return float(np.percentile(means, tail)), float(np.percentile(means, 100 - tail))


def return_stats(daily_returns: np.ndarray) -> dict[str, float]:
    """Yearly Sharpe ratio and deepest fall from daily returns."""
    r = daily_returns[~np.isnan(daily_returns)]
    if len(r) < 10:
        return {"sharpe": float("nan"), "max_drawdown": float("nan")}
    std, value = float(np.std(r, ddof=1)), np.cumprod(1 + r)
    return {"sharpe": float(np.mean(r) / std * np.sqrt(252)) if std > 0 else float("nan"),
            "max_drawdown": float(np.min(value / np.maximum.accumulate(value) - 1))}


@dataclass(frozen=True)
class Fold:
    fold_id: int
    train_indices: np.ndarray
    test_indices: np.ndarray


class PurgedWalkForwardCV:
    """
    ``n_splits`` test periods, each tested by a model that learned only from earlier days.

    Days just before a test period are left out of training: those whose outcome window reaches into
    it, and at least ``embargo_bars`` (López de Prado, 2018, chapter 7). A period with fewer than
    ``min_train_bars`` days to learn from is skipped.
    """

    def __init__(self, n_splits: int = 5, embargo_bars: int = 20, min_train_bars: int = 252) -> None:
        self.n_splits, self.embargo_bars = n_splits, embargo_bars
        self.min_train_bars = min_train_bars

    def split(self, dates: pl.Series, horizon_bars: int = 20) -> Iterator[Fold]:
        """``dates``: the day of each row. Yields row numbers to learn from and to test on."""
        days, day_of_row = np.unique(dates.to_numpy(), return_inverse=True)
        n = len(days)
        size = max(n // (self.n_splits + 1), 21)
        for fold_id in range(self.n_splits):
            test_from = n - (self.n_splits - fold_id) * size
            train_until = test_from - max(horizon_bars + 1, self.embargo_bars)
            if train_until < max(self.min_train_bars, 1):
                continue
            yield Fold(fold_id, np.flatnonzero(day_of_row < train_until),
                       np.flatnonzero((day_of_row >= test_from) & (day_of_row < test_from + size)))
