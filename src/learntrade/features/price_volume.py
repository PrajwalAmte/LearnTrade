"""
The numbers a model sees about each stock on each day.

Price and volume indicators, plus company financials once enough stocks have them. Each is compared
with the other stocks on the same day (``..._cs``), so the model learns "stronger than the others
today" instead of levels that drift with the whole market.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import TYPE_CHECKING

import polars as pl

from learntrade.features.fundamentals import FUNDAMENTAL_FEATURES, attach_fundamentals

if TYPE_CHECKING:
    from learntrade.core.types import InstrumentId
    from learntrade.data.store import PITStore

PRICE_FEATURES = [
    "ret_1d", "ret_5d", "ret_20d", "ret_60d",       # log return over the last n days
    "mom_5d", "mom_20d",                            # the same without the latest day
    "ewma_vol_20d",                                 # yearly volatility, recent days counting more
    "vol_surprise_20d",                             # volume against its recent average
    "amihud_20d",                                   # how far the price moves per share traded
    "high_52w_ratio",                               # price against its highest in a year
]
# Saved with each model. Change them whenever the features change, so older models are retrained.
PRICE_ONLY, WITH_FUNDAMENTALS = "price_volume_v2_cs", "price_fund_v4_cs"

_MIN_STOCKS = 5             # fewer give nothing to compare a stock with
_LOOKBACK = timedelta(days=400)     # enough earlier days for the 52-week high


def price_volume_features(bars: pl.DataFrame) -> pl.DataFrame:
    """``bars`` (instrument_id, event_time, close, volume and, if known, adj_close), sorted, with a
    column for each of PRICE_FEATURES."""
    def back(e: pl.Expr, days: int) -> pl.Expr:
        return e.shift(days).over("instrument_id")

    bars = bars.sort(["instrument_id", "event_time"]).with_columns(
        pl.col(c).cast(pl.Float64, strict=False)
        for c in ("close", "adj_close", "volume") if c in bars.columns)
    close = pl.coalesce("adj_close", "close") if "adj_close" in bars.columns else pl.col("close")
    # At least one share, so a day without trading gives 0 and not minus infinity.
    volume = pl.col("volume").clip(lower_bound=1.0)
    daily = (close / back(close, 1)).log()
    return bars.with_columns(
        *((close / back(close, n)).log().alias(f"ret_{n}d") for n in (1, 5, 20, 60)),
        *((back(close, 1) / back(close, n + 1)).log().alias(f"mom_{n}d") for n in (5, 20)),
        (daily.ewm_std(span=20, adjust=True).over("instrument_id") * math.sqrt(252)).alias("ewma_vol_20d"),
        (volume.log() - volume.ewm_mean(span=20).over("instrument_id").log()).alias("vol_surprise_20d"),
        (daily.abs() / volume).rolling_mean(window_size=20).over("instrument_id").alias("amihud_20d"),
        (close / close.rolling_max(window_size=252).over("instrument_id")).alias("high_52w_ratio"))


def add_cross_sectional(df: pl.DataFrame, cols: list[str], date_col: str | None) -> pl.DataFrame:
    """
    Append ``{col}_cs``: how many standard deviations a stock is from that day's average (at most 5).

    A missing value counts as average, and so does everything on a day with fewer than 5 stocks.
    ``date_col`` None: all rows are the same day.
    """
    exprs = []
    for c in cols:
        mean, std, known = pl.col(c).mean(), pl.col(c).std(), pl.col(c).count()
        if date_col:
            mean, std, known = mean.over(date_col), std.over(date_col), known.over(date_col)
        z = ((pl.col(c) - mean) / (std + 1e-8)).clip(-5.0, 5.0)
        exprs.append(pl.when(known >= _MIN_STOCKS).then(z).otherwise(0.0)
                     .fill_nan(0.0).fill_null(0.0).alias(f"{c}_cs"))
    return df.with_columns(exprs)


@dataclass(frozen=True)
class FeatureSet:
    fundamentals: bool = False          # include company financials

    @property
    def id(self) -> str:
        return WITH_FUNDAMENTALS if self.fundamentals else PRICE_ONLY

    @property
    def raw(self) -> list[str]:
        """The plain indicators, before stocks are compared with each other."""
        return PRICE_FEATURES + (FUNDAMENTAL_FEATURES if self.fundamentals else [])

    @property
    def columns(self) -> list[str]:
        """What the models learn from: the compared indicators, and each stock's own volatility,
        which sets the width of its forecast range."""
        return ([f"{c}_cs" for c in PRICE_FEATURES] + ["ewma_vol_20d"]
                + ([f"{c}_cs" for c in FUNDAMENTAL_FEATURES] if self.fundamentals else []))

    def latest(self, instruments: list[InstrumentId], as_of: datetime, store: PITStore) -> pl.DataFrame:
        """One row per stock, from its newest prices known at ``as_of``."""
        bars = store.query_bars(instruments, as_of=as_of, since=as_of - _LOOKBACK)
        if bars.is_empty():
            return pl.DataFrame()
        rows = (price_volume_features(bars).group_by("instrument_id").last()
                .with_columns(pl.lit(as_of).alias("event_time")))
        return self._complete(rows, as_of, store, None)

    def history(self, instruments: list[InstrumentId], since: datetime, until: datetime,
                store: PITStore) -> pl.DataFrame:
        """One row per stock and day."""
        bars = store.query_bars(instruments, as_of=until, since=since - _LOOKBACK)
        if bars.is_empty():
            return pl.DataFrame()
        rows = (price_volume_features(bars).filter(pl.col("event_time").is_between(since, until))
                .drop_nulls(["ret_1d", "ret_5d", "ret_20d"]))
        return self._complete(rows, until, store, "event_time")

    def _complete(self, rows: pl.DataFrame, as_of: datetime, store: PITStore,
                  date_col: str | None) -> pl.DataFrame:
        if self.fundamentals:
            rows = attach_fundamentals(rows, store.query_fundamentals(as_of, None), "event_time",
                                       splits=store.query_splits())
        compared = add_cross_sectional(rows, self.raw, date_col)
        return compared.select("instrument_id", "event_time", *self.raw, *(f"{c}_cs" for c in self.raw))


def default_feature_set(store: PITStore, market: str) -> FeatureSet:
    """With company financials once at least 5 of THIS market's stocks have them. One market's
    financials must not change another's features: that would make its model useless."""
    return FeatureSet(fundamentals=store.count_fundamental_stocks(market) >= _MIN_STOCKS)
