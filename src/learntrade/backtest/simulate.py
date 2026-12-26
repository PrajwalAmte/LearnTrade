"""What following a ranking would have earned: hold the top stocks in equal parts, less trading costs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl

from learntrade.markets.costs import compute_trade_cost
from learntrade.markets.schema import MarketPack

_TYPICAL_VOLATILITY = 0.20          # used while a stock has too few prices to measure its own


@dataclass
class Simulation:
    """One value per day the ranking has scores for."""

    daily_returns: np.ndarray       # after costs
    turnover: np.ndarray            # share of the portfolio bought plus share sold
    cost_bps: np.ndarray            # cost in hundredths of a percent of the portfolio


def simulate(signals: pl.DataFrame, bars: pl.DataFrame, pack: MarketPack, top_n: int = 20,
             rebalance_every: int = 1, value: float = 100_000.0) -> Simulation:
    """
    ``signals``: [event_time, instrument_id, signal], higher is better.
    ``rebalance_every``: trade only every so many days and hold in between. Use the forecast's own
    length: trading daily on a 20-day forecast pays costs to change nothing.
    ``value``: money invested; it matters because some charges are a flat amount per trade.
    """
    days = {day: {row["instrument_id"]: row for row in rows.iter_rows(named=True)}
            for (day,), rows in _with_market_facts(bars).group_by("event_time")}
    ranked = signals.sort(["event_time", "signal"], descending=[False, True])
    weights: dict[str, float] = {}
    returns, turnover, cost_bps = [], [], []
    for step, ((day,), scores) in enumerate(ranked.group_by("event_time", maintain_order=True)):
        market = days.get(day, {})
        before = weights
        if step % rebalance_every == 0:
            top = scores["instrument_id"].head(top_n).to_list()
            weights = dict.fromkeys(top, 1.0 / len(top))
        changes = {i: weights.get(i, 0.0) - before.get(i, 0.0) for i in {*before, *weights}}
        cost = sum(_trade_cost(market.get(i), change * value, pack)
                   for i, change in sorted(changes.items()) if abs(change) > 1e-12) / value
        gain = sum(w * market[i]["next_return"] for i, w in weights.items()
                   if i in market and market[i]["next_return"] is not None)
        turnover.append(sum(map(abs, changes.values())))
        cost_bps.append(cost * 10_000)
        returns.append(gain - cost)
        value *= 1.0 + gain - cost
    return Simulation(np.array(returns), np.array(turnover), np.array(cost_bps))


def _with_market_facts(bars: pl.DataFrame) -> pl.DataFrame:
    """Per stock and day: price, the next day's return, and what trading it would have cost."""
    column = "adj_close" if "adj_close" in bars.columns else "close"
    price = pl.col("price")
    return (
        bars.sort(["instrument_id", "event_time"])
        .select("instrument_id", "event_time", pl.col(column).cast(pl.Float64, strict=False).alias("price"),
                pl.col("volume").cast(pl.Float64, strict=False))
        .with_columns(
            (price.shift(-1).over("instrument_id") / price - 1).alias("next_return"),
            (price / price.shift(1).over("instrument_id") - 1)
            .rolling_std(window_size=20, min_samples=5).over("instrument_id")
            .mul(np.sqrt(252)).alias("volatility"),
            pl.col("volume").rolling_mean(window_size=20, min_samples=1)
            .over("instrument_id").alias("daily_volume"))
        .with_columns(pl.selectors.float().fill_nan(None))
    )


def _trade_cost(stock: dict[str, Any] | None, amount: float, pack: MarketPack) -> float:
    """Cost of buying (positive) or selling (negative) ``amount`` of a stock on one day."""
    if stock is None or not stock["price"] or stock["price"] <= 0:
        return 0.0
    volume, volatility = stock["daily_volume"], stock["volatility"]
    return compute_trade_cost(
        "buy" if amount > 0 else "sell", abs(amount) / stock["price"], stock["price"],
        daily_volume=1e9 if volume is None else max(volume, 1.0),
        volatility=_TYPICAL_VOLATILITY if volatility is None else volatility, pack=pack).total
