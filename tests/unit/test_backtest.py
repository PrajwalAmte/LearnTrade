"""What following a ranking would have earned, after costs."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from learntrade.backtest.simulate import simulate
from learntrade.markets.costs import compute_trade_cost
from learntrade.markets.loader import get_pack

START = datetime(2024, 1, 2, tzinfo=UTC)


def random_market(stocks: int = 5, days: int = 60) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Random walks, and noisy signals that know a little about each day's return."""
    rng = np.random.default_rng(42)
    bars, signals, prices = [], [], dict.fromkeys((f"XNYS:SYM{i:02d}" for i in range(stocks)), 100.0)
    for d in range(days):
        for iid in prices:
            ret = rng.normal(0.0003, 0.012)
            prices[iid] *= 1 + ret
            same = {"instrument_id": iid, "event_time": START + timedelta(days=d)}
            bars.append({**same, "close": prices[iid], "volume": float(rng.integers(50_000, 500_000))})
            signals.append({**same, "signal": rng.normal(ret, 0.01)})
    return pl.DataFrame(bars), pl.DataFrame(signals)


def _hand_made(closes: dict[str, list[float]], scores: dict[str, list[float]]) -> tuple:
    def rows(values: dict[str, list[float]], name: str) -> pl.DataFrame:
        return pl.DataFrame([{"instrument_id": i, "event_time": START + timedelta(days=d), name: v}
                             for i, series in values.items() for d, v in enumerate(series)])
    return rows(scores, "signal"), rows(closes, "close").with_columns(volume=pl.lit(1e9))


def test_one_result_per_day_and_costs_are_never_negative():
    bars, signals = random_market()
    r = simulate(signals, bars, get_pack("XNYS"))
    assert len(r.daily_returns) == len(r.turnover) == len(r.cost_bps) == 60
    assert (r.cost_bps >= 0).all() and r.cost_bps.sum() > 0


def test_it_holds_the_best_stock_and_earns_the_next_day_not_the_same_one():
    signals, bars = _hand_made({"XNYS:A": [100, 110, 110], "XNYS:B": [100, 100, 150]},
                               {"XNYS:A": [2, 1, 1], "XNYS:B": [1, 2, 2]})
    r = simulate(signals, bars, get_pack("XNYS"), top_n=1)
    before_costs = r.daily_returns + r.cost_bps / 10_000
    assert before_costs == pytest.approx([0.10, 0.50, 0.0])     # A, then B; the last day has no next one
    assert r.turnover == pytest.approx([1.0, 2.0, 0.0])         # buy A; sell A and buy B; hold


def test_the_first_purchase_costs_what_the_market_charges():
    signals, bars = _hand_made({"XNSE:A": [100, 100]}, {"XNSE:A": [1, 1]})
    pack = get_pack("XNSE")
    r = simulate(signals, bars, pack, top_n=1, value=50_000)
    fee = compute_trade_cost("buy", 500, 100, pack, daily_volume=1e9, volatility=0.20).total
    assert r.cost_bps[0] == pytest.approx(fee / 50_000 * 10_000)
    assert r.cost_bps[1] == 0


def test_trading_only_every_20_days_cuts_turnover_and_cost():
    bars, signals = random_market(stocks=10, days=120)
    pack = get_pack("XNYS")
    daily = simulate(signals, bars, pack, top_n=5, rebalance_every=1)
    monthly = simulate(signals, bars, pack, top_n=5, rebalance_every=20)
    assert monthly.turnover.sum() < 0.5 * daily.turnover.sum()
    assert monthly.cost_bps.sum() < 0.5 * daily.cost_bps.sum()
