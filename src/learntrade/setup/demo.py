"""
Made-up data to try LearnTrade with: 50 invented companies with prices, financials, headlines, analyst
numbers and a sample portfolio. Everything is marked "demo" and nothing refers to a real company.
"""

from __future__ import annotations

import json
import math
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from learntrade.core.types import InstrumentId, Observation
from learntrade.data.analyst import DEMO_BROKERS
from learntrade.data.news import NewsStore
from learntrade.data.store import PITStore
from learntrade.data.universe import save_list
from learntrade.portfolio.book import save_holdings
from learntrade.portfolio.resolve import Holding
from learntrade.stocks import CONSENSUS_CACHE

# sector: (label, daily drift, daily volatility, last words of its company names); ten companies each
_SECTORS = {
    "tech": ("Technology", 0.0003, 0.022, ["Systems", "Software", "Networks", "Devices", "Labs"]),
    "finance": ("Financials", 0.0002, 0.018, ["Bank", "Capital", "Insurance", "Credit", "Trust"]),
    "health": ("Healthcare", 0.00025, 0.020, ["Health", "Pharma", "Medical", "Biotech", "Care"]),
    "energy": ("Energy", 0.0001, 0.025, ["Energy", "Power", "Oil & Gas", "Solar", "Utilities"]),
    "consumer": ("Consumer", 0.00015, 0.016, ["Foods", "Retail", "Brands", "Beverages", "Home"]),
}
_FIRST_WORDS = ["Alder", "Bright", "Cinder", "Dover", "Elm", "Fable", "Garnet", "Harbor", "Iris", "Juniper",
                "Kestrel", "Lumen", "Maple", "Nova", "Opal", "Pine", "Quartz", "Raven", "Sable", "Tidal",
                "Umber", "Vale", "Willow", "Xenon", "Yarrow", "Zephyr", "Amber", "Birch", "Coral", "Dune",
                "Ember", "Fjord", "Glen", "Hazel", "Indigo", "Jade", "Kelp", "Lark", "Mesa", "Nimbus",
                "Onyx", "Prism", "Quill", "Reef", "Slate", "Thistle", "Ursa", "Vireo", "Wren", "Yew"]
SYMBOLS = [f"SYM{i:02d}" for i in range(50)]
SECTOR = {s: list(_SECTORS)[i // 10] for i, s in enumerate(SYMBOLS)}
NAMES = {s: f"{_FIRST_WORDS[i]} {_SECTORS[SECTOR[s]][3][i % 5]} Ltd" for i, s in enumerate(SYMBOLS)}

# symbol: (quantity, price paid as a share of today's)
_PORTFOLIO = {"SYM03": (220, .62), "SYM12": (480, 1.30), "SYM25": (150, .85), "SYM31": (300, 1.05),
              "SYM44": (260, .74), "SYM07": (90, 1.55), "SYM18": (120, .95), "SYM36": (200, 1.20)}
_FEATURED = [*_PORTFOLIO, "SYM01", "SYM15", "SYM27", "SYM40"]       # these have news and analysts


def generate_demo_data(store: PITStore, mic: str = "XNYS", n_days: int = 252, seed: int = 42) -> int:
    """Daily prices for the 50 companies, and a stock list with all of them. Returns how many prices."""
    rng = np.random.default_rng(seed)
    # 5 trading days per 7 calendar days, so the history ends about today and not in the future.
    start = datetime.now(tz=UTC) - timedelta(days=int(n_days * 7 / 5) + 2)
    n, sectors = len(SYMBOLS), [SECTOR[s] for s in SYMBOLS]
    # Shares move together: 0.5 within a sector and 0.1 across sectors.
    together = np.array([[1.0 if i == j else 0.5 if sectors[i] == sectors[j] else 0.1
                          for j in range(n)] for i in range(n)])
    mix = np.linalg.cholesky(together + 1e-9 * np.eye(n))
    prices = rng.uniform(20.0, 200.0, n)

    bars: list[Observation] = []
    day = start
    while len(bars) < n_days * n:
        if day.weekday() < 5:
            shocks = mix @ rng.standard_normal(n)
            for i, symbol in enumerate(SYMBOLS):
                _label, drift, volatility, _names = _SECTORS[sectors[i]]
                prices[i] *= math.exp(drift + volatility * shocks[i])
                price = prices[i]
                volume = float(rng.lognormal(mean=12.5, sigma=0.5))
                high = price * (1 + abs(rng.normal(0, 0.004)))
                low = price * (1 - abs(rng.normal(0, 0.004)))
                bars.append(_observation(f"{mic}:{symbol}", "bar", day, {
                    "open": round(price * rng.uniform(0.998, 1.002), 4), "high": round(high, 4),
                    "low": round(low, 4), "close": round(price, 4), "adj_close": round(price, 4),
                    "volume": round(volume), "demo": True}))
        day += timedelta(days=1)
    added = store.ingest(bars)
    save_list(store, mic, SYMBOLS, at=start)
    return added


def generate_demo_extras(store: PITStore, data_dir: Path, mic: str = "XNYS") -> None:
    """Names, four years of financials, headlines, analyst numbers and a sample portfolio, so that every
    page has something to show. Call it after ``generate_demo_data`` and before training."""
    rng, now = np.random.default_rng(2024), datetime.now(tz=UTC)
    bars = store.query_bars([InstrumentId(f"{mic}:{s}") for s in SYMBOLS], as_of=now,
                            since=now - timedelta(days=20))
    price = {r["instrument_id"].split(":")[1]: float(r["close"])
             for r in bars.sort("event_time").iter_rows(named=True)}        # the last one stays

    facts: list[Observation] = []
    for symbol in SYMBOLS:
        facts.append(_observation(f"{mic}:{symbol}", "other", now, {
            "instrument_type": "EQUITY", "name": NAMES[symbol]}, version="instrument_meta"))
        facts += _statements(rng, f"{mic}:{symbol}", price[symbol], now)
    store.ingest(facts)

    with NewsStore(data_dir) as news:
        news.add(article for k, symbol in enumerate(_FEATURED)
                 for article in _headlines(k, symbol, mic, price[symbol], now))
    (Path(data_dir) / CONSENSUS_CACHE).write_text(json.dumps(
        {symbol: _consensus(rng, price[symbol]) for symbol in _FEATURED}))

    def held(symbol: str, name: str, quantity: float, paid: float, kind: str, asset_class: str,
             sector: str | None = None) -> Holding:
        return Holding(name=name, quantity=quantity, avg_price=round(price[symbol] * paid, 2),
                       id=f"{mic}:{symbol}", kind=kind, asset_class=asset_class, sector=sector)

    save_holdings(Path(data_dir), [
        *(held(s, NAMES[s], quantity, paid, "stock", "Stocks", _SECTORS[SECTOR[s]][0])
          for s, (quantity, paid) in _PORTFOLIO.items()),
        held("SYM47", "Sample Gold ETF", 400, 0.9, "etf", "Gold"),
        held("SYM48", "Sample Index Fund", 350, 1.1, "etf", "Equity funds"),
    ], "sample portfolio (demo)")


def _observation(iid: str, kind: Any, at: datetime, payload: dict[str, Any], version: str = "1",
                 known: datetime | None = None) -> Observation:
    return Observation(instrument_id=InstrumentId(iid), source_id="demo", kind=kind, event_time=at,
                       available_at=known or at, payload=payload, source_version=version)


def _statements(rng: np.random.Generator, iid: str, price: float, now: datetime) -> list[Observation]:
    """Four yearly statements, newest first, that fit the price."""
    pe, shares = rng.uniform(9, 38), rng.uniform(1e8, 9e8)
    roe, margin, growth = rng.uniform(0.05, 0.30), rng.uniform(0.04, 0.24), rng.uniform(-0.05, 0.30)
    out = []
    for years_ago in range(4):
        end = now - timedelta(days=60 + 365 * years_ago)
        profit = price / pe * shares * (1 + growth) ** (-years_ago)
        equity = profit / roe
        out.append(_observation(iid, "fundamental", end, {
            "period": "annual", "net_income": profit, "revenue": profit / margin,
            "gross_profit": profit / margin * rng.uniform(.25, .65), "eps": profit / shares,
            "equity": equity, "shares": shares, "assets": equity * rng.uniform(1.5, 4),
            "debt": equity * rng.uniform(0, 1.2), "cfo": profit * rng.uniform(.8, 1.4),
        }, version="annual", known=end + timedelta(days=60)))
    return out


def _headlines(k: int, symbol: str, mic: str, price: float, now: datetime) -> list[Observation]:
    company = NAMES[symbol].removesuffix(" Ltd")
    titles = [f"{company}: {DEMO_BROKERS[k % 4]} maintains Buy, target price {round(price * 1.14, 2)}",
              f"{DEMO_BROKERS[(k + 1) % 4]} cuts {company} to Hold, lowers target to "
              f"{round(price * 1.02, 2)}",
              f"{company} reports steady quarter as margins hold",
              f"{company} announces new product line for next year"]
    return [_observation(f"{mic}:{symbol}", "news", now - timedelta(days=2, hours=7 * j + k), {
        "title": title, "url": f"https://example.invalid/demo/{symbol}/{j}"})
        for j, title in enumerate(titles)]


def _consensus(rng: np.random.Generator, price: float) -> dict[str, Any]:
    buy, hold, sell = int(rng.integers(5, 20)), int(rng.integers(3, 12)), int(rng.integers(0, 5))
    target = price * rng.uniform(.93, 1.22)
    return {"at": time.time() + 86400 * 365, "data": {          # dated ahead, so it is never looked up
        "analysts": buy + hold + sell, "buy": buy, "hold": hold, "sell": sell, "key": "buy",
        "target_mean": round(target, 2), "target_low": round(price * .78, 2),
        "target_high": round(price * 1.45, 2), "price": round(price, 2),
        "upside": round(target / price - 1, 4), "source": "analyst consensus"}}
