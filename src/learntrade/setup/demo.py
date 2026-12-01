"""
Demo data generator — creates synthetic OHLCV data for 50 instruments.

The demo is watermarked "demo" in source_id and is never confused with real data.
Instruments follow correlated GBM paths with realistic sector structure.
Used by: `learntrade serve` on first launch (shows ideas before data pull finishes).
"""

from __future__ import annotations

import logging
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from learntrade.core.types import InstrumentId, Observation
from learntrade.data.store.pit import PITStore
from learntrade.data.universe import UniverseManager

logger = logging.getLogger(__name__)

UTC = timezone.utc

# 5 synthetic sectors × 10 instruments each
_SECTORS = {
    "tech":     [f"SYM{i:02d}" for i in range(10)],
    "finance":  [f"SYM{i:02d}" for i in range(10, 20)],
    "health":   [f"SYM{i:02d}" for i in range(20, 30)],
    "energy":   [f"SYM{i:02d}" for i in range(30, 40)],
    "consumer": [f"SYM{i:02d}" for i in range(40, 50)],
}

_SECTOR_DRIFT = {"tech": 0.0003, "finance": 0.0002, "health": 0.00025,
                 "energy": 0.0001, "consumer": 0.00015}

_SECTOR_VOL = {"tech": 0.022, "finance": 0.018, "health": 0.020,
               "energy": 0.025, "consumer": 0.016}


def generate_demo_data(
    store: PITStore,
    mic: str = "XNYS",
    n_days: int = 252,
    start_date: datetime | None = None,
    seed: int = 42,
) -> int:
    """
    Generate synthetic OHLCV data and register instruments in the PIT store.

    Returns the number of observations ingested.
    """
    rng = np.random.default_rng(seed)
    # 5 trading days per 7 calendar days, so the history ends ~today (not in the future).
    start = start_date or (datetime.now(tz=UTC) - timedelta(days=int(n_days * 7 / 5) + 2))

    all_symbols: list[str] = [sym for syms in _SECTORS.values() for sym in syms]
    n = len(all_symbols)

    # Build correlated price paths (sector correlation = 0.5, cross-sector = 0.1)
    corr_matrix = _build_correlation_matrix()
    chol = np.linalg.cholesky(corr_matrix + 1e-9 * np.eye(n))

    # Starting prices: uniform $20–$200
    prices = rng.uniform(20.0, 200.0, n)

    obs_list: list[Observation] = []
    trading_day = 0
    current_date = start

    while trading_day < n_days:
        # Skip weekends
        if current_date.weekday() >= 5:
            current_date += timedelta(days=1)
            continue

        # Correlated daily shocks
        z = rng.standard_normal(n)
        correlated_z = chol @ z

        for i, symbol in enumerate(all_symbols):
            sector = _symbol_sector(symbol)
            drift = _SECTOR_DRIFT[sector]
            vol = _SECTOR_VOL[sector]

            ret = drift + vol * correlated_z[i]
            prices[i] *= math.exp(ret)
            price = prices[i]

            volume = float(rng.lognormal(mean=12.5, sigma=0.5))
            high = price * (1 + abs(rng.normal(0, 0.004)))
            low = price * (1 - abs(rng.normal(0, 0.004)))

            obs_list.append(Observation(
                instrument_id=InstrumentId(f"{mic}:{symbol}"),
                source_id="demo",
                kind="bar",
                event_time=current_date,
                available_at=current_date,
                payload={
                    "open": round(price * rng.uniform(0.998, 1.002), 4),
                    "high": round(high, 4),
                    "low": round(low, 4),
                    "close": round(price, 4),
                    "adj_close": round(price, 4),
                    "volume": round(volume),
                    "demo": True,  # watermark
                },
                pit_level="none",
            ))

        trading_day += 1
        current_date += timedelta(days=1)

    total = store.ingest(obs_list)

    # Register universe
    mgr = UniverseManager(store)
    mgr.import_explicit_list(mic, all_symbols, available_at=start)

    logger.info("Demo data: %d observations for %d instruments (%d trading days)",
                total, n, n_days)
    return total


def _symbol_sector(symbol: str) -> str:
    for sector, symbols in _SECTORS.items():
        if symbol in symbols:
            return sector
    return "consumer"


def _build_correlation_matrix() -> np.ndarray:
    all_symbols = [sym for syms in _SECTORS.values() for sym in syms]
    n = len(all_symbols)
    corr = np.eye(n)
    sector_of = {sym: _symbol_sector(sym) for sym in all_symbols}

    for i in range(n):
        for j in range(i + 1, n):
            if sector_of[all_symbols[i]] == sector_of[all_symbols[j]]:
                corr[i, j] = corr[j, i] = 0.5   # same sector
            else:
                corr[i, j] = corr[j, i] = 0.1   # cross-sector

    return corr


# ── Everything else a rich demo needs: names, financials, headlines, analysts, a sample portfolio ──

_NAME_FIRST = ["Alder", "Bright", "Cinder", "Dover", "Elm", "Fable", "Garnet", "Harbor", "Iris", "Juniper",
               "Kestrel", "Lumen", "Maple", "Nova", "Opal", "Pine", "Quartz", "Raven", "Sable", "Tidal",
               "Umber", "Vale", "Willow", "Xenon", "Yarrow", "Zephyr", "Amber", "Birch", "Coral", "Dune",
               "Ember", "Fjord", "Glen", "Hazel", "Indigo", "Jade", "Kelp", "Lark", "Mesa", "Nimbus",
               "Onyx", "Prism", "Quill", "Reef", "Slate", "Thistle", "Ursa", "Vireo", "Wren", "Yew"]
_NAME_KIND = {"tech": ["Systems", "Software", "Networks", "Devices", "Labs"],
              "finance": ["Bank", "Capital", "Insurance", "Credit", "Trust"],
              "health": ["Health", "Pharma", "Medical", "Biotech", "Care"],
              "energy": ["Energy", "Power", "Oil & Gas", "Solar", "Utilities"],
              "consumer": ["Foods", "Retail", "Brands", "Beverages", "Home"]}
_SECTOR_LABEL = {"tech": "Technology", "finance": "Financials", "health": "Healthcare",
                 "energy": "Energy", "consumer": "Consumer"}
_DEMO_BROKERS = ["Halden Securities", "Corvale Capital", "Northgate Research", "Ember Street Partners"]


def demo_company_names() -> dict[str, tuple[str, str]]:
    """symbol -> (fictional company name, sector)."""
    out, i = {}, 0
    for sector, syms in _SECTORS.items():
        for j, sym in enumerate(syms):
            out[sym] = (f"{_NAME_FIRST[i]} {_NAME_KIND[sector][j % 5]} Ltd", sector)
            i += 1
    return out


def generate_demo_extras(store: PITStore, data_dir: Path, mic: str = "XNYS") -> None:
    """
    Fill the demo workspace so EVERY feature has something to show: company names, four years of
    financial statements, headlines (some are broker calls from fictional firms), analyst
    consensus and a sample portfolio. Everything is invented; nothing refers to a real company.
    Call after ``generate_demo_data`` and before training (the model then uses the financials).
    """
    import json
    import time

    from learntrade.data.corpus.store import CorpusStore
    from learntrade.portfolio.book import save_holdings
    from learntrade.portfolio.resolve import Holding

    rng = np.random.default_rng(2024)
    now = datetime.now(tz=UTC)
    names = demo_company_names()
    bars = store.query_bars([InstrumentId(f"{mic}:{s}") for s in names], as_of=now, since=now - timedelta(days=20))
    last: dict[str, float] = {}
    for r in bars.sort("event_time").iter_rows(named=True):
        last[r["instrument_id"].split(":")[1]] = float(r["close"])

    obs: list[Observation] = []
    for sym, (name, _sector) in names.items():
        iid = InstrumentId(f"{mic}:{sym}")
        obs.append(Observation(instrument_id=iid, source_id="demo", kind="other", event_time=now, available_at=now,
                               source_version="instrument_meta", pit_level="none",
                               payload={"instrument_type": "EQUITY", "name": name}))
        price = last.get(sym, 100.0)
        pe, shares = rng.uniform(9, 38), rng.uniform(1e8, 9e8)
        roe, margin, growth = rng.uniform(0.05, 0.30), rng.uniform(0.04, 0.24), rng.uniform(-0.05, 0.30)
        for k in range(4):                                   # four annual statements, newest first
            end = now - timedelta(days=60 + 365 * k)
            ni = price / pe * shares * (1 + growth) ** (-k)
            equity = ni / roe
            obs.append(Observation(
                instrument_id=iid, source_id="demo", kind="fundamental", event_time=end,
                available_at=end + timedelta(days=60), source_version="annual", pit_level="partial",
                payload={"period": "annual", "net_income": ni, "revenue": ni / margin,
                         "gross_profit": ni / margin * rng.uniform(.25, .65), "eps": ni / shares,
                         "equity": equity, "shares": shares, "assets": equity * rng.uniform(1.5, 4),
                         "debt": equity * rng.uniform(0, 1.2), "cfo": ni * rng.uniform(.8, 1.4)}))
    store.ingest(obs)

    sample = ["SYM03", "SYM12", "SYM25", "SYM31", "SYM44", "SYM07", "SYM18", "SYM36"]
    featured = sample + ["SYM01", "SYM15", "SYM27", "SYM40"]
    corpus = CorpusStore(Path(data_dir) / "corpus.duckdb")
    for k, sym in enumerate(featured):
        base_name = names[sym][0].removesuffix(" Ltd")
        price = last.get(sym, 100.0)
        rows = [f"{base_name}: {_DEMO_BROKERS[k % 4]} maintains Buy, target price {round(price * 1.14, 2)}",
                f"{_DEMO_BROKERS[(k + 1) % 4]} cuts {base_name} to Hold, lowers target to {round(price * 1.02, 2)}",
                f"{base_name} reports steady quarter as margins hold",
                f"{base_name} announces new product line for next year"]
        for j, title in enumerate(rows):
            corpus.ingest_document(
                text=f"{title}\nhttps://example.invalid/demo/{sym}/{j}", instrument_ids=[f"{mic}:{sym}"],
                available_at=(now - timedelta(days=2, hours=7 * j + k)).replace(tzinfo=None), source_id="demo",
                doc_type="news", title=title, metadata={"url": f"https://example.invalid/demo/{sym}/{j}"},
                pit_level="partial")
    corpus.close()

    cache = {}
    for sym in featured:
        p = last.get(sym, 100.0)
        buy, hold, sell = int(rng.integers(5, 20)), int(rng.integers(3, 12)), int(rng.integers(0, 5))
        mean = p * rng.uniform(.93, 1.22)
        cache[sym] = {"at": time.time() + 86400 * 365, "data": {
            "analysts": buy + hold + sell, "buy": buy, "hold": hold, "sell": sell, "key": "buy",
            "target_mean": round(mean, 2), "target_low": round(p * .78, 2), "target_high": round(p * 1.45, 2),
            "price": round(p, 2), "upside": round(mean / p - 1, 4), "source": "analyst consensus"}}
    (Path(data_dir) / "analyst_cache.json").write_text(json.dumps(cache))

    # A sample portfolio so the portfolio page works straight away (replace it with your own file)
    picks = [("SYM03", 220, .62), ("SYM12", 480, 1.30), ("SYM25", 150, .85), ("SYM31", 300, 1.05),
             ("SYM44", 260, .74), ("SYM07", 90, 1.55), ("SYM18", 120, .95), ("SYM36", 200, 1.20)]
    hs = [Holding(name=names[s][0], quantity=q, avg_price=round(last[s] * c, 2), id=f"{mic}:{s}", kind="stock",
                  asset_class="Stocks", sector=_SECTOR_LABEL[names[s][1]]) for s, q, c in picks if s in last]
    if "SYM47" in last:
        hs.append(Holding(name="Sample Gold ETF", quantity=400, avg_price=round(last["SYM47"] * 0.9, 2),
                          id=f"{mic}:SYM47", kind="etf", asset_class="Gold"))
    if "SYM48" in last:
        hs.append(Holding(name="Sample Index Fund", quantity=350, avg_price=round(last["SYM48"] * 1.1, 2),
                          id=f"{mic}:SYM48", kind="etf", asset_class="Equity funds"))
    save_holdings(Path(data_dir), hs, "sample portfolio (demo)")
