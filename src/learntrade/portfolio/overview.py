"""
The Portfolio page: the holdings as analysed, where each price sits, and places to look in the market.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from learntrade.core.types import InstrumentId
from learntrade.data.analyst import fetch_consensus
from learntrade.data.providers.yahoo import yahoo_ticker
from learntrade.data.store import PITStore, by_stock
from learntrade.portfolio.analysis import analyse
from learntrade.portfolio.book import load_holdings
from learntrade.quant import zone_backtest
from learntrade.quant.profile import profiles
from learntrade.quant.screener import ideas, ideas_market
from learntrade.quant.signals import build_signals, group_by_call
from learntrade.quant.zones import HISTORY, zones_now
from learntrade.stocks import CONSENSUS_CACHE

logger = logging.getLogger(__name__)


def overview(store: PITStore, data_dir: Path) -> dict[str, Any]:
    holdings, meta = load_holdings(data_dir)
    if not holdings:
        return {"ready": False}
    out = {"ready": True, **meta, **analyse(store, holdings)}
    try:
        out["trade"] = _signals(store, data_dir, out["holdings"])
    except Exception:                   # an extra: the holdings themselves are still worth showing
        logger.warning("No signals for the portfolio", exc_info=True)
        out["trade"] = {"summary": {}, "ideas": None, "stats": {}}
    return out


def _signals(store: PITStore, data_dir: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Adds ``signals`` to each holding: where its price sits, and a call if its rule is proven."""
    now = datetime.now(tz=UTC)
    ids = [r["id"] for r in rows if r.get("id")]
    bars = by_stock(store.query_bars([InstrumentId(i) for i in ids], as_of=now, since=now - HISTORY))
    tested, measured = {}, {}
    for mic in sorted({_mic(i) for i in ids if _mic(i) != "AMFI"}):
        tested[mic] = zone_backtest.load(data_dir, mic)
        stocks = [r["id"] for r in rows if r["kind"] == "stock" and _mic(r.get("id") or "") == mic]
        measured |= profiles(store, stocks, mic, data_dir)

    calls = []
    for r in rows:
        iid = r.get("id")
        r["signals"] = None
        if iid not in bars:
            continue
        # Many stocks at once, so only analyst figures that are already saved.
        consensus = fetch_consensus(yahoo_ticker(InstrumentId(iid)), Path(data_dir) / CONSENSUS_CACHE,
                                    cache_only=True) if r["kind"] == "stock" else None
        s = build_signals(zones_now(bars[iid]), measured.get(iid), tested.get(_mic(iid)),
                          {"weight": r["weight"], "pnl_pct": r["pnl_pct"]}, consensus)
        if s:
            calls.append((r["name"], s["overall"]))
            r["signals"] = {
                "overall": s["overall"], "price": s["price"], "trend": s["trend"],
                "horizons": {h: {**{k: c[k] for k in ("action", "position", "action_withheld", "levels",
                                                      "reasons")}, "confidence": c["confidence"]["level"]}
                             for h, c in s["horizons"].items()}}

    market = ideas_market(store, ids, now)
    # A share held through its BSE listing is already owned, whichever exchange lists it here.
    held = {*ids, *(i.replace("XBOM:", "XNSE:", 1) for i in ids)}
    return {
        "summary": group_by_call(calls),
        "stats": {mic: record and {k: record.get(k) for k in ("computed_at", "data_from", "data_through")}
                  for mic, record in tested.items()},
        "ideas": ideas(store, market, data_dir, tested.get(market) or zone_backtest.load(data_dir, market),
                       held, now) if market else None}


def _mic(iid: str) -> str:
    return iid.split(":")[0]
