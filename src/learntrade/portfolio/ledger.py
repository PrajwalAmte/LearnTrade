"""
The trade ledger: every buy and sell, from a Zerodha Console tradebook, from Kite syncs, or
typed by hand.

Three sources share one file (``<data>/portfolio/trades.json``), one row per trade:

  * Console tradebook (CSV/XLSX): symbol, isin, trade_date, exchange, segment, series,
    trade_type, quantity, price, trade_id, order_id, order_execution_time. This is the only
    source of history older than today.
  * Kite syncs: the current day's trades (see ``kite``).
  * A hand-made correction file with the same columns (trade_date, symbol or isin, trade_type,
    quantity, price), for what brokers do not list as trades: IPO allotments, buybacks,
    off-market transfers, demergers.

Quantities in the ledger are the raw ones at the time of the trade. ``adjust`` puts them on
today's split basis, which is what price histories use.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from datetime import date, datetime
from typing import Any

from learntrade.portfolio.importer import _norm, _num, _read_sheets

# Segments that are not holdings (futures, options, currency, commodity).
_SKIP_SEGMENTS = {"FO", "F&O", "NFO", "BFO", "CDS", "BCD", "MCX", "COM"}


@dataclass(frozen=True)
class Txn:
    id: str                 # "XNSE:TCS" or "AMFI:122639"
    day: date
    side: str               # "BUY" | "SELL"
    quantity: float
    price: float
    source: str = ""


# ── Reading tradebooks ───────────────────────────────────────────────────────

def _header(rows: list[list[Any]]) -> tuple[int, dict[str, int]] | None:
    for i, cells in enumerate(rows[:40]):
        names = {_norm(c): j for j, c in enumerate(cells) if _norm(c)}
        if {"trade type", "trade date", "quantity", "price"} <= set(names) and (
                "symbol" in names or "isin" in names):
            return i, names
    return None


def is_tradebook(data: bytes, filename: str) -> bool:
    """True if the file is a list of trades (which must never be read as current holdings)."""
    try:
        return any(_header(rows) for rows in _read_sheets(data, filename).values())
    except Exception:
        return False


def _day(value: Any) -> date | None:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value or "").strip()
    for fmt, size in (("%Y-%m-%d", 10), ("%d-%m-%Y", 10), ("%d/%m/%Y", 10), ("%d-%b-%Y", 11)):
        try:
            return datetime.strptime(text[:size], fmt).date()
        except ValueError:
            continue
    return None


def parse_tradebook(data: bytes, filename: str) -> tuple[list[dict[str, Any]], list[str]]:
    """Tradebook file -> ledger rows, plus notes about skipped rows. Never raises on odd rows."""
    out: list[dict[str, Any]] = []
    notes: list[str] = []
    skipped_fno = 0
    for sheet, rows in _read_sheets(data, filename).items():
        found = _header(rows)
        if found is None:
            continue
        at, cols = found
        for n, cells in enumerate(rows[at + 1:], start=at + 2):
            row = {name: cells[j] for name, j in cols.items() if j < len(cells)}

            def text(name: str, row: dict[str, Any] = row) -> str:
                value = row.get(name)
                return "" if value is None else str(value).strip()

            symbol, isin = text("symbol").upper(), text("isin").upper()
            if not symbol and not isin:
                continue
            segment = text("segment").upper()
            if segment in _SKIP_SEGMENTS:
                skipped_fno += 1
                continue
            day, side = _day(row.get("trade date")), text("trade type").upper()
            qty, price = _num(row.get("quantity")), _num(row.get("price"))
            if day is None or side not in ("BUY", "SELL") or not qty or qty <= 0 or price is None:
                notes.append(f"{sheet} row {n}: {symbol or isin} has no usable date, side, "
                             "quantity or price, skipped.")
                continue
            tid = text("trade id")
            if tid.endswith(".0"):           # Excel reads ids as numbers
                tid = tid[:-2]
            out.append({
                "trade_id": tid, "order_id": text("order id"), "date": day.isoformat(),
                "time": text("order execution time") or day.isoformat(),
                "exchange": text("exchange").upper(),
                "symbol": re.sub(r"-(EQ|BE|SM|ST|BZ)$", "", symbol), "isin": isin,
                "segment": segment, "side": side, "quantity": qty, "price": price,
                "source": "tradebook",
            })
    if skipped_fno:
        notes.append(f"{skipped_fno} futures/options/currency/commodity trades skipped: they are "
                     "not holdings.")
    return out, notes


def trade_day(t: dict[str, Any]) -> date | None:
    return _day(t.get("date") or str(t.get("time") or "")[:10])


def trade_key(t: dict[str, Any]) -> str:
    """Same trade from a tradebook and from a Kite sync -> same key.

    Exchange trade numbers repeat from day to day and stock to stock, so the date and symbol are
    part of the key."""
    day = trade_day(t)
    head = f"{t.get('exchange')}:{day}:{t.get('symbol') or t.get('isin')}"
    tid = str(t.get("trade_id") or "").split(":")[-1]
    if tid:
        return f"{head}:{tid}"
    return f"{head}:{t.get('side')}:{t.get('quantity')}:{t.get('price')}"


# ── Which instrument a trade belongs to ──────────────────────────────────────

def assign_ids(trades: list[dict[str, Any]], holdings: list[Any],
               resolver: Any = None) -> tuple[list[Txn], list[str]]:
    """
    Ledger rows -> transactions with an instrument id.

    ISIN is matched first (it survives renames such as ZOMATO -> ETERNAL), then symbol, against
    the current holdings; instruments no longer held use the broker's exchange and symbol, and
    mutual funds are looked up in AMFI's scheme list.
    """
    by_isin = {h.isin: h.id for h in holdings if h.id and h.isin}
    by_symbol = {h.id.split(":", 1)[1]: h.id for h in holdings
                 if h.id and not h.id.startswith("AMFI:")}
    for t in trades:                        # ids learnt from trades that carry both
        isin, sym = t.get("isin"), t.get("symbol")
        if isin and isin not in by_isin and sym in by_symbol:
            by_isin[isin] = by_symbol[sym]
    sym_isin = {t["symbol"]: t["isin"] for t in trades if t.get("isin") and t.get("symbol")}

    out: list[Txn] = []
    unknown: set[str] = set()
    fund_ids: dict[str, str | None] = {}
    for t in trades:
        day = trade_day(t)
        if day is None:
            continue
        sym = t.get("symbol") or ""
        isin = t.get("isin") or sym_isin.get(sym, "")
        iid = by_isin.get(isin) or by_symbol.get(sym)
        is_fund = t.get("segment") == "MF" or t.get("exchange") == "MF"
        if iid is None and is_fund:
            key = isin or sym
            if key not in fund_ids:
                hit = resolver.find_fund(isin or None, sym) if resolver else None
                fund_ids[key] = f"AMFI:{hit['code']}" if hit else None
            iid = fund_ids[key]
        elif iid is None and sym and " " not in sym:
            iid = f"{'XBOM' if t.get('exchange') == 'BSE' else 'XNSE'}:{sym}"
            if isin:
                by_isin[isin] = iid
        if iid is None:
            unknown.add(sym or isin)
            continue
        out.append(Txn(iid, day, t["side"], float(t["quantity"]), float(t["price"]),
                       t.get("source", "")))
    notes = [f"{name}: could not tell which fund this is, so its trades are left out."
             for name in sorted(unknown)]
    return sorted(out, key=lambda x: (x.day, x.side != "BUY")), notes


# ── Splits and bonuses ───────────────────────────────────────────────────────

def adjust(txns: list[Txn], splits: dict[str, list[tuple[date, float]]],
           bonuses: set[tuple[str, date]] | None = None) -> list[Txn]:
    """
    Put every trade on today's split basis (quantity x ratio, price / ratio).

    Price sources report bonus issues as splits. By default they are treated as one. For tax, a
    bonus is different: the original shares keep their cost and the new ones cost nothing and
    date from the bonus. Events listed in ``bonuses`` (instrument, date) are handled that way.
    """
    bonuses = bonuses or set()
    out: list[Txn] = []
    for t in txns:
        factor = 1.0
        for day, ratio in splits.get(t.id, []):
            if day > t.day and (t.id, day) not in bonuses:
                factor *= ratio
        out.append(t if factor == 1.0 else replace(t, quantity=t.quantity * factor,
                                                   price=t.price / factor))
    for iid, day in sorted(bonuses, key=lambda b: b[1]):
        ratio = next((r for d, r in splits.get(iid, []) if d == day), None)
        if ratio is None:
            continue
        held = sum(t.quantity if t.side == "BUY" else -t.quantity
                   for t in out if t.id == iid and t.day < day)
        if held > 1e-9:
            out.append(Txn(iid, day, "BUY", held * (ratio - 1), 0.0, "bonus"))
    return sorted(out, key=lambda x: (x.day, x.side != "BUY"))
