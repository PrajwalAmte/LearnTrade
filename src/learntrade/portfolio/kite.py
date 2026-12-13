"""
Turn Zerodha Kite data into LearnTrade holdings and trades.

LearnTrade never logs in to Zerodha itself. The data arrives from Zerodha's own Kite MCP server
(https://mcp.kite.trade/mcp), which an AI assistant such as Claude Code calls on the user's behalf
and passes on unchanged to LearnTrade's ``sync_portfolio`` tool. The shapes are those of the Kite
Connect API, which the Kite MCP server returns:

  holdings     tradingsymbol, exchange, isin, quantity, t1_quantity, used_quantity,
               average_price, last_price, close_price, discrepancy, ...
  mf_holdings  folio, fund, tradingsymbol (the scheme's ISIN), quantity, average_price,
               last_price, last_price_date
  positions    {"net": [...], "day": [...]} (Kite Connect) or one list with view "net"/"day"
               per row (Kite MCP): tradingsymbol, exchange, product, quantity, ...
  trades       trade_id, order_id, exchange, tradingsymbol, transaction_type, quantity,
               average_price, product, fill_timestamp / exchange_timestamp

The parsing is lenient: a list, a ``{"data": [...]}`` wrapper or a JSON string all work, unknown
fields are ignored, and odd rows are reported instead of failing the whole sync.
"""

from __future__ import annotations

import json
from typing import Any

from learntrade.portfolio.importer import RawHolding


def kite_rows(payload: Any, key: str | None = None) -> list[dict[str, Any]]:
    """The list of row dicts inside whatever the Kite MCP tool returned."""
    if payload is None:
        return []
    if isinstance(payload, (str, bytes)):
        text = payload.decode() if isinstance(payload, bytes) else payload
        payload = json.loads(text) if text.strip() else []
    if isinstance(payload, dict):
        for k in ("data", key, "holdings", "trades", "items"):
            if k and k in payload:
                return kite_rows(payload[k], key)
        return [payload] if "tradingsymbol" in payload else []
    if isinstance(payload, list):
        return [r for r in payload if isinstance(r, dict)]
    return []


def _num(x: Any) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if v == v else None          # NaN -> None


def _price(row: dict[str, Any]) -> float | None:
    for k in ("last_price", "close_price"):
        v = _num(row.get(k))
        if v and v > 0:
            return v
    return None


def holdings_to_raw(holdings: Any, mf_holdings: Any = None) -> tuple[list[RawHolding], list[str]]:
    """
    Kite equity and mutual-fund holdings -> rows the resolver understands, plus notes.

    Equity quantity is ``quantity + t1_quantity``: shares bought on the previous trading day are
    reported as T1 until they settle into the demat account, and they are already yours.
    """
    out: list[RawHolding] = []
    notes: list[str] = []
    for i, r in enumerate(kite_rows(holdings, "holdings"), start=1):
        sym = str(r.get("tradingsymbol") or "").strip().upper()
        qty = (_num(r.get("quantity")) or 0) + (_num(r.get("t1_quantity")) or 0)
        if not sym:
            notes.append(f"Holding {i}: no trading symbol, skipped.")
            continue
        if qty <= 0:
            notes.append(f"{sym}: quantity 0 in Kite, skipped.")
            continue
        isin = str(r.get("isin") or "").strip().upper() or None
        out.append(RawHolding(
            sheet="kite", row=i, symbol=sym, isin=isin, quantity=qty,
            avg_price=_num(r.get("average_price")) or None, price=_price(r),
            exchange=str(r.get("exchange") or "NSE").upper(),
        ))
        used = _num(r.get("used_quantity")) or 0
        if used > 0:
            notes.append(f"{sym}: Kite shows {used:g} shares used for a sell order today; they are "
                         "counted until the sale settles.")
        if r.get("discrepancy"):
            notes.append(f"{sym}: Kite flags a holdings discrepancy for this stock. Check it in "
                         "Kite or Console.")
    for i, r in enumerate(kite_rows(mf_holdings, "mf_holdings"), start=1):
        qty = _num(r.get("quantity")) or 0
        name = str(r.get("fund") or "").strip() or None
        isin = str(r.get("tradingsymbol") or r.get("isin") or "").strip().upper() or None
        if not (name or isin):
            notes.append(f"Fund {i}: no name or ISIN, skipped.")
            continue
        if qty <= 0:
            notes.append(f"{name or isin}: 0 units in Kite, skipped.")
            continue
        out.append(RawHolding(
            sheet="kite_mf", row=i, name=name, isin=isin, quantity=qty,
            avg_price=_num(r.get("average_price")) or None, price=_price(r),
        ))
    return out, notes


def positions_summary(positions: Any) -> list[dict[str, Any]]:
    """Open net positions (intraday, F&O and today's delivery trades), kept with the snapshot.

    They are recorded, not merged into the holdings: a delivery buy made today shows up in
    Kite's holdings (as T1) from the next trading day, and merging both would count it twice.

    Kite Connect returns ``{"net": [...], "day": [...]}``; the hosted Kite MCP server returns one
    list whose rows carry ``view: "net"`` or ``view: "day"``. Only the net view is kept: the day
    view is today's activity on the same positions, and keeping both would list each twice.
    """
    if isinstance(positions, dict) and "net" in positions:
        rows = kite_rows(positions["net"])
    elif isinstance(positions, dict) and isinstance(positions.get("data"), dict):
        return positions_summary(positions["data"])
    else:
        rows = kite_rows(positions)
    rows = [r for r in rows if str(r.get("view") or "net").lower() == "net"]
    keep = ("tradingsymbol", "exchange", "product", "quantity", "average_price", "last_price",
            "pnl", "m2m")
    return [{k: r.get(k) for k in keep} for r in rows if (_num(r.get("quantity")) or 0) != 0]


def normalise_trades(trades: Any) -> tuple[list[dict[str, Any]], list[str]]:
    """Kite trades -> ledger rows keyed by trade id (same trade twice = one row)."""
    out: list[dict[str, Any]] = []
    notes: list[str] = []
    for i, r in enumerate(kite_rows(trades, "trades"), start=1):
        tid = str(r.get("trade_id") or "").strip()
        side = str(r.get("transaction_type") or "").upper()
        qty, px = _num(r.get("quantity")), _num(r.get("average_price"))
        if not tid or side not in ("BUY", "SELL") or not qty or px is None:
            notes.append(f"Trade {i}: missing id, side, quantity or price, skipped.")
            continue
        exch = str(r.get("exchange") or "").upper()
        out.append({
            "trade_id": f"{exch}:{tid}", "order_id": str(r.get("order_id") or ""),
            "time": str(r.get("fill_timestamp") or r.get("exchange_timestamp")
                        or r.get("order_timestamp") or ""),
            "exchange": exch, "symbol": str(r.get("tradingsymbol") or "").upper(),
            "side": side, "quantity": qty, "price": px,
            "product": str(r.get("product") or ""), "source": "kite",
        })
    return out, notes
