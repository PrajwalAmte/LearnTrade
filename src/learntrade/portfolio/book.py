"""
The user's saved holdings and the prices behind them.

Holdings are kept in ``<data>/portfolio/holdings.json`` (the current portfolio; a new import or
Kite sync replaces it). Every save also writes a dated copy to ``<data>/portfolio/snapshots/``
(one per day, the day's last save wins), so the portfolio's history builds up over time. Trades
from Kite syncs and Console tradebooks go into ``<data>/portfolio/trades.json``, one entry per
trade (see ``ledger``).

Prices go into the point-in-time store like any other data: exchange prices for stocks and ETFs
from Yahoo Finance, daily NAVs for mutual funds from mfapi.in.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path
from statistics import median
from typing import Any

import httpx

from learntrade.core.types import InstrumentId, Observation
from learntrade.data.store import PITStore
from learntrade.portfolio.ledger import is_tradebook, parse_tradebook, trade_key
from learntrade.portfolio.resolve import Holding

logger = logging.getLogger(__name__)
_MFAPI = "https://api.mfapi.in/mf/{code}"
SAME_SHARE = 0.05        # closes on NSE and BSE differ by far less than this for one share


def portfolio_dir(data_dir: Path) -> Path:
    d = Path(data_dir) / "portfolio"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _totals(holdings: list[Holding]) -> dict[str, Any]:
    """Value at the broker's price (no download needed) and money put in, for the snapshot."""
    value = sum(h.quantity * h.file_price for h in holdings if h.file_price)
    costed = [h for h in holdings if h.avg_price and h.file_price]      # profit needs a cost
    invested = sum(h.quantity * h.avg_price for h in costed)
    return {"value": value or None, "invested": invested or None,
            "pnl": sum(h.quantity * h.file_price for h in costed) - invested if invested else None,
            "priced": sum(1 for h in holdings if h.file_price), "holdings": len(holdings)}


def save_holdings(data_dir: Path, holdings: list[Holding], source: str,
                  extra: dict[str, Any] | None = None) -> Path:
    """Save THE portfolio, plus today's dated snapshot (``extra`` goes into the snapshot only)."""
    now = datetime.now(tz=UTC)
    doc = {
        "imported_at": now.isoformat(timespec="seconds"),
        "source": source,
        "holdings": [h.to_dict() for h in holdings],
    }
    p = portfolio_dir(data_dir) / "holdings.json"
    p.write_text(json.dumps(doc, indent=2))
    snap = portfolio_dir(data_dir) / "snapshots"
    snap.mkdir(exist_ok=True)
    (snap / f"{now.date().isoformat()}.json").write_text(
        json.dumps({**doc, "totals": _totals(holdings), **(extra or {})}, indent=2))
    return p


def list_snapshots(data_dir: Path) -> list[dict[str, Any]]:
    """One summary per saved day, oldest first: date, source, totals."""
    d = Path(data_dir) / "portfolio" / "snapshots"
    out: list[dict[str, Any]] = []
    for f in sorted(d.glob("*.json")) if d.exists() else []:
        try:
            s = json.loads(f.read_text())
        except ValueError:
            continue
        out.append({"date": f.stem, "saved_at": s.get("imported_at"), "source": s.get("source"),
                    **(s.get("totals") or {})})
    return out


def holding_changes(before: list[Holding], after: list[Holding]) -> dict[str, list[dict[str, Any]]]:
    """What changed between two saves: new holdings, closed ones, and quantity changes."""
    def key(h: Holding) -> str:
        return h.id or h.isin or h.name

    def brief(h: Holding) -> dict[str, Any]:
        return {"name": h.name, "id": h.id, "quantity": h.quantity}

    a, b = {key(h): h for h in before}, {key(h): h for h in after}
    # The same security under a new id (e.g. its listing moved from BSE to NSE) is not a sale
    # and a purchase: pair a "closed" and a "new" holding that share an ISIN.
    closed_by_isin = {a[k].isin: k for k in a if k not in b and a[k].isin}
    pairs = [(closed_by_isin[b[k].isin], k) for k in b
             if k not in a and b[k].isin in closed_by_isin]
    paired_a, paired_b = {p[0] for p in pairs}, {p[1] for p in pairs}
    same = [(a[ka], b[kb]) for ka, kb in pairs] + [(a[k], b[k]) for k in b if k in a]
    return {
        "new": [brief(b[k]) for k in b if k not in a and k not in paired_b],
        "closed": [brief(a[k]) for k in a if k not in b and k not in paired_a],
        "quantity_changed": [
            {"name": y.name, "id": y.id, "before": x.quantity, "after": y.quantity}
            for x, y in same if abs(x.quantity - y.quantity) > 1e-6],
    }


def _read_trades(data_dir: Path) -> dict[str, dict[str, Any]]:
    p = Path(data_dir) / "portfolio" / "trades.json"
    if not p.exists():
        return {}
    return {trade_key(t): t for t in json.loads(p.read_text()).values()}


def load_trades(data_dir: Path) -> list[dict[str, Any]]:
    return sorted(_read_trades(data_dir).values(), key=lambda t: t.get("time") or "")


def merge_trades(data_dir: Path, trades: list[dict[str, Any]]) -> int:
    """Add trades to the ledger; the same trade again adds nothing. Returns the new count.

    A tradebook row wins over a Kite one for the same trade: it carries the ISIN."""
    book = _read_trades(data_dir)
    added = 0
    for t in trades:
        key = trade_key(t)
        old = book.get(key)
        added += old is None
        if old is None or not (old.get("isin") and not t.get("isin")):
            book[key] = t
    (portfolio_dir(data_dir) / "trades.json").write_text(json.dumps(book, indent=2))
    return added


def load_holdings(data_dir: Path) -> tuple[list[Holding], dict[str, Any]]:
    p = Path(data_dir) / "portfolio" / "holdings.json"
    if not p.exists():
        return [], {}
    d = json.loads(p.read_text())
    return [Holding.from_dict(h) for h in d.get("holdings", [])], {
        "imported_at": d.get("imported_at"), "source": d.get("source")}


def parse_mfapi(code: str, data: dict) -> list[Observation]:
    """mfapi.in scheme history -> one 'bar' per day with the NAV as the close."""
    out: list[Observation] = []
    iid = InstrumentId(f"AMFI:{code}")
    now = datetime.now(tz=UTC)
    for row in (data or {}).get("data") or []:
        try:
            day = datetime.strptime(row["date"], "%d-%m-%Y").replace(tzinfo=UTC)
            nav = float(row["nav"])
        except (KeyError, ValueError, TypeError):
            continue
        if nav <= 0:
            continue
        out.append(Observation(instrument_id=iid, source_id="mfapi", kind="bar", event_time=day,
                               available_at=now,
                               payload={"close": nav, "adj_close": nav, "open": nav, "high": nav,
                                        "low": nav, "volume": 0}))
    return out


def fetch_prices(store: PITStore, holdings: list[Holding], days: int = 420) -> dict[str, str]:
    """Download recent prices/NAVs for every resolved holding. Returns {id: problem} for failures."""
    from learntrade.data.providers.base import FetchRequest
    from learntrade.data.providers.yahoo import YahooProvider

    problems: dict[str, str] = {}
    now = datetime.now(tz=UTC)
    yp = YahooProvider()
    listed = sorted({h.id for h in holdings if h.id and not h.id.startswith("AMFI:")})
    for iid in listed:
        try:
            obs = list(yp.fetch(FetchRequest("bars_daily", now - timedelta(days=days), now,
                                             instruments={InstrumentId(iid)})))
            if not any(o.kind == "bar" for o in obs):
                problems[iid] = "no prices found"
            store.ingest(obs, replace=True)
            kind = next((h.kind for h in holdings if h.id == iid), "")
            # Splits and bonuses: a broker file made before one has the old quantity and cost.
            store.ingest(list(yp.corporate_actions(InstrumentId(iid))))
            if kind == "stock":
                _fetch_financials(store, yp, iid)
        except Exception as exc:
            problems[iid] = str(exc)
    for code in sorted({h.id.split(":", 1)[1] for h in holdings if h.id and h.id.startswith("AMFI:")}):
        try:
            r = httpx.get(_MFAPI.format(code=code), timeout=30)
            r.raise_for_status()
            obs = [o for o in parse_mfapi(code, r.json()) if o.event_time >= now - timedelta(days=days)]
            if not obs:
                problems[f"AMFI:{code}"] = "no NAV history found"
            store.ingest(obs, replace=True)
        except Exception as exc:
            problems[f"AMFI:{code}"] = str(exc)
    return problems


def import_portfolio(store: PITStore, data_dir: Path, files: list[tuple[bytes, str]],
                     offline: bool = False) -> dict[str, Any]:
    """
    Parse one or more broker files, find each holding, save them as THE portfolio, and download
    prices. Several files (e.g. a Zerodha stocks export and a Groww funds export) are combined.
    Tradebooks among them go into the trade ledger instead (a list of trades is not a list of
    what you hold).
    """
    from learntrade.portfolio.importer import parse_holdings
    from learntrade.portfolio.resolve import Resolver, resolve

    books = [f for f in files if is_tradebook(*f)]
    files = [f for f in files if f not in books]
    ledger = import_trades(data_dir, books) if books else None
    if ledger and not files:
        holdings, _ = load_holdings(data_dir)
        problems = {} if offline else _fetch_all(store, data_dir, holdings)
        return {"holdings": [], "columns": {}, "skipped": [], "price_problems": problems,
                "trades": ledger}

    raw, columns, skipped = [], {}, []
    for data, name in files:
        res = parse_holdings(data, name)
        raw += res.holdings
        columns.update({f"{name} / {k}": v for k, v in res.columns.items()})
        skipped += [f"{name}: {s}" for s in res.skipped]
    if not raw:
        raise ValueError("No holdings found. The file needs a table with a quantity column and a "
                         "name, symbol or ISIN column. " + " ".join(skipped))
    holdings = resolve(raw, Resolver(portfolio_dir(data_dir) / "cache", offline=offline))
    names = ", ".join(n for _, n in files)
    for h in holdings:
        h.source = names
    save_holdings(data_dir, holdings, names)
    problems = {} if offline else _fetch_all(store, data_dir, holdings)
    return {"holdings": [h.to_dict() for h in holdings], "columns": columns,
            "skipped": skipped, "price_problems": problems, "trades": ledger}


def _fetch_all(store: PITStore, data_dir: Path, holdings: list[Holding]) -> dict[str, str]:
    """Recent prices for the holdings; with a trade history, prices back to the first trade."""
    from learntrade.data.providers.yahoo import YahooProvider
    from learntrade.portfolio.performance import fetch_history

    if load_trades(data_dir):       # covers the holdings, their last 420 days and the index as well
        problems = fetch_history(store, data_dir, {h.id for h in holdings if h.id})
        yp = YahooProvider()         # one for all: it keeps the pause between requests
        for iid in sorted({h.id for h in holdings if h.id and h.kind == "stock"}):
            try:
                _fetch_financials(store, yp, iid)
            except Exception as exc:
                problems.setdefault(iid, str(exc))
        return problems
    if not holdings:
        return {}
    # The index too, so moves and decisions can be compared with the market.
    nifty = Holding("Nifty 50", 0, None, id="XNSE:NIFTY50", kind="index")
    return fetch_prices(store, [*holdings, nifty])


def _fetch_financials(store: PITStore, provider: Any, iid: str) -> None:
    """Statements of one company: share count -> market value -> size bucket."""
    store.ingest(list(provider.fundamentals(InstrumentId(iid))))


def _replace_ids(data_dir: Path, moved: dict[str, str]) -> None:
    """Carry instrument ids over in the holdings, the reasons for owning and the decision log.
    ``imported_at`` stays: the holdings themselves are no newer than they were."""
    folder = portfolio_dir(data_dir)
    for name, key in (("theses.json", "instrument"), ("decisions.json", "instrument"),
                      ("holdings.json", "id")):
        p = folder / name
        if not p.exists():
            continue
        doc = json.loads(p.read_text())
        for row in doc["holdings"] if isinstance(doc, dict) else doc:
            row[key] = moved.get(row.get(key), row.get(key))
        p.write_text(json.dumps(doc, indent=2, ensure_ascii=False))


def prefer_nse(store: PITStore, data_dir: Path) -> dict[str, str]:
    """
    Move BSE holdings to their NSE listing: the same shares, but with years more price history and
    a market to compare them with. New imports already do this; this catches holdings saved before.

    A symbol can belong to different companies on the two exchanges, so the closes must agree.
    Returns {old id: new id}.
    """
    from learntrade.portfolio.resolve import Resolver
    from learntrade.portfolio.state import closes

    holdings, _ = load_holdings(data_dir)
    resolver = Resolver(portfolio_dir(data_dir) / "cache")
    pairs = {h.id: (f"XNSE:{h.id.split(':', 1)[1]}", h) for h in holdings
             if h.id and h.id.startswith("XBOM:")
             and resolver._probe(f"{h.id.split(':', 1)[1]}.NS")}
    if not pairs:
        return {}
    fetch_prices(store, [Holding(h.name, 0, None, id=iid, kind="listing")
                         for old, (new, h) in pairs.items() for iid in (old, new)])
    now = datetime.now(tz=UTC)
    found = closes(store, [i for old, (new, _h) in pairs.items() for i in (old, new)],
                   now - timedelta(days=60), now)
    moved = {}
    for old, (new, _h) in pairs.items():
        if old not in found or new not in found:
            continue
        bse, nse = (dict(zip(found[i].days, found[i].closes, strict=True)) for i in (old, new))
        gaps = [abs(nse[d] / bse[d] - 1) for d in bse.keys() & nse.keys()]
        if len(gaps) >= 5 and median(gaps) <= SAME_SHARE:
            moved[old] = new
    if moved:
        _replace_ids(data_dir, moved)
    return moved


def refresh_prices(store: PITStore, data_dir: Path) -> dict[str, str]:
    prefer_nse(store, data_dir)
    holdings, _ = load_holdings(data_dir)
    return _fetch_all(store, data_dir, holdings)


def import_trades(data_dir: Path, files: list[tuple[bytes, str]]) -> dict[str, Any]:
    """Add Console tradebooks (or hand-made correction files) to the ledger. Holdings are not
    touched, and no prices are downloaded."""
    trades: list[dict[str, Any]] = []
    notes: list[str] = []
    for data, name in files:
        rows, why = parse_tradebook(data, name)
        trades += rows
        notes += [f"{name}: {w}" for w in why]
    if not trades:
        raise ValueError("No trades found. A tradebook needs the columns symbol or isin, "
                         "trade_date, trade_type, quantity and price. " + " ".join(notes))
    new = merge_trades(data_dir, trades)
    days = sorted(t["date"] for t in trades)
    return {"received": len(trades), "new": new, "from": days[0], "to": days[-1],
            "notes": notes}


KITE_SOURCE = "kite"


def sync_kite(store: PITStore | None, data_dir: Path, holdings: Any, mf_holdings: Any = None,
              positions: Any = None, trades: Any = None, keep_funds_from_files: bool = True,
              offline: bool = False) -> dict[str, Any]:
    """
    Make the Kite data the saved portfolio. ``store`` may be None to skip downloading prices.

    Kite only knows mutual funds bought through Zerodha Coin. With ``keep_funds_from_files``
    (the default), funds saved earlier from a broker file (e.g. a Groww statement) and not in the
    Kite data are kept, so a sync does not silently drop them. Stocks and ETFs always come from
    Kite alone: the demat account is the record of what you own there.
    """
    from learntrade.portfolio.kite import holdings_to_raw, normalise_trades, positions_summary
    from learntrade.portfolio.resolve import Resolver, resolve

    raw, notes = holdings_to_raw(holdings, mf_holdings)
    if not raw:
        raise ValueError("The Kite data has no holdings with a quantity. Pass the result of the "
                         "Kite MCP holdings tool (and the mutual-fund holdings tool) unchanged. "
                         + " ".join(notes))
    previous, _ = load_holdings(data_dir)
    synced = resolve(raw, Resolver(portfolio_dir(data_dir) / "cache", offline=offline))
    for h in synced:
        h.source = KITE_SOURCE
    kept: list[Holding] = []
    if keep_funds_from_files:
        have = {h.id for h in synced if h.id} | {h.isin for h in synced if h.isin}
        kept = [h for h in previous if h.kind == "fund" and h.source != KITE_SOURCE
                and h.id not in have and h.isin not in have]
    final = synced + kept
    ledger, trade_notes = normalise_trades(trades)
    save_holdings(data_dir, final, "Kite" + (" + funds from earlier files" if kept else ""),
                  extra={"positions": positions_summary(positions), "notes": notes + trade_notes})
    new_trades = merge_trades(data_dir, ledger) if ledger else 0
    problems = _fetch_all(store, data_dir, final) if store is not None and not offline else {}
    return {
        "holdings": len(final), "from_kite": len(synced),
        "kept_from_files": [{"name": h.name, "id": h.id, "source": h.source} for h in kept],
        "not_found": [h.name for h in synced if not h.id],
        "changes": holding_changes(previous, final),
        "trades_received": len(ledger), "trades_new": new_trades,
        "open_positions": len(positions_summary(positions)),
        "notes": notes + trade_notes, "price_problems": problems,
    }
