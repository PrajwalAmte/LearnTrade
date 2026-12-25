"""
Everything about the portfolio, loaded once: current holdings (as analysed), the trade ledger
matched into tax lots, prices, dividends, and how well the ledger agrees with the holdings.

Returns, tax, checks and rebalancing all start from this.
"""

from __future__ import annotations

import bisect
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from typing import Any

from learntrade.core.types import InstrumentId
from learntrade.data.freshness import STALE_AFTER, weekdays_behind
from learntrade.data.store.pit import PITStore
from learntrade.portfolio.analysis import analyse
from learntrade.portfolio.book import load_holdings, load_trades, portfolio_dir
from learntrade.portfolio.ledger import Txn, adjust, assign_ids
from learntrade.portfolio.policy import Policy, load_policy
from learntrade.portfolio.resolve import Holding, Resolver, etf_class, fund_class
from learntrade.portfolio.tax import Lot, Sale, match_lots
from learntrade.quant.trust import is_company

UTC = UTC
NIFTY50, NIFTY500 = "XNSE:NIFTY50", "XNSE:NIFTY500"


def rupees(v: float) -> str:
    """Rupees with Indian digit grouping: 1234567 -> ₹12,34,567."""
    s = str(abs(round(v)))
    head, tail = s[:-3], s[-3:]
    while len(head) > 2:
        tail, head = head[-2:] + "," + tail, head[:-2]
    return ("-" if round(v) < 0 else "") + "₹" + (head + "," if head else "") + tail


@dataclass
class Series:
    days: list[date]
    closes: list[float]

    def at(self, day: date) -> float | None:
        """Last close on or before ``day``."""
        i = bisect.bisect_right(self.days, day)
        return self.closes[i - 1] if i else None


@dataclass
class State:
    now: datetime
    holdings: list[Holding]
    meta: dict[str, Any]                       # when and from where the holdings came
    policy: Policy
    analysis: dict[str, Any] | None
    trades: list[dict[str, Any]]
    txns: list[Txn]                            # today's split basis, bonuses as splits
    sales: list[Sale]                          # tax view
    lots: dict[str, list[Lot]]                 # open tax lots
    unmatched: list[dict[str, Any]]            # sells with no recorded buy
    info: dict[str, dict[str, Any]]            # instrument id -> name, kind, asset_class, ...
    prices: dict[str, Series]
    dividends: list[tuple[str, date, float]]
    reconciliation: list[dict[str, Any]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def rows(self) -> list[dict[str, Any]]:
        return self.analysis["holdings"] if self.analysis else []

    def held_before(self, iid: str, day: date) -> float:
        """Units held (split-adjusted) at the start of ``day``, from the ledger."""
        return sum(t.quantity if t.side == "BUY" else -t.quantity
                   for t in self.txns if t.id == iid and t.day < day)

    def ledger_quantity(self, iid: str) -> float:
        return self.held_before(iid, date.max)


def closes(store: Any, ids: list[str], since: datetime, now: datetime) -> dict[str, Series]:
    if not ids:
        return {}
    bars = store.query_bars([InstrumentId(i) for i in ids], as_of=now, since=since)
    out: dict[str, dict[date, float]] = {}
    for iid, when, close in bars.select("instrument_id", "event_time", "close").iter_rows() \
            if not bars.is_empty() else []:
        try:
            value = float(close)
        except (TypeError, ValueError):
            continue
        if value > 0:
            out.setdefault(str(iid), {})[when.date()] = value
    return {k: Series(sorted(v), [v[d] for d in sorted(v)]) for k, v in out.items()}


def _describe(iid: str, resolver: Resolver) -> dict[str, Any]:
    """Name and class of an instrument no longer held."""
    mic, sym = iid.split(":", 1)
    if mic == "AMFI":
        row = next((r for r in resolver._amfi_rows() if r["code"] == sym), None)
        name = row["name"] if row else iid
        cat = row.get("category") if row else None
        return {"name": name, "kind": "fund", "category": cat,
                "asset_class": fund_class(cat, name), "sector": None}
    if is_company(None, iid, sym):
        return {"name": sym, "kind": "stock", "category": None, "asset_class": "Indian stocks",
                "sector": None}
    return {"name": sym, "kind": "etf", "category": None, "asset_class": etf_class(sym),
            "sector": None}


def reconcile(rows: list[dict[str, Any]], state: State) -> list[dict[str, Any]]:
    held: dict[str, float] = {}
    for r in rows:
        if r.get("id"):
            held[r["id"]] = held.get(r["id"], 0.0) + r["quantity"]
    out = []
    for iid in sorted(set(held) | {t.id for t in state.txns}):
        h, led = held.get(iid, 0.0), state.ledger_quantity(iid)
        if abs(h - led) <= max(0.01, 0.0005 * h):
            status = "matched"
        elif led < h:
            status = "missing_history"       # bought before the first tradebook, IPO, bonus...
        else:
            status = "ledger_exceeds"        # a sale or transfer out is not recorded
        out.append({"id": iid, "name": state.info.get(iid, {}).get("name") or iid,
                    "held": h, "in_ledger": led, "status": status})
    return out


def load_state(store: Any, data_dir: Any, now: datetime | None = None,
               offline: bool = False) -> State:
    now = now or datetime.now(tz=UTC)
    holdings, meta = load_holdings(data_dir)
    policy = load_policy(data_dir)
    trades = load_trades(data_dir)
    resolver = Resolver(portfolio_dir(data_dir) / "cache", offline=offline)
    txns, notes = assign_ids(trades, holdings, resolver)

    splits: dict[str, list[tuple[date, float]]] = {}
    sp = store.query_splits()
    for row in sp.iter_rows(named=True):
        if row["ratio"] and row["ratio"] != 1:
            splits.setdefault(str(row["instrument_id"]), []).append(
                (row["event_time"].date(), float(row["ratio"])))
    adjusted = adjust(txns, splits)
    bonus_set = set(policy.bonuses)
    sales, lots, unmatched = match_lots(adjust(txns, splits, bonus_set) if bonus_set else adjusted)

    info = {h.id: {"name": h.name, "kind": h.kind, "asset_class": h.asset_class,
                   "category": h.category, "sector": h.sector}
            for h in holdings if h.id}
    for iid in {t.id for t in txns} - set(info):
        info[iid] = _describe(iid, resolver)

    start = min([t.day for t in txns], default=now.date())
    since = min(datetime(start.year, start.month, start.day, tzinfo=UTC) - timedelta(days=15),
                now - timedelta(days=420))
    prices = closes(store, sorted(set(info) | {NIFTY50, NIFTY500}), since, now)

    analysis = analyse(store, holdings, now) if holdings else None
    state = State(now=now, holdings=holdings, meta=meta, policy=policy, analysis=analysis,
                  trades=trades, txns=adjusted, sales=sales, lots=lots, unmatched=unmatched,
                  info=info, prices=prices, dividends=store.query_dividends(), notes=notes)
    if txns:
        state.reconciliation = reconcile(state.rows(), state)
    state.notes += policy.problems
    return state


def attach(store: Any, data_dir: Any, state: State, symbol: str, download: bool = False) -> str:
    """
    The instrument id for what someone typed ('TCS', 'XNSE:TCS', part of a holding's name), with
    its description and prices loaded into ``state`` even when it is not held.

    Only stored data is used unless ``download`` is set; then the symbol (nothing else) is looked
    up with the free price source and about a year of prices is saved. Stored prices that are out
    of date are fetched again, except for holdings: those are updated together, so that the
    portfolio's values all come from the same day.
    """
    from learntrade.portfolio.journal import find_instrument

    text = symbol.strip()
    if not text:
        raise ValueError("Give a symbol, for example TCS.")
    try:
        iid = find_instrument(text, state.holdings)
    except ValueError as exc:
        if not download or "more than one" in str(exc):
            raise
        iid = ""
    if iid in state.info and (iid in state.prices or any(r.get("id") == iid for r in state.rows())):
        return iid

    since = state.now - timedelta(days=420)
    found = closes(store, [iid], since, state.now) if iid else {}
    old = bool(found) and weekdays_behind(found[iid].days[-1], state.now.date()) >= STALE_AFTER
    if download and (old or not found):
        from learntrade.portfolio.book import fetch_prices
        from learntrade.portfolio.importer import RawHolding
        from learntrade.portfolio.resolve import resolve

        if old:
            meta = store.instrument_meta([iid]).get(iid) or {}
            company = is_company(meta.get("type"), iid, meta.get("name"))
            fetch_prices(store, [Holding(meta.get("name") or iid, 0, None, id=iid,
                                         kind="stock" if company else "etf")])
        else:
            resolver = Resolver(portfolio_dir(data_dir) / "cache")
            bare = text.split(":")[-1].upper()
            tries = [RawHolding("", 0, name=text)] if " " in bare else [
                RawHolding("", 0, symbol=bare), RawHolding("", 0, name=text)]
            hit = next((h for raw in tries for h in resolve([raw], resolver) if h.id), None)
            if hit is None:
                raise ValueError(f"'{text}' was not found on NSE or BSE. Check the symbol.")
            iid = hit.id
            if any(r.get("id") == iid for r in state.rows()):       # held, under another name
                return iid
            fetch_prices(store, [hit])
            state.info.setdefault(iid, {"name": hit.name, "kind": hit.kind, "sector": hit.sector,
                                        "asset_class": hit.asset_class, "category": hit.category})
        # The new prices carry their download time, and the store hides anything later than "now"
        # as not yet known. A "now" from before the download would hide the prices just fetched.
        state.now = max(state.now, datetime.now(tz=UTC))
        found = closes(store, [iid], since, state.now)
    if not found and iid not in state.prices:
        raise ValueError(f"No prices are stored for {iid or text}. Check the symbol, or allow a "
                         "download so its prices can be fetched.")
    state.prices.update(found)
    if iid not in state.info:
        name = (store.instrument_meta([iid]).get(iid) or {})
        company = is_company(name.get("type"), iid, name.get("name"))
        state.info[iid] = {
            "name": name.get("name") or iid.split(":", 1)[1], "sector": None, "category": None,
            "kind": "stock" if company else "etf",
            "asset_class": "Indian stocks" if company else etf_class(name.get("name") or iid)}
    return iid


@contextmanager
def open_state(data_dir: Any, lock_wait: float | None = None) -> Iterator[tuple[Any, State]]:
    """The price store and the loaded state, closing the store afterwards."""
    with PITStore(data_dir, lock_wait=lock_wait) as store:
        yield store, load_state(store, data_dir)
