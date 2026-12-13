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


@contextmanager
def open_state(data_dir: Any, lock_wait: float | None = None) -> Iterator[tuple[Any, State]]:
    """The price store and the loaded state, closing the store afterwards."""
    with PITStore(data_dir, lock_wait=lock_wait) as store:
        yield store, load_state(store, data_dir)
