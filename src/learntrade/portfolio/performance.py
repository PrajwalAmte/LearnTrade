"""
Returns that account for when money went in and out.

  * XIRR: the yearly rate that explains every buy, sell, dividend and today's value.
  * The same cash flows put into the Nifty 50 and Nifty 500 instead, on the same days, so the
    comparison is like for like. Index levels exclude dividends, so the comparison does too.
  * A value curve: what the holdings were worth, the money put in, and the index equivalent.

Only instruments whose history is usable are included; the rest are listed, not guessed.
"""

from __future__ import annotations

import logging
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx

from learntrade.core.types import InstrumentId
from learntrade.data.store import PITStore
from learntrade.portfolio.book import load_holdings, load_trades, parse_mfapi, portfolio_dir
from learntrade.portfolio.ledger import assign_ids, trade_day
from learntrade.portfolio.resolve import Resolver
from learntrade.portfolio.state import NIFTY50, NIFTY500, Series, State

logger = logging.getLogger(__name__)
_MFAPI = "https://api.mfapi.in/mf/{code}"
_BENCHMARKS = {NIFTY50: "Nifty 50", NIFTY500: "Nifty 500"}


def fetch_history(store: PITStore, data_dir: Path, extra_ids: set[str] | None = None,
                  offline: bool = False) -> dict[str, str]:
    """
    Prices, NAVs, splits and dividends back to the first trade, for everything ever held, plus
    the benchmark indices. Returns {id: problem}.
    """
    if offline:
        return {}
    from learntrade.data.providers.base import FetchRequest
    from learntrade.data.providers.yahoo import YahooProvider

    holdings, _ = load_holdings(data_dir)
    trades = load_trades(data_dir)
    txns, _notes = assign_ids(trades, holdings, Resolver(portfolio_dir(data_dir) / "cache"))
    now = datetime.now(tz=UTC)
    first = min((d for d in map(trade_day, trades) if d), default=now.date())
    since = min(datetime(first.year, first.month, first.day, tzinfo=UTC) - timedelta(days=15),
                now - timedelta(days=420))
    ids = {h.id for h in holdings if h.id} | {t.id for t in txns} | set(extra_ids or ())
    ids |= set(_BENCHMARKS)

    problems: dict[str, str] = {}
    yp = YahooProvider()
    for iid in sorted(ids):
        try:
            if iid.startswith("AMFI:"):
                r = httpx.get(_MFAPI.format(code=iid.split(":", 1)[1]), timeout=30)
                r.raise_for_status()
                obs = [o for o in parse_mfapi(iid.split(":", 1)[1], r.json())
                       if o.event_time >= since]
            else:
                obs = list(yp.fetch(FetchRequest("bars_daily", since, now,
                                                 instruments={InstrumentId(iid)})))
                if iid not in _BENCHMARKS:
                    store.ingest(list(yp.corporate_actions(InstrumentId(iid))))
            if not any(o.kind == "bar" for o in obs):
                problems[iid] = "no price history found"
            store.ingest(obs, replace=True)
        except Exception as exc:
            problems[iid] = str(exc)
    return problems


def xirr(flows: list[tuple[date, float]]) -> float | None:
    """
    Annual rate r with sum(amount / (1+r)^(years since first flow)) = 0. Money paid out of
    pocket is negative, money received (and today's value) positive. None if there is no
    answer, for example when every flow has the same sign.
    """
    flows = [(d, a) for d, a in flows if a]
    if not flows or all(a > 0 for _, a in flows) or all(a < 0 for _, a in flows):
        return None
    start = min(d for d, _ in flows)
    if max(d for d, _ in flows) == start:
        return None

    def npv(rate: float) -> float:
        return sum(a / (1 + rate) ** ((d - start).days / 365.0) for d, a in flows)

    low, high = -0.9999, 1.0
    while npv(low) * npv(high) > 0 and high < 1e6:
        high *= 4
    if npv(low) * npv(high) > 0:
        return None
    for _ in range(200):
        mid = (low + high) / 2
        if npv(low) * npv(mid) <= 0:
            high = mid
        else:
            low = mid
    return (low + high) / 2


def _index_value(flows: list[tuple[date, float]], index: Series) -> float | None:
    """Today's worth of the same money put into (and taken out of) an index on the same days."""
    units = 0.0
    for day, amount in flows:
        level = index.at(day)
        if level is None:
            return None
        units += -amount / level
    return units * index.closes[-1]


def performance(state: State) -> dict[str, Any]:
    if not state.txns:
        return {"available": False,
                "reason": "No trade history yet. Import your Zerodha Console tradebook (Console > "
                          "Reports > Tradebook, equity and mutual funds, one file per year)."}
    today = state.now.date()
    broken = {u["id"] for u in state.unmatched}
    broken |= {r["id"] for r in state.reconciliation if r["status"] == "ledger_exceeds"}
    ids = {t.id for t in state.txns}
    excluded = {i: "a sale or transfer is missing from the history" for i in ids & broken}
    excluded |= {i: "no price history" for i in ids - broken if i not in state.prices}
    used = ids - set(excluded)
    txns = [t for t in state.txns if t.id in used and t.day <= today]
    if not txns:
        return {"available": False, "reason": "No instrument has a complete enough history.",
                "excluded": _named(state, excluded)}

    flows = [(t.day, -t.quantity * t.price if t.side == "BUY" else t.quantity * t.price)
             for t in txns]
    invested = sum(-a for _, a in flows)          # net money still in
    value = sum(state.ledger_quantity(i) * state.prices[i].closes[-1]
                for i in used if state.ledger_quantity(i) > 1e-9)
    dividends = []
    for iid, ex, amount in state.dividends:
        if iid in used and ex <= today:
            held = state.held_before(iid, ex)
            if held > 1e-9:
                dividends.append((ex, held * amount))
    first = min(t.day for t in txns)
    days = (today - first).days

    mine = xirr(flows + [(today, value)])
    out: dict[str, Any] = {
        "available": True, "since": first.isoformat(), "days": days,
        "money_in_net": round(invested, 2), "value": round(value, 2),
        "gain": round(value - invested, 2),
        "xirr": mine,
        "xirr_with_dividends": xirr(flows + dividends + [(today, value)]),
        "dividends_estimated": round(sum(a for _, a in dividends), 2),
        "benchmarks": [],
        "excluded": _named(state, excluded),
        "realised_gain": round(sum(s.gain for s in state.sales if s.id in used), 2),
        "notes": [],
    }
    for iid, label in _BENCHMARKS.items():
        index = state.prices.get(iid)
        final = _index_value(flows, index) if index else None
        if final is None:
            out["notes"].append(f"No {label} history back to {first}; run a price update.")
            continue
        rate = xirr(flows + [(today, final)])
        out["benchmarks"].append({
            "name": label, "value": round(final, 2), "xirr": rate,
            "you_minus_index": round(value - final, 2)})

    held_value = state.analysis["totals"]["value"] if state.analysis else 0.0
    out["covers_of_current_value"] = min(1.0, value / held_value) if held_value else None
    if days < 365:
        out["notes"].append("Less than a year of history: yearly rates magnify short-term moves, "
                            "so compare the rupee figures instead.")
    share = out["covers_of_current_value"]
    if share is not None and share < 0.995:
        out["notes"].insert(0, f"These returns cover only {share:.0%} of what you hold today; the "
                               "rest has no usable trade history.")
    gaps = [r for r in state.reconciliation if r["status"] == "missing_history"]
    none = [r["name"] for r in gaps if r["in_ledger"] <= 1e-9]
    partial = [r["name"] for r in gaps if r["in_ledger"] > 1e-9]
    if none:
        out["notes"].append(f"No trades recorded for {len(none)} "
                            f"holding{'' if len(none) == 1 else 's'}: "
                            + ", ".join(none[:8]) + (" and others" if len(none) > 8 else "") + ".")
    if partial:
        out["notes"].append("Part of the history is missing (older buys, IPO, bonus or transfer) "
                            "for: " + ", ".join(partial[:8]) + ". Only the recorded part counts.")
    out["curve"] = _curve(state, txns, used, first, today)
    return out


def _named(state: State, excluded: dict[str, str]) -> list[dict[str, str]]:
    return [{"name": state.info.get(i, {}).get("name") or i, "why": why}
            for i, why in sorted(excluded.items())]


def _curve(state: State, txns: list[Any], used: set[str], first: date,
           today: date) -> list[dict[str, Any]]:
    """Weekly points of value, money in and the Nifty 50 equivalent."""
    index = state.prices.get(NIFTY50)
    if index is None:
        return []
    days = [d for d in index.days if first <= d <= today]
    days = days[::5] + ([days[-1]] if days and (len(days) - 1) % 5 else [])
    out = []
    for day in days:
        held: dict[str, float] = {}
        invested = units = 0.0
        for t in txns:
            if t.day > day:
                continue
            sign = 1 if t.side == "BUY" else -1
            held[t.id] = held.get(t.id, 0.0) + sign * t.quantity
            invested += sign * t.quantity * t.price
            level = index.at(t.day)
            if level:
                units += sign * t.quantity * t.price / level
        value = 0.0
        for iid, qty in held.items():
            price = state.prices[iid].at(day)
            if price is None:     # listed or priced later than it was bought: use the trade price
                price = next((t.price for t in reversed(txns) if t.id == iid and t.day <= day), 0)
            value += qty * price
        out.append({"day": day.isoformat(), "value": round(value), "money_in": round(invested),
                    "nifty50": round(units * index.at(day))})
    return out
