"""
Why is this stock acting this way?

A price move is split into the part the whole market explains and the part that belongs to the
stock, and the second part is compared with how much this stock usually wobbles. Often the honest
answer is that nothing special happened. Results, dividends, splits and headlines from the same
days are listed next to it: they are candidates for a cause, not proof of one.
"""

from __future__ import annotations

import logging
import math
import re
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from learntrade.core.types import InstrumentId
from learntrade.data.freshness import day_text
from learntrade.data.store import PITStore
from learntrade.portfolio import thesis
from learntrade.portfolio.state import NIFTY50, Series, State, attach

logger = logging.getLogger(__name__)
MIN_DAYS = 60


# Quote pages and lists that a news search returns but that report nothing.
_NOT_NEWS = re.compile(r"(share|stock) price (today|and data|live|chart)|market cap\b.*(NSE|BSE)|"
                       r"historical (data|prices)|stock quote", re.I)


def _other_company(title: str, name: str | None) -> bool:
    """'Titan Minerals Ltd' is not Titan Company Limited, though both are called Titan."""
    known = {w.lower() for w in re.findall(r"\w+", name or "")}
    full = re.findall(r"\b((?:[A-Z][\w&]*\s+){1,4})(?:Ltd|LTD|Limited|LIMITED|Inc|Corp|PLC|Plc)\b", title)
    return bool(full) and all(set(f.lower().split()) - known for f in full)


def _headlines(data_dir: Path, state: State, iid: str, days: int,
               download: bool) -> list[dict[str, str]]:
    """Headlines that name the company, newest first: stored ones, plus fresh ones if allowed."""
    from learntrade.data.analyst import is_about
    from learntrade.data.news import recent_headlines

    name, symbol = state.info[iid].get("name"), iid.split(":", 1)[1]
    found: dict[str, str] = {}
    try:
        for line in recent_headlines(data_dir, iid, state.now, days=days, limit=60):
            day, _, title = line.partition(": ")
            found.setdefault(title, day)
    except Exception as exc:
        logger.warning("Stored headlines could not be read: %s", exc)
    if download:
        from learntrade.data.providers.base import FetchRequest
        from learntrade.data.providers.news import GoogleNewsProvider

        request = FetchRequest("news", state.now - timedelta(days=days), state.now,
                               instruments={InstrumentId(iid)},
                               extra={"names": {iid: name}, "topic": "company"})
        try:
            for o in GoogleNewsProvider().fetch(request):
                found.setdefault(o.payload["title"], o.event_time.date().isoformat())
        except Exception as exc:
            logger.warning("Headlines could not be fetched: %s", exc)
    about = [{"date": d, "title": t} for t, d in found.items()
             if is_about(t, symbol, name) and not _NOT_NEWS.search(t) and not _other_company(t, name)]
    return sorted(about, key=lambda h: h["date"], reverse=True)[:12]


def _bars(store: PITStore, state: State, iid: str) -> dict[Any, tuple[float, float]]:
    bars = store.query_bars([InstrumentId(iid)], as_of=state.now,
                            since=state.now - timedelta(days=500))
    out = {}
    if bars.is_empty():
        return out
    for when, close, volume in bars.select("event_time", "close", "volume").iter_rows():
        try:
            if float(close) > 0:
                out[when.date()] = (float(close), float(volume or 0))
        except (TypeError, ValueError):
            continue
    return out


def _against_market(axis: list[date], at: int, daily: np.ndarray, move: float,
                    index: Series) -> tuple[dict[str, Any], np.ndarray, list[str]]:
    """The part of the move that the whole market explains, the stock's own daily moves without it, and
    both in words."""
    level = np.array([index.at(d) for d in axis], dtype=float)
    market = level[1:] / level[:-1] - 1
    # How strongly it follows the market, learnt before the days being explained.
    x, y = market[:at][-250:], daily[:at][-250:]
    learnt = len(x) >= MIN_DAYS and x.std() > 0
    beta = float(np.cov(x, y)[0, 1] / x.var(ddof=1)) if learnt else 1.0
    own = daily - beta * market
    market_move = float(level[-1] / level[at] - 1)
    explained = beta * market_move
    rest, n = move - explained, len(axis) - 1 - at
    usual = float(own[:at][-250:].std(ddof=1) * math.sqrt(n)) if at >= MIN_DAYS and n else None
    size = None
    if usual:
        size = ("unusual for it" if abs(rest) > 2 * usual else
                "larger than usual for it" if abs(rest) > usual else "within its normal wobble")
    facts = [f"The Nifty 50 moved {market_move:+.1%}. Going by how closely this stock usually follows the "
             f"market, that explains about {explained:+.1%}. The other {rest:+.1%} is its own."]
    if usual:
        facts.append(f"Over a stretch this long its own part usually lands within ±{usual:.1%}, so this "
                     f"is {size}.")
    if not learnt:
        facts.append("There is too little history to know how it follows the market, so it was assumed to "
                     "move one for one.")
    return {
        "nifty50_move": round(market_move, 4), "moves_when_nifty_moves_1_percent": f"{beta:.2f}%",
        "explained_by_market": round(explained, 4), "its_own_part": round(rest, 4),
        "usual_own_wobble": round(usual, 4) if usual else None, "size": size}, own, facts


def explain_move(store: PITStore, data_dir: Path, state: State, symbol: str, days: int = 30,
                 download: bool = False) -> dict[str, Any]:
    """The last ``days`` calendar days of one stock, taken apart."""
    iid = attach(store, data_dir, state, symbol, download)
    days = max(5, min(365, int(days)))
    meta, index, bars = state.info[iid], state.prices.get(NIFTY50), _bars(store, state, iid)
    if len(bars) < 10:
        raise ValueError(f"Too few prices are stored for {meta['name']} to explain its moves.")
    last = max(bars)
    end = min(last, index.days[-1]) if index and index.days else last
    if (last - end).days > 10:          # an old index would explain the wrong weeks
        index, end = None, last
    axis = [d for d in sorted(bars) if d <= end]
    if index:                           # the index may start later than the stock
        both = [d for d in axis if index.at(d)]
        if both and both[0] <= end - timedelta(days=days):
            axis = both
        else:
            index = None
    start = max((d for d in axis if d <= end - timedelta(days=days)), default=axis[0])
    price = np.array([bars[d][0] for d in axis])
    at = axis.index(start)
    move = float(price[-1] / price[at] - 1)
    daily = price[1:] / price[:-1] - 1            # daily[i] is the move INTO axis[i + 1]

    out: dict[str, Any] = {
        "id": iid, "name": meta["name"], "from": start.isoformat(), "to": end.isoformat(),
        "price": round(float(price[-1]), 2), "move": round(move, 4), "market": None,
    }
    facts = [f"{meta['name']} {'rose' if move >= 0 else 'fell'} {abs(move):.1%} between "
             f"{f'{start.day} {start:%b}' if start.year == end.year else day_text(start)} and "
             f"{day_text(end)}."]
    own = daily
    if index:
        out["market"], own, said = _against_market(axis, at, daily, move, index)
        facts += said

    sector = meta.get("sector")
    peers = {r["id"]: r["name"] for r in state.rows() if sector and r.get("sector") == sector
             and r.get("id") and r["id"] != iid and r["id"] in state.prices}
    moves = {}
    for pid in peers:
        a, b = state.prices[pid].at(start), state.prices[pid].at(end)
        if a and b:
            moves[pid] = b / a - 1
    if moves:
        average = sum(moves.values()) / len(moves)
        out["sector"] = {"sector": sector, "average_move": round(average, 4),
                         "stocks": [{"name": peers[i], "move": round(m, 4)} for i, m in moves.items()]}
        facts.append(f"The other {sector} stocks you own moved {average:+.1%} on average"
                     + (" (only one of them)." if len(moves) == 1 else "."))

    typical = float(np.median([bars[d][1] for d in axis[-250:]])) or None
    ranked = sorted(range(at, len(daily)), key=lambda i: -abs(own[i]))[:3]
    out["biggest_days"] = [{
        "date": axis[i + 1].isoformat(), "move": round(float(daily[i]), 4),
        "its_own_part": round(float(own[i]), 4),
        "volume_against_usual": round(bars[axis[i + 1]][1] / typical, 1) if typical else None,
    } for i in ranked]

    events = [{"date": ex.isoformat(), "event": f"Dividend of ₹{amount:g} a share (ex-date)"}
              for i, ex, amount in state.dividends if i == iid and start <= ex <= state.now.date()]
    splits = store.query_splits()
    for r in splits.iter_rows(named=True) if not splits.is_empty() else []:
        day = r["event_time"].date()
        if str(r["instrument_id"]) == iid and start <= day <= state.now.date():
            events.append({"date": day.isoformat(), "event": f"Split or bonus ({r['ratio']:g} for 1)"})
    out["events"] = events
    figures = thesis.measures(store, state, iid)
    out["latest_results"] = {k: figures[k] for k in ("sales_growth", "profit_growth", "sales_growth_year",
                                                     "profit_growth_year") if k in figures}
    out["headlines"] = _headlines(data_dir, state, iid, max(days, 7), download)
    notes = ["Headlines and events from the same days are possible causes, not proven ones. Nobody "
             "can be sure why a price moved.", "The past move says nothing about the next one."]
    if index is None:
        notes.append("Nifty prices are missing or old, so the market's part could not be separated. "
                     "Update prices.")
    if not out["headlines"]:
        notes.append("No headlines naming the company were found for these days.")
    out["facts"], out["notes"] = facts, notes
    return out
