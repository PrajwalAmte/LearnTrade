"""
The decision journal: why you bought, added, trimmed, sold or held, and how it turned out.

Each entry is scored later against the Nifty 50 over the same days: a buy helped if the stock
did better than the index, a sale helped if it did worse afterwards. With few entries this says
very little; it becomes useful as they add up.
"""

from __future__ import annotations

import json
import re
import uuid
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from learntrade.portfolio.state import NIFTY50, State

ACTIONS = ("buy", "add", "hold", "trim", "sell", "avoid")
_WANTS_UP = ("buy", "add", "hold")
MIN_DAYS = 14          # younger than this is not scored
FEW = 20


def _path(data_dir: Path) -> Path:
    return Path(data_dir) / "portfolio" / "decisions.json"


def load(data_dir: Path) -> list[dict[str, Any]]:
    p = _path(data_dir)
    return json.loads(p.read_text()) if p.exists() else []


def find_instrument(symbol: str, holdings: list[Any]) -> str:
    """'TCS', 'XNSE:TCS' or part of a fund's name -> instrument id."""
    text = symbol.strip()
    up = text.upper()
    if ":" in up:
        return up
    for h in holdings:
        if h.id and h.id.split(":", 1)[1] == up:
            return h.id
    named = {h.id for h in holdings if h.id and up in h.name.upper()}
    if len(named) == 1:
        return named.pop()
    if len(named) > 1:
        raise ValueError(f"'{text}' matches more than one holding; use the symbol.")
    if re.fullmatch(r"[A-Z0-9][A-Z0-9.&\-]{0,19}", up):
        return f"XNSE:{up}"
    raise ValueError(f"No holding matches '{text}'.")


def add(data_dir: Path, state: State, symbol: str, action: str, reason: str,
        price: float | None = None, target: float | None = None, stop: float | None = None,
        horizon_days: int = 90, day: date | None = None) -> dict[str, Any]:
    action = action.strip().lower()
    if action not in ACTIONS:
        raise ValueError(f"action must be one of: {', '.join(ACTIONS)}.")
    if not reason.strip():
        raise ValueError("Write the reason: it is the part worth looking back at.")
    day = day or state.now.date()
    if day > state.now.date():
        raise ValueError("The date is in the future.")
    iid = find_instrument(symbol, state.holdings)
    series = state.prices.get(iid)
    if price is None:
        price = series.at(day) if series else None
    if price is None or price <= 0:
        raise ValueError(f"No stored price for {iid} on {day}; give the price.")
    entry = {
        "id": uuid.uuid4().hex[:8], "date": day.isoformat(), "instrument": iid,
        "name": state.info.get(iid, {}).get("name") or iid.split(":", 1)[1],
        "action": action, "reason": reason.strip(), "price": price,
        "target": target, "stop": stop, "horizon_days": max(1, int(horizon_days)),
    }
    entries = load(data_dir) + [entry]
    _path(data_dir).parent.mkdir(parents=True, exist_ok=True)
    _path(data_dir).write_text(json.dumps(entries, indent=2))
    return entry


def review(data_dir: Path, state: State) -> dict[str, Any]:
    today = state.now.date()
    index = state.prices.get(NIFTY50)
    rows, tally = [], {}
    for e in load(data_dir):
        start = date.fromisoformat(e["date"])
        end = min(today, start + timedelta(days=e["horizon_days"]))
        series = state.prices.get(e["instrument"])
        now_px = series.at(end) if series else None
        ret = bench = excess = None
        if now_px is not None and (series.days[-1] >= start):
            ret = now_px / e["price"] - 1
            a, b = (index.at(start), index.at(end)) if index else (None, None)
            if a and b:
                bench = b / a - 1
                excess = ret - bench
        finished = today >= start + timedelta(days=e["horizon_days"])
        if excess is None or (end - start).days < MIN_DAYS:
            outcome = "too early to say" if (end - start).days < MIN_DAYS else "no price data"
        else:
            outcome = "helped" if (excess > 0) == (e["action"] in _WANTS_UP) else "hurt"
            t = tally.setdefault(e["action"], {"scored": 0, "helped": 0, "excess": 0.0})
            t["scored"] += 1
            t["helped"] += outcome == "helped"
            t["excess"] += excess
        level = None
        if series and e.get("stop") and now_px is not None and now_px <= e["stop"]:
            level = "at or below your stop"
        elif series and e.get("target") and now_px is not None and now_px >= e["target"]:
            level = "reached your target"
        rows.append({**e, "as_of": end.isoformat(), "return": ret, "nifty50": bench,
                     "versus_nifty50": excess, "outcome": outcome, "horizon_finished": finished,
                     "level": level})
    by_action = {k: {"scored": v["scored"], "helped": v["helped"],
                     "average_versus_nifty50": v["excess"] / v["scored"]}
                 for k, v in tally.items()}
    scored = sum(v["scored"] for v in tally.values())
    note = None
    if scored < FEW:
        note = (f"Only {scored} scored decisions: too few to tell skill from luck "
                f"(look again after about {FEW}).")
    return {"decisions": rows, "by_action": by_action, "note": note}


def unlogged(data_dir: Path, state: State, days: int = 30) -> list[dict[str, Any]]:
    """Recent trades with no journal entry for the same instrument within five days."""
    entries = load(data_dir)
    cutoff = state.now.date() - timedelta(days=days)
    seen: dict[tuple[str, str, date], dict[str, Any]] = {}
    for t in state.txns:
        if t.day < cutoff or t.source == "bonus":
            continue
        noted = any(e["instrument"] == t.id
                    and abs((date.fromisoformat(e["date"]) - t.day).days) <= 5 for e in entries)
        if not noted:
            seen[(t.id, t.side, t.day)] = {
                "id": t.id, "name": state.info.get(t.id, {}).get("name") or t.id,
                "side": t.side, "day": t.day.isoformat()}
    return list(seen.values())
