"""
Why you own something, and what would prove you wrong.

A stop loss watches the price. This watches the reason: you write why you bought, and the
measurable facts that would break that reason ("sales growth falls below 20%"). The checks then
say so when a fact crosses the line, whatever the price is doing.

Some reasons cannot be measured from stored data ("the founder leaves"). Those are kept in your
own words and come back to you on a review date.

Percentages are written as people say them: 20 means 20%.
"""

from __future__ import annotations

import json
import uuid
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from learntrade.core.types import InstrumentId
from learntrade.data.store import PITStore
from learntrade.portfolio.state import NIFTY50, State, attach

# metric -> (name shown to people, unit)
METRICS: dict[str, tuple[str, str]] = {
    "sales_growth": ("Sales growth, latest quarter", "%"),
    "profit_growth": ("Profit growth, latest quarter", "%"),
    "sales_growth_year": ("Sales growth, latest year", "%"),
    "profit_growth_year": ("Profit growth, latest year", "%"),
    "roe": ("Return on equity", "%"),
    "gross_margin": ("Gross margin", "%"),
    "debt_to_assets": ("Debt as a share of assets", "%"),
    "pe": ("Price to earnings (P/E)", "x"),
    "pb": ("Price to book (P/B)", "x"),
    "price": ("Share price", "₹"),
    "versus_nifty50": ("Return against the Nifty 50 since you wrote this", "%"),
}
REVIEW_DAYS = 90
_YEAR = (350, 380)          # days between a quarter and the same quarter a year earlier


def _path(data_dir: Path) -> Path:
    return Path(data_dir) / "portfolio" / "theses.json"


def load(data_dir: Path) -> list[dict[str, Any]]:
    p = _path(data_dir)
    return json.loads(p.read_text()) if p.exists() else []


def _save(data_dir: Path, entries: list[dict[str, Any]]) -> None:
    p = _path(data_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(entries, indent=2, ensure_ascii=False))


# ── What can be measured ─────────────────────────────────────────────────────

def _quarter_growth(rows: list[dict[str, Any]], column: str) -> dict[str, Any] | None:
    """Newest quarter against the same quarter a year earlier. None after a loss-making year-ago
    quarter: a growth rate from a negative base means nothing."""
    known = [(r["event_time"].date(), r[column]) for r in rows if r[column] is not None]
    if not known:
        return None
    end, value = known[-1]
    before = next((v for d, v in reversed(known) if _YEAR[0] <= (end - d).days <= _YEAR[1]), None)
    if before is None or before <= 0:
        return None
    return {"value": round((value / before - 1) * 100, 1),
            "basis": f"quarter to {end:%b %Y} against a year earlier"}


def measures(store: PITStore, state: State, iid: str) -> dict[str, dict[str, Any]]:
    """Today's value of every metric that can be measured for one instrument."""
    from learntrade.features.fundamentals import snapshot

    out: dict[str, dict[str, Any]] = {}
    series = state.prices.get(iid)
    price = series.closes[-1] if series and series.closes else None
    if price is None:
        row = next((r for r in state.rows() if r.get("id") == iid), None)
        price = row.get("price") if row else None
    if price:
        when = f"close on {series.days[-1].isoformat()}" if series else "latest known price"
        out["price"] = {"value": round(price, 2), "basis": when}

    quarters = store.query_fundamentals(state.now, [InstrumentId(iid)], period="quarterly")
    if not quarters.is_empty():
        rows = list(quarters.sort("event_time").iter_rows(named=True))
        for metric, column in (("sales_growth", "revenue"), ("profit_growth", "net_income")):
            hit = _quarter_growth(rows, column)
            if hit:
                out[metric] = hit
    snap = snapshot(store, iid, price, state.now)
    period = f"year to {snap['as_of_period']}" if snap.get("as_of_period") else "latest year"
    for metric, key, scale in (("sales_growth_year", "rev_growth", 100),
                               ("profit_growth_year", "earn_growth", 100), ("roe", "roe", 100),
                               ("gross_margin", "gross_margin", 100),
                               ("debt_to_assets", "debt_to_assets", 100),
                               ("pe", "pe", 1), ("pb", "pb", 1)):
        if snap.get(key) is not None:
            out[metric] = {"value": round(snap[key] * scale, 1), "basis": period}
    return out


def _against_index(state: State, iid: str, since: date) -> dict[str, Any] | None:
    series, index = state.prices.get(iid), state.prices.get(NIFTY50)
    if not series or not index:
        return None
    end = min(series.days[-1], index.days[-1])
    if end <= since:
        return None
    a, b, i, j = series.at(since), series.at(end), index.at(since), index.at(end)
    if not all((a, b, i, j)):
        return None
    return {"value": round((b / a - j / i) * 100, 1), "basis": f"{since} to {end}"}


def show(metric: str, value: float) -> str:
    unit = METRICS[metric][1]
    if unit == "₹":
        return f"₹{value:,.2f}".removesuffix(".00")
    return f"{value:g}{'%' if unit == '%' else ''}"


# ── Writing one down ─────────────────────────────────────────────────────────

def _condition(raw: dict[str, Any]) -> dict[str, Any]:
    metric, op = str(raw.get("metric") or ""), str(raw.get("op") or "").lower()
    if metric not in METRICS:
        raise ValueError(f"'{metric}' cannot be measured. Use one of: {', '.join(METRICS)}, or put "
                         "it in your own words instead.")
    if op not in ("below", "above"):
        raise ValueError("Each condition needs op 'below' or 'above'.")
    try:
        value = float(raw["value"])
    except (KeyError, TypeError, ValueError):
        raise ValueError(f"Give a number for {METRICS[metric][0].lower()}.") from None
    return {"metric": metric, "op": op, "value": value}


def add(store: PITStore, data_dir: Path, state: State, symbol: str, why: str,
        breaks_if: list[dict[str, Any]] | None = None, in_words: str | None = None,
        review_days: int = REVIEW_DAYS) -> dict[str, Any]:
    """
    Save why something is owned. ``breaks_if`` holds measurable conditions
    ({"metric": "sales_growth", "op": "below", "value": 20}); ``in_words`` anything that cannot
    be measured. One open thesis per instrument: a new one replaces it, and the old one is kept
    as closed.
    """
    if not why.strip():
        raise ValueError("Write why you own it: that is the part being watched.")
    conditions = [_condition(c) for c in breaks_if or []]
    words = (in_words or "").strip()
    if not conditions and not words:
        raise ValueError("Say what would prove you wrong: a measurable condition, or your own words.")
    iid = attach(store, data_dir, state, symbol)
    today = state.now.date()
    entry = {
        "id": uuid.uuid4().hex[:8], "date": today.isoformat(), "instrument": iid,
        "name": state.info.get(iid, {}).get("name") or iid.split(":", 1)[1],
        "why": why.strip(), "breaks_if": conditions, "in_words": words or None,
        "review_on": (today + timedelta(days=max(7, int(review_days)))).isoformat(),
        "closed": None,
    }
    entries = load(data_dir)
    for e in entries:
        if e["instrument"] == iid and not e["closed"]:
            e["closed"] = today.isoformat()
            e["closed_because"] = "replaced by a newer one"
    _save(data_dir, [*entries, entry])
    return status(store, state, entry)


def _open_entry(entries: list[dict[str, Any]], entry_id: str) -> dict[str, Any]:
    e = next((e for e in entries if e["id"] == entry_id and not e["closed"]), None)
    if e is None:
        raise ValueError(f"No open thesis with id {entry_id}.")
    return e


def close(data_dir: Path, state: State, entry_id: str, because: str = "") -> dict[str, Any]:
    entries = load(data_dir)
    e = _open_entry(entries, entry_id)
    e["closed"] = state.now.date().isoformat()
    e["closed_because"] = because.strip() or None
    _save(data_dir, entries)
    return e


def still_true(data_dir: Path, state: State, entry_id: str, days: int = REVIEW_DAYS) -> dict[str, Any]:
    """You re-read it and it still holds: ask again after ``days``."""
    entries = load(data_dir)
    e = _open_entry(entries, entry_id)
    e["review_on"] = (state.now.date() + timedelta(days=max(7, int(days)))).isoformat()
    _save(data_dir, entries)
    return e


# ── Checking them ────────────────────────────────────────────────────────────

def status(store: PITStore, state: State, entry: dict[str, Any]) -> dict[str, Any]:
    """The entry with each condition's current value: ok, broken, or unknown (no data)."""
    values = measures(store, state, entry["instrument"])
    since = _against_index(state, entry["instrument"], date.fromisoformat(entry["date"]))
    if since:
        values["versus_nifty50"] = since
    results = []
    for c in entry["breaks_if"]:
        label, now = METRICS[c["metric"]][0], values.get(c["metric"])
        if now is None:
            state_, text = "unknown", f"{label}: no data to check this yet."
        else:
            hit = now["value"] < c["value"] if c["op"] == "below" else now["value"] > c["value"]
            state_ = "broken" if hit else "ok"
            text = (f"{label} is {show(c['metric'], now['value'])} ({now['basis']}); you said "
                    f"{c['op']} {show(c['metric'], c['value'])} would prove you wrong.")
        results.append({**c, "label": label, "state": state_, "text": text,
                        "now": now["value"] if now else None,
                        "basis": now["basis"] if now else None})
    states = {r["state"] for r in results}
    overall = ("broken" if "broken" in states else "holds" if "ok" in states
               else "not measurable yet" if "unknown" in states else "your own judgement")
    return {**entry, "conditions": results, "status": overall,
            "review_due": state.now.date().isoformat() >= entry["review_on"]}


def review(store: PITStore, data_dir: Path, state: State) -> dict[str, Any]:
    """Every open thesis with its status, broken ones first, and stocks held without one."""
    entries = [status(store, state, e) for e in load(data_dir) if not e["closed"]]
    order = {"broken": 0, "not measurable yet": 1, "your own judgement": 2, "holds": 3}
    entries.sort(key=lambda e: (order[e["status"]], not e["review_due"], e["name"]))
    have = {e["instrument"] for e in entries}
    return {
        "theses": entries,
        "stocks_without_one": [{"id": r["id"], "name": r["name"]} for r in state.rows()
                               if r["kind"] == "stock" and r.get("id") and r["id"] not in have],
        "metrics": [{"metric": k, "label": v[0], "unit": v[1]} for k, v in METRICS.items()],
        "note": "Company figures change only when results are published, so a condition on them "
                "can stay the same for months.",
    }


def alerts(store: PITStore, data_dir: Path, state: State) -> list[dict[str, Any]]:
    """Items for the portfolio checks: broken reasons first, then reviews that are due."""
    out = []
    for e in (status(store, state, e) for e in load(data_dir) if not e["closed"]):
        for c in e["conditions"]:
            if c["state"] == "broken":
                out.append({"level": "act", "rule": f"thesis_{c['metric']}", "name": e["name"],
                            "message": f"{e['name']}: a reason you gave for owning it no longer "
                                       f"holds. {c['text']}",
                            "short": "a reason you gave for owning it no longer holds: "
                                     f"{c['text'].rstrip('.')}"})
        if e["review_due"]:
            what = f" Watch for: {e['in_words']}" if e["in_words"] else ""
            out.append({"level": "watch", "rule": "thesis_review", "name": e["name"],
                        "message": f"{e['name']}: time to re-read why you own it. You wrote: "
                                   f"{e['why']}{what}",
                        "short": "time to re-read why you own it, under Decisions"})
    return out


__all__ = ["METRICS", "add", "alerts", "close", "load", "measures", "review", "status", "still_true"]
