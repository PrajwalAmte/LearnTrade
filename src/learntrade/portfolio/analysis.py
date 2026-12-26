"""
Portfolio analysis that needs no forecast: what you own, how it is spread, how it has behaved.

Everything here is measured from prices, NAVs and the holdings file:
  * value, cost and profit/loss per holding and in total
  * allocation by asset class, by sector and by company size (directly held stocks)
  * concentration: biggest holding, top five, and the "effective number of holdings"
  * risk of the CURRENT mix over the last year: volatility, worst fall, holdings that move
    together
  * plain "worth knowing" facts (a holding over 15%, a sector over 30%, ...). They describe
    the portfolio; they are not advice on what to buy or sell.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from itertools import combinations
from typing import Any

import numpy as np
import polars as pl

from learntrade.core.types import InstrumentId
from learntrade.data.freshness import day_text, price_dates
from learntrade.data.store import PITStore, by_stock
from learntrade.portfolio.resolve import Holding, size_hint

# Company size by market value (INR). Approximates SEBI's ranking (top 100 large, next 150 mid);
# AMFI publishes the exact list twice a year and the cut-offs move with the market.
LARGE_CAP_INR = 1.0e12     # about ₹1 lakh crore
MID_CAP_INR = 3.3e11       # about ₹33,000 crore
_SIZES = {"large": "Large companies", "mid": "Mid-size companies", "small": "Small companies",
          "unknown": "Size not known"}

HOLDING_LIMIT, SECTOR_LIMIT, SMALL_MID_LIMIT, CORR_LIMIT = 0.15, 0.30, 0.50, 0.80
MIN_DAYS, FULL_YEAR = 60, 230       # days of prices needed for a volatility, and for a 1-year return


def analyse(store: PITStore, holdings: list[Holding], now: datetime | None = None) -> dict[str, Any]:
    now = now or datetime.now(tz=UTC)
    ids = sorted({h.id for h in holdings if h.id})
    prices = _daily_closes(store, ids, now)
    latest = {i: float(p["close"][-1]) for i, p in prices.items()}
    companies = _market_values(store, [h.id for h in holdings if h.kind == "stock" and h.id], latest, now)
    splits = _recent_splits(store, ids, now)

    notes: list[str] = []
    rows = [_row(h, prices.get(h.id or ""), companies.get(h.id or ""), splits.get(h.id or "", []), notes)
            for h in holdings]
    total = sum(r["value"] for r in rows if r["value"] is not None)
    for r in rows:
        r["weight"] = (r["value"] / total) if total and r["value"] is not None else None
    rows.sort(key=lambda r: -(r["value"] or 0))
    totals = _totals(rows, total, notes)
    dated = price_dates({r["name"]: date.fromisoformat(r["price_date"]) for r in rows
                         if r["price_source"] == "market"}, now.date())
    for x in dated["older"] if dated else []:
        notes.append(f"{x['name']}: its newest price is from {day_text(date.fromisoformat(x['date']))}, "
                     "older than the rest.")

    allocation, risk = _allocation(rows, total), _risk(rows, prices, now)
    facts = _worth_knowing(rows, allocation, risk)
    notes += _limits_of_this(rows, allocation, risk)
    return {
        "as_of": dated["date"] if dated else None,     # the day the prices are from, not today
        "calculated_at": now.isoformat(timespec="seconds"), "prices": dated, "currency": "INR",
        "totals": totals, "holdings": rows, "allocation": allocation,
        "concentration": _concentration(rows), "risk": risk,
        "worth_knowing": [f["text"] for f in facts], "facts": facts, "notes": notes,
    }


# ── What is stored about the holdings ────────────────────────────────────────

def _daily_closes(store: PITStore, ids: list[str], now: datetime) -> dict[str, pl.DataFrame]:
    """One close per day over about 13 months, oldest first, for each holding that has prices."""
    if not ids:
        return {}
    bars = store.query_bars([InstrumentId(i) for i in ids], as_of=now, since=now - timedelta(days=400))
    return by_stock(
        bars.with_columns(pl.col("close").cast(pl.Float64, strict=False),
                          pl.col("event_time").dt.date().alias("day"))
        .drop_nulls("close").filter(pl.col("close") > 0)
        .group_by(["instrument_id", "day"]).agg(pl.col("close").last())
        .sort(["instrument_id", "day"])) if not bars.is_empty() else {}


def _market_values(store: PITStore, stocks: list[str], latest: dict[str, float],
                   now: datetime) -> dict[str, float]:
    """What each company is worth: its shares, from the newest statement that gives them, at today's price."""
    out: dict[str, float] = {}
    for period in ("quarterly", "annual") if stocks else ():
        statements = store.query_fundamentals(now, [InstrumentId(i) for i in stocks], period=period)
        if statements.is_empty():
            continue
        newest = statements.drop_nulls("shares").sort("event_time").group_by("instrument_id").last()
        for r in newest.iter_rows(named=True):
            iid = str(r["instrument_id"])
            if iid not in out and r["shares"] and iid in latest:
                out[iid] = float(r["shares"]) * latest[iid]
    return out


def _recent_splits(store: PITStore, ids: list[str], now: datetime) -> dict[str, list[tuple[datetime, float]]]:
    """Splits and bonuses of the last three years, oldest first."""
    out: dict[str, list[tuple[datetime, float]]] = defaultdict(list)
    for r in store.query_splits().iter_rows(named=True):
        when = r["event_time"] if r["event_time"].tzinfo else r["event_time"].replace(tzinfo=UTC)
        if str(r["instrument_id"]) in ids and when >= now - timedelta(days=3 * 365) and r["ratio"] > 1:
            out[str(r["instrument_id"])].append((when, float(r["ratio"])))
    return {i: sorted(s) for i, s in out.items()}


# ── One holding ──────────────────────────────────────────────────────────────

def _row(h: Holding, prices: pl.DataFrame | None, company_value: float | None,
         splits: list[tuple[datetime, float]], notes: list[str]) -> dict[str, Any]:
    price = float(prices["close"][-1]) if prices is not None else None
    source = "market" if price is not None else None
    quantity, cost = h.quantity, h.avg_price
    if price is None and h.file_price:
        price, source = h.file_price, "broker file"
    elif price is not None and h.file_price:
        factor, when = _split_since_file(splits, h.file_price / price)
        if factor:              # put the quantity and cost on today's basis
            quantity, cost = quantity * factor, (cost / factor if cost else cost)
            notes.append(f"{h.name}: adjusted for the {factor:g}-for-1 split or bonus on {when}. "
                         "Your broker file was made before it, so its quantity and cost were on "
                         "the old basis.")
    value = quantity * price if price is not None else None
    invested = quantity * cost if cost else None
    if h.id is None:
        notes.append(f"{h.name}: not found on NSE/BSE or in the AMFI fund list, so it is valued from the "
                     "broker file only" + ("." if value is not None else " (no value in the file either)."))
    elif source == "broker file":
        notes.append(f"{h.name}: no recent market price could be downloaded; the broker file's price is "
                     "used.")
    return {
        "name": h.name, "id": h.id, "kind": h.kind, "asset_class": h.asset_class,
        "sector": h.sector if h.kind == "stock" else None,
        "size": _size(company_value) if h.kind == "stock" else size_hint(h.category, h.name),
        "category": h.category, "quantity": quantity, "avg_price": cost,
        "price": price, "price_source": source,
        "price_date": prices["day"][-1].isoformat() if prices is not None else None,
        "value": value, "invested": invested,
        "pnl": (value - invested) if value is not None and invested else None,
        "pnl_pct": (value / invested - 1) if value is not None and invested else None,
        **_last_year(prices["close"].to_numpy() if prices is not None else np.array([])),
        "market_value": company_value, "note": h.note,
    }


def _split_since_file(splits: list[tuple[datetime, float]], gap: float) -> tuple[float | None, str | None]:
    """
    If the file's price is about N times today's price and N matches the splits/bonuses of the
    last 3 years (the latest one, or the latest few combined), the file predates them.
    Ordinary price moves never match, so they are left alone.
    """
    factor = 1.0
    for when, ratio in reversed(splits):
        factor *= ratio
        if abs(gap / factor - 1) < 0.20:
            return factor, when.date().isoformat()
    return None, None


def _size(company_value: float | None) -> str | None:
    if not company_value:
        return None
    return "large" if company_value >= LARGE_CAP_INR else "mid" if company_value >= MID_CAP_INR else "small"


def _last_year(closes: np.ndarray) -> dict[str, float | None]:
    if len(closes) < MIN_DAYS:
        return {"return_1y": None, "volatility": None, "from_1y_high": None}
    return {
        "return_1y": (float(closes[-1] / closes[-min(len(closes), 250)] - 1)
                      if len(closes) >= FULL_YEAR else None),
        "volatility": float(np.std(np.diff(np.log(closes)), ddof=1) * math.sqrt(252)),
        "from_1y_high": float(closes[-1] / closes.max() - 1)}


# ── The whole portfolio ──────────────────────────────────────────────────────

def _totals(rows: list[dict[str, Any]], total: float, notes: list[str]) -> dict[str, Any]:
    # Profit counts only holdings whose cost is known; one without a cost is not all profit.
    costed = [r for r in rows if r["pnl"] is not None]
    invested, profit = sum(r["invested"] for r in costed), sum(r["pnl"] for r in costed)
    no_cost = [r["name"] for r in rows if r["value"] is not None and r["pnl"] is None]
    if no_cost:
        notes.append(f"No purchase cost is known for {', '.join(no_cost)}, so "
                     f"{'it is' if len(no_cost) == 1 else 'they are'} counted in the value but "
                     "left out of the amount invested and the profit.")
    return {
        "value": total, "invested": invested or None, "pnl": profit if invested else None,
        "pnl_pct": (profit / invested) if invested else None, "cost_unknown": no_cost,
        "holdings": len(rows), "priced_from_market": sum(r["price_source"] == "market" for r in rows)}


def _allocation(rows: list[dict[str, Any]], total: float) -> dict[str, list[dict[str, Any]]]:
    """Shares by asset class (of everything), and by sector and company size (of the stocks)."""
    valued = [r for r in rows if r["value"] is not None]
    stocks = [r for r in valued if r["kind"] == "stock"]
    sectors = _shares(stocks, lambda r: r["sector"] or "Unknown")
    for s in sectors:
        s["weight_of_total"] = s["value"] / total if total else 0.0
    return {"asset_class": _shares(valued, lambda r: r["asset_class"]), "sector": sectors,
            "size": _shares(stocks, lambda r: _SIZES[r["size"] or "unknown"])}


def _shares(rows: list[dict[str, Any]],
            label: Callable[[dict[str, Any]], str]) -> list[dict[str, Any]]:
    groups: dict[str, float] = defaultdict(float)
    for r in rows:
        groups[label(r)] += r["value"]
    total = sum(r["value"] for r in rows)
    return [{"label": k, "value": v, "weight": v / total if total else 0.0}
            for k, v in sorted(groups.items(), key=lambda kv: -kv[1])]


def _concentration(rows: list[dict[str, Any]]) -> dict[str, Any]:
    weights = [r["weight"] for r in rows if r["weight"]]            # largest first
    squares = sum(w * w for w in weights)
    return {"largest": {"name": rows[0]["name"], "weight": weights[0]} if weights else None,
            "top5_weight": float(sum(weights[:5])),
            "effective_holdings": 1.0 / squares if squares else 0.0, "holdings": len(rows)}


def _risk(rows: list[dict[str, Any]], prices: dict[str, pl.DataFrame], now: datetime) -> dict[str, Any]:
    """
    How today's mix would have behaved over the last year.

    It is measured over the days every holding has a price, so one holding with a short history (newly
    listed, or prices only recently downloaded) would shrink the window for all. Holdings with under
    half the longest history, or under 60 days, are left out and named.
    """
    since = (now - timedelta(days=366)).date()
    year = {r["id"]: prices[r["id"]].filter(pl.col("day") >= since) for r in rows
            if r["id"] in prices and r["weight"]}
    enough = max(MIN_DAYS, max((p.height for p in year.values()), default=0) // 2)
    used = [r for r in rows if r["id"] in year and year[r["id"]].height >= enough]
    if not used:
        return {}
    together = pl.DataFrame({"day": []}, schema={"day": pl.Date})
    for r in used:
        together = together.join(year[r["id"]].select("day", pl.col("close").alias(r["id"])),
                                 on="day", how="full", coalesce=True)
    together = together.sort("day").fill_null(strategy="forward").drop_nulls()
    if together.height < MIN_DAYS:
        return {}
    closes = together.select([r["id"] for r in used]).to_numpy()
    daily = closes[1:] / closes[:-1] - 1
    weights = np.array([r["weight"] for r in used])
    mix = daily @ (weights / weights.sum())
    worth = np.cumprod(1 + mix)
    alike = np.atleast_2d(np.corrcoef(daily.T))
    pairs = [{"a": used[i]["name"], "b": used[j]["name"], "correlation": float(alike[i, j])}
             for i, j in combinations(range(len(used)), 2) if alike[i, j] >= CORR_LIMIT]
    risk = {
        "days": len(mix), "covered_weight": float(weights.sum()),
        "volatility": float(np.std(mix, ddof=1) * math.sqrt(252)), "return_period": float(worth[-1] - 1),
        "max_drawdown": float((worth / np.maximum.accumulate(worth) - 1).min()),
        "start": str(together["day"][0]), "end": str(together["day"][-1]),
        "moving_together": sorted(pairs, key=lambda p: -p["correlation"])[:10]}
    left_out = [{"name": r["name"], "id": r["id"], "days": year[r["id"]].height}
                for r in rows if r["id"] in year and r not in used]
    return {**risk, "left_out": left_out} if left_out else risk


# ── In words ─────────────────────────────────────────────────────────────────

def _worth_knowing(rows: list[dict[str, Any]], allocation: dict[str, list[dict[str, Any]]],
                   risk: dict[str, Any]) -> list[dict[str, str]]:
    """Facts, not advice. "rule" and "name" match the portfolio checks, so a page showing both can say
    each thing once."""
    facts: list[dict[str, str]] = []

    def fact(rule: str, name: str, text: str) -> None:
        facts.append({"rule": rule, "name": name, "text": text})

    for r in rows:
        if r["weight"] and r["weight"] > HOLDING_LIMIT:
            fact("max_stock", r["name"], f"{r['name']} is {r['weight']:.0%} of the portfolio; a "
                 f"20% fall in it alone would take about {0.2 * r['weight']:.0%} off the total.")
    for s in allocation["sector"]:
        if s["label"] != "Unknown" and s["weight"] > SECTOR_LIMIT:
            fact("max_sector", s["label"], f"{s['label']} is {s['weight']:.0%} of your directly "
                 f"held stocks ({s['weight_of_total']:.0%} of everything).")
    small_mid = sum(x["weight"] for x in allocation["size"] if x["label"] in (_SIZES["small"], _SIZES["mid"]))
    if small_mid > SMALL_MID_LIMIT:
        fact("max_small_mid", "small and mid caps", f"Small and mid-size companies are {small_mid:.0%} "
             "of your directly held stocks. They usually swing more than large ones, in both "
             "directions.")
    metals = sum(x["weight"] for x in allocation["asset_class"] if x["label"] in ("Gold", "Silver"))
    if metals > 0.05:
        fact("metals", "gold and silver", f"Gold and silver are {metals:.0%} of the portfolio.")
    for r in rows:
        if r["pnl_pct"] is not None and r["pnl_pct"] <= -0.20:
            fact("loss_from_cost", r["name"],
                 f"{r['name']} is {-r['pnl_pct']:.0%} below what you paid.")
    for p in risk.get("moving_together", [])[:3]:
        fact("moving_together", f"{p['a']} + {p['b']}",
             f"{p['a']} and {p['b']} have moved almost in step over the last year (correlation "
             f"{p['correlation']:.2f}), so they add less spread than two holdings usually do.")
    return facts


def _limits_of_this(rows: list[dict[str, Any]], allocation: dict[str, list[dict[str, Any]]],
                    risk: dict[str, Any]) -> list[str]:
    """What these figures leave out."""
    notes = []
    if risk.get("left_out"):
        names = ", ".join(f"{x['name']} ({x['days']} days)" for x in risk["left_out"])
        notes.append(f"Too little price history to include in the last-year risk: {names}. The risk "
                     f"figures cover {risk['covered_weight']:.0%} of the portfolio.")
    if any(r["kind"] == "fund" for r in rows):
        notes.append("Mutual funds hold many stocks of their own. LearnTrade cannot see inside them yet, "
                     "so the sector and company-size figures cover directly held stocks only.")
    if any(x["label"] == _SIZES["unknown"] for x in allocation["size"]):
        notes.append("Company size is unknown for some stocks (no share count available).")
    notes.append("Company size uses market value: about ₹1 lakh crore and above = large, ₹33,000 crore "
                 "and above = mid, below that = small (approximately SEBI's top-100 / next-150 split).")
    return notes
