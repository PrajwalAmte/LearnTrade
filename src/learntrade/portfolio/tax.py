"""
Tax lots (first bought, first sold), realised gains and a capital-gains estimate for India.

Estimates only, to support decisions, not to file returns: brokerage and other charges are not
deducted, surcharge and losses carried forward from earlier years are ignored, and rules differ
for some instruments. Check the figures with Zerodha's Tax P&L report or a tax adviser.

  * Listed shares, equity ETFs and equity funds: long term after 12 months; short-term gains at
    the STCG rate, long-term gains above the yearly exemption at the LTCG rate.
  * Gold, silver and international ETFs (listed): long term after 12 months; short term at your
    slab rate, long term at the flat LTCG rate with no exemption.
  * Gold and international funds (unlisted): the same, but long term after 24 months.
  * Debt funds and debt ETFs bought from 1 April 2023: always at your slab rate.
  * Bought and sold the same day (intraday): business income at your slab rate.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from typing import Any

from learntrade.portfolio.ledger import Txn
from learntrade.portfolio.policy import Policy

_DEBT_CUTOFF = date(2023, 4, 1)


@dataclass
class Lot:
    id: str
    day: date
    quantity: float
    price: float


@dataclass
class Sale:
    id: str
    quantity: float
    buy_day: date
    sell_day: date
    buy_price: float
    sell_price: float
    intraday: bool = False

    @property
    def gain(self) -> float:
        return self.quantity * (self.sell_price - self.buy_price)


def match_lots(txns: list[Txn]) -> tuple[list[Sale], dict[str, list[Lot]], list[dict[str, Any]]]:
    """
    (sales, open lots by instrument, sells with no matching buy).

    Same-day buys and sells on an exchange are netted first as intraday trades; what is left of
    the sells is matched against the oldest lots.
    """
    days: dict[tuple[str, date], list[Txn]] = defaultdict(list)
    for t in txns:
        days[(t.id, t.day)].append(t)
    lots: dict[str, list[Lot]] = defaultdict(list)
    sales: list[Sale] = []
    unmatched: list[dict[str, Any]] = []

    for (iid, day), group in sorted(days.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        buys = [t for t in group if t.side == "BUY"]
        sells = [t for t in group if t.side == "SELL"]
        bq, sq = sum(t.quantity for t in buys), sum(t.quantity for t in sells)
        bp = sum(t.quantity * t.price for t in buys) / bq if bq else 0.0
        sp = sum(t.quantity * t.price for t in sells) / sq if sq else 0.0
        same_day = min(bq, sq) if not iid.startswith("AMFI:") else 0.0
        if same_day > 1e-9:
            sales.append(Sale(iid, same_day, day, day, bp, sp, intraday=True))
        if bq - same_day > 1e-9:
            lots[iid].append(Lot(iid, day, bq - same_day, bp))
        left = sq - same_day
        queue = lots[iid]
        while left > 1e-9 and queue:
            lot = queue[0]
            take = min(left, lot.quantity)
            sales.append(Sale(iid, take, lot.day, day, lot.price, sp))
            lot.quantity -= take
            left -= take
            if lot.quantity <= 1e-9:
                queue.pop(0)
        if left > 1e-6:
            unmatched.append({"id": iid, "day": day.isoformat(), "quantity": left, "price": sp})
    return sales, {k: v for k, v in lots.items() if v}, unmatched


# ── Classification ───────────────────────────────────────────────────────────

def category(meta: dict[str, Any]) -> str:
    """equity | listed_other | unlisted_other | debt | unknown, from a holding's description."""
    kind, cls = meta.get("kind"), meta.get("asset_class")
    if kind == "stock" or cls in ("Indian stocks", "Equity funds"):
        return "equity"
    if cls in ("Gold", "Silver", "International"):
        return "listed_other" if kind == "etf" else "unlisted_other"
    if cls == "Debt":
        return "debt"
    if cls == "Hybrid":
        text = f"{meta.get('category') or ''} {meta.get('name') or ''}".upper()
        if any(w in text for w in ("AGGRESSIVE", "BALANCED ADVANTAGE", "ARBITRAGE",
                                   "EQUITY SAVINGS")):
            return "equity"
    return "unknown"


def _add_months(day: date, months: int) -> date:
    y, m = divmod(day.month - 1 + months, 12)
    y, m = day.year + y, m + 1
    last = [31, 29 if y % 4 == 0 and (y % 100 or y % 400 == 0) else 28, 31, 30, 31, 30,
            31, 31, 30, 31, 30, 31][m - 1]
    return date(y, m, min(day.day, last))


def long_term_from(cat: str, bought: date) -> date | None:
    """The day after which a sale counts as long term; None if it never does."""
    if cat == "debt" and bought >= _DEBT_CUTOFF:
        return None
    return _add_months(bought, 12 if cat in ("equity", "listed_other") else 24)


def is_long(cat: str, bought: date, sold: date) -> bool:
    edge = long_term_from(cat, bought)
    return edge is not None and sold > edge


def bucket(cat: str, sale: Sale) -> str:
    """Which pile a sale's gain goes into."""
    if sale.intraday:
        return "intraday"
    if cat == "unknown":
        return "unknown"
    long = is_long(cat, sale.buy_day, sale.sell_day)
    if cat == "equity":
        return "lt_equity" if long else "st_equity"
    return "lt_other" if long else "st_slab"


def financial_year(day: date) -> str:
    start = day.year if day.month >= 4 else day.year - 1
    return f"{start}-{(start + 1) % 100:02d}"


def estimate_tax(gains: dict[str, float], policy: Policy) -> dict[str, Any]:
    """
    Tax on one year's net gains by bucket, after setting off losses the way the law allows:
    short-term losses against any capital gain, long-term losses against long-term gains only,
    intraday losses against intraday gains only.
    """
    taxable = {k: max(0.0, gains.get(k, 0.0))
               for k in ("st_equity", "st_slab", "lt_other", "lt_equity")}

    def set_off(loss: float, order: tuple[str, ...]) -> float:
        for k in order:
            used = min(loss, taxable[k])
            taxable[k] -= used
            loss -= used
        return loss

    short_order = ("st_slab", "st_equity") if policy.slab_rate > policy.equity_stcg else (
        "st_equity", "st_slab")
    unused_short = set_off(sum(-min(0.0, gains.get(k, 0.0)) for k in ("st_equity", "st_slab")),
                           short_order + ("lt_other", "lt_equity"))
    unused_long = set_off(sum(-min(0.0, gains.get(k, 0.0)) for k in ("lt_equity", "lt_other")),
                          ("lt_other", "lt_equity"))
    exempt = min(taxable["lt_equity"], policy.ltcg_exemption)
    tax = (taxable["st_equity"] * policy.equity_stcg
           + taxable["st_slab"] * policy.slab_rate
           + taxable["lt_other"] * policy.other_ltcg
           + (taxable["lt_equity"] - exempt) * policy.equity_ltcg
           + max(0.0, gains.get("intraday", 0.0)) * policy.slab_rate)
    return {
        "estimated_tax": round(tax * (1 + policy.cess), 2),
        "exemption_used": exempt,
        "exemption_left": policy.ltcg_exemption - exempt,
        "unused_short_term_loss": unused_short,
        "unused_long_term_loss": unused_long,
    }


def year_summary(sales: list[Sale], metas: dict[str, dict[str, Any]], fy: str,
                 policy: Policy) -> dict[str, Any]:
    gains: dict[str, float] = defaultdict(float)
    per_name: dict[str, float] = defaultdict(float)
    n = 0
    for s in sales:
        if financial_year(s.sell_day) != fy:
            continue
        meta = metas.get(s.id, {})
        gains[bucket(category(meta), s)] += s.gain
        per_name[meta.get("name") or s.id] += s.gain
        n += 1
    return {"financial_year": fy, "sales": n,
            "gains": {k: round(v, 2) for k, v in gains.items()},
            "by_instrument": {k: round(v, 2) for k, v in
                              sorted(per_name.items(), key=lambda kv: kv[1])},
            **estimate_tax(gains, policy)}


def preview_sale(lots: list[Lot], quantity: float, price: float, day: date,
                 cat: str) -> dict[str, Any]:
    """What selling ``quantity`` today would realise, oldest lots first. Changes nothing."""
    left, gains, missing = quantity, defaultdict(float), 0.0
    for lot in lots:
        if left <= 1e-9:
            break
        take = min(left, lot.quantity)
        sale = Sale(lot.id, take, lot.day, day, lot.price, price, intraday=lot.day == day)
        gains[bucket(cat, sale)] += sale.gain
        left -= take
    if left > 1e-6:
        missing = left
    return {"gains": dict(gains), "quantity_without_history": missing}
