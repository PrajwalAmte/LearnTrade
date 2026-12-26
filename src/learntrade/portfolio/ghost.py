"""
The ghost portfolio: you against the you who did nothing.

Every share you sold is kept alive and valued today, next to the money you got for it. The same
replay is run for three habits people rarely see in rupees:

  * selling at a profit, and selling at a loss
  * buying more of something after it fell below your average cost (averaging down)
  * keeping something that has been below its cost for more than half a year

Money does not sit still, so each habit is also compared with the same money in the Nifty 50
from the same day. That comparison is the ``effect``: positive means the habit did better than
simply holding (for a sale) or than the index (for a purchase), negative means it cost you.

This is hindsight. It says what happened over these dates, not what the next trade will do, and
with few trades it is mostly luck. Taxes and charges are left out.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import date
from statistics import median
from typing import Any

from learntrade.portfolio.ledger import Txn
from learntrade.portfolio.state import NIFTY50, State, rupees
from learntrade.portfolio.tax import match_lots

FEW = 20                 # fewer trades than this: the note says it could be luck
STALE_DAYS = 10          # no price this close to the comparison date: probably delisted
LOSER_DAYS = 180
LOWER = 0.98             # "below your average cost" means at least 2% below it


class _Replay:
    def __init__(self, state: State) -> None:
        self.state = state
        self.index = state.prices.get(NIFTY50)
        today = state.now.date()
        # Shares and index are valued on the same day, the newest one both can have.
        self.day = min(today, self.index.days[-1]) if self.index else today
        self.excluded: dict[str, str] = {}

    def name(self, iid: str) -> str:
        return self.state.info.get(iid, {}).get("name") or iid

    def price(self, iid: str) -> float | None:
        s = self.state.prices.get(iid)
        if s is None or not s.days:
            self.excluded[iid] = "no price history"
            return None
        last = max((d for d in s.days if d <= self.day), default=None)
        if last is None or (self.day - last).days > STALE_DAYS:
            self.excluded[iid] = "no recent price (delisted, merged or renamed?)"
            return None
        return s.at(self.day)

    def in_index(self, day: date, amount: float) -> float | None:
        """What ``amount`` put into the Nifty 50 on ``day`` is worth on the comparison day."""
        start = self.index.at(day) if self.index else None
        return amount * self.index.at(self.day) / start if start else None

    def dividends(self, iid: str, quantity: float, after: date) -> float:
        return sum(quantity * amount for i, ex, amount in self.state.dividends
                   if i == iid and after < ex <= self.day)


def _group(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Totals for one habit. The index column only counts when every row has it."""
    have_index = bool(rows) and all(r["in_nifty50"] is not None for r in rows)
    return {
        "count": len(rows),
        "money": round(sum(r["money"] for r in rows), 2),
        "worth_now": round(sum(r["worth_now"] for r in rows), 2),
        "in_nifty50": round(sum(r["in_nifty50"] for r in rows), 2) if have_index else None,
        "effect": round(sum(r["effect"] for r in rows), 2) if have_index else None,
        "few": len(rows) < FEW,
    }


def _sales(rp: _Replay) -> list[dict[str, Any]]:
    sales, _lots, unmatched = match_lots(rp.state.txns)
    raw = [(s.id, s.quantity, s.sell_price, s.sell_day, s.buy_price, s.buy_day)
           for s in sales if not s.intraday]
    raw += [(u["id"], u["quantity"], u["price"], date.fromisoformat(u["day"]), None, None)
            for u in unmatched]
    merged: dict[tuple[str, date, bool | None], dict[str, Any]] = {}
    for iid, qty, got, sold, paid, bought in raw:
        now = rp.price(iid)
        if now is None or sold >= rp.day:
            continue
        profit = None if paid is None else got > paid
        r = merged.setdefault((iid, sold, profit), {
            "id": iid, "name": rp.name(iid), "day": sold.isoformat(), "at_profit": profit,
            "quantity": 0.0, "money": 0.0, "worth_now": 0.0, "dividends_missed": 0.0,
            "held": []})
        r["quantity"] += qty
        r["money"] += qty * got
        r["worth_now"] += qty * now
        r["dividends_missed"] += rp.dividends(iid, qty, sold)
        if bought:
            r["held"].append((sold - bought).days)
    out = []
    for (_iid, sold, _p), r in merged.items():
        held = r.pop("held")
        r["days_held"] = round(median(held)) if held else None
        r["in_nifty50"] = rp.in_index(sold, r["money"])
        # Selling helped when the money, left in the index, beats the shares you let go.
        r["effect"] = None if r["in_nifty50"] is None else r["in_nifty50"] - r["worth_now"]
        out.append(r)
    return out


def _listed(rp: _Replay, iid: str) -> bool:
    return rp.state.info.get(iid, {}).get("kind") in ("stock", "etf")


def _purchases(rp: _Replay) -> dict[str, list[dict[str, Any]]]:
    """Buys of shares and ETFs, by whether they lowered the average cost. Each is followed to
    today as if kept, so a later sale does not change the verdict on the purchase."""
    qty: dict[str, float] = defaultdict(float)
    cost: dict[str, float] = defaultdict(float)
    out: dict[str, list[dict[str, Any]]] = {"lower": [], "other": []}
    days: dict[tuple[date, str], list[Txn]] = defaultdict(list)
    for t in rp.state.txns:
        if _listed(rp, t.id) and t.source != "bonus":
            days[(t.day, t.id)].append(t)
    for (day, iid), group in sorted(days.items()):
        bought = sum(t.quantity for t in group if t.side == "BUY")
        paid = sum(t.quantity * t.price for t in group if t.side == "BUY")
        sold = sum(t.quantity for t in group if t.side == "SELL")
        before, average = qty[iid], cost[iid] / qty[iid] if qty[iid] > 1e-9 else None
        kept = bought - min(bought, sold)              # same-day round trips are not a purchase
        now = rp.price(iid) if kept > 1e-9 and day < rp.day else None
        if now is not None:
            price = paid / bought
            money = kept * price
            index = rp.in_index(day, money)
            lower = average is not None and price < LOWER * average
            out["lower" if lower else "other"].append({
                "id": iid, "name": rp.name(iid), "day": day.isoformat(), "money": money,
                "worth_now": kept * now, "in_nifty50": index,
                "effect": None if index is None else kept * now - index})
        qty[iid] = max(0.0, before + bought - sold)
        base = cost[iid] + paid
        held = before + bought
        cost[iid] = base * qty[iid] / held if held > 1e-9 else 0.0
    return out


def _losers_kept(rp: _Replay) -> list[dict[str, Any]]:
    _sold, lots, _u = match_lots(rp.state.txns)
    out = []
    for iid, group in lots.items():
        now = rp.price(iid) if _listed(rp, iid) else None
        if now is None:
            continue
        for lot in group:
            if lot.price <= now or (rp.day - lot.day).days < LOSER_DAYS:
                continue
            money = lot.quantity * lot.price
            index = rp.in_index(lot.day, money)
            out.append({"id": iid, "name": rp.name(iid), "day": lot.day.isoformat(),
                        "money": money, "worth_now": lot.quantity * now, "in_nifty50": index,
                        "effect": None if index is None else lot.quantity * now - index})
    return out


def _sentence(kind: str, g: dict[str, Any]) -> str:
    """One plain sentence for a habit; the numbers are the group's own."""
    n, money, now = g["count"], rupees(g["money"]), rupees(g["worth_now"])
    times = f"{n} time" + ("" if n == 1 else "s")
    if kind in ("winners", "losers"):
        out = (f"You sold at a {'profit' if kind == 'winners' else 'loss'} {times} and received "
               f"{money}. Those shares would be worth {now} today.")
        better, worse = "Selling left you {} better off", "Selling cost you {}"
        tail = " compared with keeping them, counting what the money would have made in the Nifty 50."
    elif kind == "averaging":
        out = (f"After a fall you bought more, {times}, putting in {money}. "
               f"Those shares are worth {now} today.")
        better, worse = "That did {} better", "That did {} worse"
        tail = " than the same money in the Nifty 50."
    else:
        lots = "1 purchase" if n == 1 else f"{n} purchases"
        out = (f"{lots} from over {LOSER_DAYS} days ago {'is' if n == 1 else 'are'} still below "
               f"cost: {money} went in, "
               f"worth {now} today.")
        better, worse = "That is {} better", "That is {} worse"
        tail = " than the same money in the Nifty 50."
    if g["effect"] is None:
        return out
    return f"{out} {(better if g['effect'] >= 0 else worse).format(rupees(abs(g['effect'])))}{tail}"


_LABELS = {"winners": "Selling at a profit", "losers": "Selling at a loss",
           "averaging": "Buying more after a fall", "kept_losers": "Keeping losers"}


def ghost(state: State) -> dict[str, Any]:
    """The replay. ``available`` is False (with the reason) without a trade history."""
    if not state.txns:
        return {"available": False, "reason": "This replays your past trades, so it needs your "
                "Zerodha Console tradebook (Console > Reports > Tradebook, one file per year)."}
    rp = _Replay(state)
    sales = _sales(rp)
    buys = _purchases(rp)
    kept = _losers_kept(rp)
    groups = {"winners": [s for s in sales if s["at_profit"] is True],
              "losers": [s for s in sales if s["at_profit"] is False],
              "averaging": buys["lower"], "kept_losers": kept}

    habits = []
    for key, rows in groups.items():
        if rows:
            g = _group(rows)
            habits.append({"habit": key, "label": _LABELS[key], **g, "sentence": _sentence(key, g)})
    sold = _group(sales)
    sold["dividends_missed"] = round(sum(s["dividends_missed"] for s in sales), 2)
    held = {k: [s["days_held"] for s in groups[k] if s["days_held"] is not None]
            for k in ("winners", "losers")}
    sold["days_held"] = {k: round(median(v)) if v else None for k, v in held.items()}

    notes = ["Hindsight over these dates only: a habit that cost you here may not next time. "
             "Taxes and charges are left out, and dividends are listed but not added.",
             "The habits overlap (a purchase after a fall can also be a loser you still hold), "
             "so do not add them up."]
    if any(h["few"] for h in habits):
        notes.insert(0, f"Habits with fewer than {FEW} trades are mostly luck so far.")
    today = state.now.date()
    if rp.index is None:
        notes.append("No Nifty 50 prices are stored, so only the first half of the comparison is "
                     "shown. Update prices.")
    elif (today - rp.day).days > 7:
        notes.append(f"Valued on {rp.day.isoformat()}, the newest Nifty price stored. Update prices.")
    if state.reconciliation and any(r["status"] != "matched" for r in state.reconciliation):
        notes.append("Your trade history does not fully match your holdings, so some trades may "
                     "be missing here.")

    def tidy(s: dict[str, Any]) -> dict[str, Any]:
        return {k: round(v, 2) if isinstance(v, float) else v for k, v in s.items()}

    ranked = sorted((s for s in sales if s["effect"] is not None), key=lambda s: s["effect"])
    return {
        "available": True, "as_of": rp.day.isoformat(),
        "since": min(t.day for t in state.txns).isoformat(),
        "sold": sold, "habits": habits,
        "other_purchases": _group(buys["other"]) if buys["other"] else None,
        "costliest_sales": [tidy(s) for s in ranked[:5] if s["effect"] < 0],
        "best_sales": [tidy(s) for s in reversed(ranked[-5:]) if s["effect"] > 0],
        "excluded": [{"name": rp.name(i), "why": why} for i, why in sorted(rp.excluded.items())],
        "notes": notes,
    }
