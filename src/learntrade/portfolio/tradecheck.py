"""
Before a trade: does it matter, what does it cost, and is it worth waiting?

  * ``check_buy``         what a purchase would do to the whole portfolio: its size in rupees, how
                          much of it you already own in other clothes (overlap), your limits
  * ``check_sell``        tax now, charges, the price of waiting, your own reason for owning it
  * ``price_of_waiting``  for lots close to long-term status: the tax saved by waiting, and how far
                          the price could fall before waiting stops being worth it
  * ``room_to_add``       how much your own limits leave open, holding by holding

None of this says whether a price will rise. It measures what a decision does if you make it.
"""

from __future__ import annotations

import math
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from learntrade.data.freshness import day_text
from learntrade.data.store import PITStore
from learntrade.portfolio import thesis
from learntrade.portfolio.advisor import checks, trade_cost
from learntrade.portfolio.journal import find_instrument
from learntrade.portfolio.state import State, attach, rupees
from learntrade.portfolio.tax import (
    Lot,
    Sale,
    bucket,
    category,
    estimate_tax,
    financial_year,
    long_term_from,
    preview_sale,
    year_summary,
)

MOVE = 0.20                       # the "what if it moves 20%" yardstick
SMALL, LARGE = 0.005, 0.02        # effect of that move on the whole portfolio
MIN_DAYS = 60
TINY = 0.02                       # a holding under 2% of the portfolio hardly shows
_DP_NOTE = ("Charges come from the exchange's cost model. Your broker's fixed depository charge "
            "(about ₹15 per stock on each day you sell) is not included.")


def _total(state: State) -> float:
    return sum(r["value"] for r in state.rows() if r.get("value"))


def _held(state: State, iid: str) -> dict[str, float]:
    rows = [r for r in state.rows() if r.get("id") == iid and r.get("value")]
    quantity = sum(r["quantity"] for r in rows)
    invested = sum(r["invested"] or 0.0 for r in rows)
    return {"quantity": quantity, "value": sum(r["value"] for r in rows),
            "invested": invested, "average": invested / quantity if quantity and invested else 0.0}


def _price(state: State, iid: str) -> float:
    row = next((r for r in state.rows() if r.get("id") == iid and r.get("price")), None)
    if row is None and iid not in state.prices:
        raise ValueError(f"No price is stored for {state.info[iid]['name']}. Update prices first.")
    return row["price"] if row else state.prices[iid].closes[-1]


def _price_day(state: State, iid: str) -> date | None:
    """The day ``_price`` is from; None when it is the broker file's own price."""
    row = next((r for r in state.rows() if r.get("id") == iid and r.get("price")), None)
    if row:
        return date.fromisoformat(row["price_date"]) if row.get("price_date") else None
    return state.prices[iid].days[-1]


# ── Tax on a sale ────────────────────────────────────────────────────────────

def _year_gains(state: State, day: date) -> dict[str, float]:
    return year_summary(state.sales, state.info, financial_year(day), state.policy)["gains"]


def _extra_tax(state: State, base: dict[str, float], gains: dict[str, float]) -> float:
    """Tax added by ``gains`` on top of what the year already holds."""
    after = dict(base)
    for k, v in gains.items():
        after[k] = after.get(k, 0.0) + v
    return (estimate_tax(after, state.policy)["estimated_tax"]
            - estimate_tax(base, state.policy)["estimated_tax"])


def _fell_more_than(state: State, iid: str, fall: float, days: int) -> dict[str, Any] | None:
    """How often this price ended a stretch of ``days`` lower by more than ``fall``, in the past."""
    closes = state.prices[iid].closes if iid in state.prices else []
    n = max(1, round(days * 252 / 365))
    if len(closes) - n < MIN_DAYS:
        return None
    p = np.array(closes)
    moves = p[n:] / p[:-n] - 1
    return {"share_of_periods": round(float((moves < -fall).mean()), 3),
            "periods": len(moves), "from": state.prices[iid].days[0].isoformat()}


def _first_sold(lots: list[Lot], quantity: float | None) -> list[Lot]:
    """The lots a sale of ``quantity`` would use, oldest first; all of them for None."""
    if quantity is None:
        return lots
    out, left = [], quantity
    for lot in lots:
        if left <= 1e-9:
            break
        out.append(replace(lot, quantity=min(lot.quantity, left)))
        left -= lot.quantity
    return out


def price_of_waiting(state: State, iid: str | None = None,
                     quantity: float | None = None) -> dict[str, Any]:
    """Every lot in profit that is still short term, soonest first. ``quantity`` limits it to the
    shares of ``iid`` that a sale of that size would use."""
    today, p = state.now.date(), state.policy
    base_now = _year_gains(state, today)
    out: list[dict[str, Any]] = []
    for key, lots in state.lots.items():
        if (iid and key != iid) or _held(state, key)["quantity"] <= 0:
            continue
        meta, price = state.info.get(key, {}), _price(state, key)
        cat = category(meta)
        for lot in _first_sold(lots, quantity):
            edge = long_term_from(cat, lot.day) if cat != "unknown" else None
            if edge is None or today > edge or lot.price >= price:
                continue
            free = edge + timedelta(days=1)
            gain = lot.quantity * (price - lot.price)
            now_kind = bucket(cat, Sale(key, lot.quantity, lot.day, today, lot.price, price))
            later_kind = bucket(cat, Sale(key, lot.quantity, lot.day, free, lot.price, price))
            same_year = financial_year(free) == financial_year(today)
            base_later = base_now if same_year else {}
            tax_now = _extra_tax(state, base_now, {now_kind: gain})
            tax_later = _extra_tax(state, base_later, {later_kind: gain})
            if tax_now - tax_later < 1:
                continue

            def left_later(at: float, lot: Any = lot, base: dict[str, float] = base_later,
                           kind: str = later_kind) -> float:
                return lot.quantity * at - _extra_tax(state, base,
                                                      {kind: lot.quantity * (at - lot.price)})

            target, low, high = lot.quantity * price - tax_now, 0.0, price
            for _ in range(60):
                mid = (low + high) / 2
                low, high = (mid, high) if left_later(mid) < target else (low, mid)
            fall, days = 1 - high / price, (free - today).days
            out.append({
                "id": key, "name": meta.get("name") or key, "bought": lot.day.isoformat(),
                "quantity": round(lot.quantity, 3), "price": round(price, 2),
                "gain": round(gain, 2), "long_term_from": free.isoformat(), "days_to_wait": days,
                "tax_now": round(tax_now, 2), "tax_after_waiting": round(tax_later, 2),
                "saved_by_waiting": round(tax_now - tax_later, 2),
                "break_even_price": round(high, 2), "break_even_fall": round(fall, 4),
                "past_falls_bigger_than_that": _fell_more_than(state, key, fall, days),
                "next_financial_year": not same_year,
            })
    out.sort(key=lambda x: x["days_to_wait"])
    notes = ["Waiting pays only if the price stays above the break-even price. The share of past "
             "periods is this price's own history, not a forecast.",
             "Selling always uses your oldest shares first, so a lot counts once the older ones "
             "are sold. Each lot is worked out on its own, so several lots sold together can use up "
             "the yearly exemption. Tax is an estimate."]
    if any(x["next_financial_year"] for x in out):
        notes.append("Where the wait runs past 31 March, next year's exemption is assumed unused.")
    if not state.txns:
        notes = ["This needs your purchase dates: import your Zerodha Console tradebook."]
    elif not out:
        notes = ["No lot would save tax by waiting right now."]
    return {"available": bool(state.txns), "lots": out, "ltcg_exemption": p.ltcg_exemption,
            "notes": notes}


# ── How things move together ─────────────────────────────────────────────────

def _returns(state: State, ids: list[str], days: int = 366) -> tuple[list[str], np.ndarray]:
    """Daily returns over the last year on days all the ids have a price. Ids with under half
    of the longest history are dropped."""
    since = state.now.date() - timedelta(days=days)
    have = {i: [d for d in state.prices[i].days if d >= since] for i in ids if i in state.prices}
    longest = max((len(v) for v in have.values()), default=0)
    keep = [i for i, v in have.items() if len(v) >= max(MIN_DAYS, longest / 2)]
    if not keep:
        return [], np.empty((0, 0))
    start = max(have[i][0] for i in keep)
    end = min(have[i][-1] for i in keep)
    axis = sorted({d for i in keep for d in have[i] if start <= d <= end})
    # A day counts when at least half the ids traded; the rest carry the last price forward.
    traded = {i: set(have[i]) for i in keep}
    axis = [d for d in axis if sum(d in traded[i] for i in keep) * 2 >= len(keep)]
    if len(axis) < MIN_DAYS:
        return [], np.empty((0, 0))
    prices = np.array([[state.prices[i].at(d) for i in keep] for d in axis], dtype=float)
    return keep, prices[1:] / prices[:-1] - 1


def _overlap(state: State, iid: str) -> dict[str, Any] | None:
    """How much of this instrument's daily movement is shared with what is already owned."""
    weights: dict[str, float] = {}
    for r in state.rows():
        if r.get("id") and r.get("value") and r["id"] != iid:
            weights[r["id"]] = weights.get(r["id"], 0.0) + r["value"]
    ids, moves = _returns(state, [iid, *weights])
    if iid not in ids or len(ids) < 2:
        return None
    mine = moves[:, ids.index(iid)]

    def shared(group: list[str]) -> float | None:
        cols = [i for i in group if i in ids]
        if not cols:
            return None
        w = np.array([weights[i] for i in cols])
        blend = moves[:, [ids.index(i) for i in cols]] @ (w / w.sum())
        if blend.std() == 0 or mine.std() == 0:
            return None
        return float(np.corrcoef(mine, blend)[0, 1])

    kinds = {i: state.info.get(i, {}) for i in weights}
    funds = shared([i for i in weights if kinds[i].get("kind") == "fund"
                    and kinds[i].get("asset_class") == "Equity funds"])
    pairs = sorted(((shared([i]) or 0.0, i) for i in weights if i in ids), reverse=True)[:3]
    everything = shared(list(weights))

    def view(corr: float | None) -> dict[str, float] | None:
        if corr is None:
            return None
        return {"correlation": round(corr, 2),
                "shared_movement": round(corr ** 2, 2) if corr > 0 else 0.0}

    return {"days": len(mine), "with_everything_you_own": view(everything),
            "with_your_equity_funds": view(funds),
            "closest": [{"name": kinds[i].get("name") or i, "correlation": round(c, 2)}
                        for c, i in pairs]}


def _volatility(state: State, values: dict[str, float]) -> float | None:
    ids, moves = _returns(state, list(values))
    if not ids:
        return None
    w = np.array([values[i] for i in ids])
    return float((moves @ (w / w.sum())).std(ddof=1) * math.sqrt(252))


# ── Buying ───────────────────────────────────────────────────────────────────

def _size_words(effect: float) -> str:
    if effect < SMALL:
        return "too small to change your total much"
    return "big enough to notice" if effect < LARGE else "large for your portfolio"


def check_buy(store: PITStore, data_dir: Path, state: State, symbol: str, amount: float,
              download: bool = False) -> dict[str, Any]:
    """What putting ``amount`` rupees of new money into ``symbol`` does to the whole portfolio."""
    if not amount or amount <= 0:
        raise ValueError("Give the amount in rupees.")
    iid = attach(store, data_dir, state, symbol, download)
    p, meta, price = state.policy, state.info[iid], _price(state, iid)
    quantity = amount / price
    if meta["kind"] != "fund":
        quantity = float(math.floor(quantity + 1e-9))
        if quantity < 1:
            raise ValueError(f"One share of {meta['name']} costs about {rupees(price)}, more than "
                             f"{rupees(amount)}.")
    spend = quantity * price
    held, total = _held(state, iid), _total(state)
    after, total_after = held["value"] + spend, total + spend
    weight = after / total_after
    effect = MOVE * weight

    limits = []
    if meta["kind"] == "stock":
        limits.append({"limit": "one stock", "now": round(held["value"] / total, 4) if total else 0,
                       "after": round(weight, 4), "max": p.max_stock,
                       "over": weight > p.max_stock})
        stocks = [r for r in state.rows() if r["kind"] == "stock" and r.get("value")]
        base = sum(r["value"] for r in stocks)
        sector = meta.get("sector")
        if sector:
            mine = sum(r["value"] for r in stocks if r.get("sector") == sector)
            share = (mine + spend) / (base + spend)
            limits.append({"limit": f"{sector} among your stocks",
                           "now": round(mine / base, 4) if base else 0,
                           "after": round(share, 4), "max": p.max_sector,
                           "over": share > p.max_sector})

    values: dict[str, float] = {}
    for r in state.rows():
        if r.get("id") and r.get("value"):
            values[r["id"]] = values.get(r["id"], 0.0) + r["value"]
    swing_before = _volatility(state, values) if values else None
    swing_after = _volatility(state, {**values, iid: after})
    overlap = _overlap(state, iid)
    cost = trade_cost("buy", iid, quantity, price)

    day = _price_day(state, iid)
    at = f"₹{price:,.2f}" + (f", the price on {day_text(day)}" if day else "")
    facts = [f"{rupees(spend)} buys {quantity:g} at about {at}. It would be {weight:.1%} of "
             "your portfolio" + (f", up from {held['value'] / total:.1%}." if held["value"] else "."),
             f"If it then rose or fell 20%, your total would move by about "
             f"{rupees(MOVE * after)} ({effect:.1%}): {_size_words(effect)}."]
    funds = (overlap or {}).get("with_your_equity_funds")
    every = (overlap or {}).get("with_everything_you_own")
    best = funds or every
    if best:
        what = "the equity funds you own" if funds else "what you already own"
        facts.append(f"About {best['shared_movement']:.0%} of its day-to-day movement over the "
                     f"last year was shared with {what}."
                     + (" It would mostly add more of the same." if best["shared_movement"] >= 0.5
                        else " It has moved fairly independently." if best["shared_movement"] < 0.2
                        else ""))
    for x in limits:
        if x["over"]:
            whose = "your own" if p.set_by_user else "the built-in starting"
            facts.append(f"That is over {whose} limit for {x['limit']}: {x['after']:.0%} against "
                         f"{x['max']:.0%}.")
    notes = ["Assumes new money, not money from selling something else. Measured from past prices; "
             "it says nothing about where the price goes next."]
    if overlap is None:
        notes.append("Too little price history to measure overlap.")
    if meta["kind"] == "stock" and not meta.get("sector"):
        notes.append("Its sector is not known, so the sector limit was not checked.")
    return {
        "id": iid, "name": meta["name"], "price": round(price, 2),
        "price_date": day.isoformat() if day else None,
        "quantity": quantity, "amount": round(spend, 2),
        "already_held": round(held["value"], 2), "weight_after": round(weight, 4),
        "if_it_moves_20_percent": {"rupees": round(MOVE * after, 2), "of_total": round(effect, 4),
                                   "size": _size_words(effect)},
        "overlap": overlap, "limits": limits, "limits_set_by_user": p.set_by_user,
        "yearly_swing": {"before": round(swing_before, 4) if swing_before else None,
                         "after": round(swing_after, 4) if swing_after else None},
        "estimated_charges": round(cost, 2) if cost is not None else None,
        "facts": facts, "notes": notes,
    }


# ── Selling ──────────────────────────────────────────────────────────────────

def _tax_range(state: State, iid: str, quantity: float, price: float, average: float,
               day: date) -> dict[str, Any] | None:
    """Tax if every unit were short term, and if every unit were long term. For when the
    purchase dates are not known."""
    cat = category(state.info.get(iid, {}))
    kinds = {"equity": ("st_equity", "lt_equity"), "listed_other": ("st_slab", "lt_other"),
             "unlisted_other": ("st_slab", "lt_other"), "debt": ("st_slab", "st_slab")}.get(cat)
    if not kinds or not average:
        return None
    gain, base = quantity * (price - average), _year_gains(state, day)
    short, long = (round(max(0.0, _extra_tax(state, base, {k: gain})), 2) for k in kinds)
    return {"gain": round(gain, 2), "if_held_under_a_year": short, "if_held_longer": long}


def check_sell(store: PITStore, data_dir: Path, state: State, symbol: str,
               quantity: float | None = None) -> dict[str, Any]:
    """What selling ``quantity`` (default: all of it) costs and changes."""
    iid = find_instrument(symbol, state.holdings)
    held = _held(state, iid)
    if held["quantity"] <= 0:
        raise ValueError(f"You do not hold {state.info.get(iid, {}).get('name') or symbol}.")
    quantity = held["quantity"] if quantity is None else float(quantity)
    if quantity <= 0 or quantity > held["quantity"] * 1.0001:
        raise ValueError(f"You hold {held['quantity']:g}; give a quantity up to that.")
    meta, price, today = state.info[iid], _price(state, iid), state.now.date()
    proceeds, total = quantity * price, _total(state)

    preview = preview_sale(state.lots.get(iid, []), quantity, price, today, category(meta))
    tax = estimate = None
    if preview["quantity_without_history"] <= 1e-6 and "unknown" not in preview["gains"]:
        tax = round(_extra_tax(state, _year_gains(state, today), preview["gains"]), 2)
    else:
        estimate = _tax_range(state, iid, quantity, price, held["average"], today)
    cost = trade_cost("sell", iid, quantity, price)
    waiting = price_of_waiting(state, iid, quantity)["lots"]
    own = next((e for e in thesis.review(store, data_dir, state)["theses"]
                if e["instrument"] == iid), None)
    rules = [i["message"] for i in checks(store, data_dir, state)["items"]
             if i["name"] == meta["name"] and i["rule"] not in ("no_history", "history_mismatch")
             and not i["rule"].startswith("thesis_")]

    gain = proceeds - quantity * held["average"] if held["average"] else None
    day = _price_day(state, iid)
    facts = [f"Selling {quantity:g} brings in about {rupees(proceeds)}"
             + (f" at the {day_text(day)} price" if day else "")
             + (f", {'a gain' if gain >= 0 else 'a loss'} of {rupees(abs(gain))} on what you paid."
                if gain is not None else ".")]
    if tax is not None:
        facts.append(f"It would add about {rupees(tax)} to this year's tax." if tax >= 1 else
                     "It would add no tax this year." if tax > -1 else
                     f"The loss would cut this year's tax by about {rupees(-tax)}.")
    elif estimate:
        a, b = estimate["if_held_under_a_year"], estimate["if_held_longer"]
        facts.append("It would add no tax: you would be selling at a loss."
                     if estimate["gain"] <= 0 else
                     f"Tax depends on when you bought: about {rupees(a)} if under a year ago, "
                     f"{rupees(b)} if longer. Import your tradebook for the exact figure.")
    for x in waiting[:2]:
        facts.append(f"{x['quantity']:g} of these, bought on {x['bought']}, "
                     f"{'turns' if x['quantity'] == 1 else 'turn'} long term in "
                     f"{x['days_to_wait']} days. Waiting saves about {rupees(x['saved_by_waiting'])} "
                     f"in tax, unless the price falls more than {x['break_even_fall']:.1%} first.")
    share = held["value"] / total if total else 0.0
    left = (held["value"] - proceeds) / (total - proceeds) if total - proceeds > 1 else 0.0
    facts.append(f"It is {share:.1%} of your portfolio now"
                 + (f" and would be {left:.1%} after." if left > 0.0005 else "."))
    if own:
        broken = [c["text"] for c in own["conditions"] if c["state"] == "broken"]
        why = own["why"] if own["why"][-1:] in ".!?" else own["why"] + "."
        facts.append(f"You own it because: {why} "
                     + (f"That reason has broken: {' '.join(broken)}" if broken else
                        "None of the conditions you set has been met."
                        if own["conditions"] else "Only you can judge whether that still holds."))
    notes = [_DP_NOTE] if meta["kind"] != "fund" else ["Fund exit loads are not included."]
    if not own:
        notes.append("You have not written down why you own it, so that could not be checked.")
    return {
        "id": iid, "name": meta["name"], "quantity": quantity, "of_held": held["quantity"],
        "price": round(price, 2), "price_date": day.isoformat() if day else None,
        "proceeds": round(proceeds, 2),
        "gain": round(gain, 2) if gain is not None else None,
        "estimated_tax": tax, "tax_range_without_dates": estimate,
        "estimated_charges": round(cost, 2) if cost is not None else None,
        "weight_now": round(share, 4), "weight_after": round(left, 4),
        "waiting": waiting, "waiting_covers": "only the shares this sale would use, oldest first",
        "thesis": own, "your_rules_say": rules,
        "facts": facts, "notes": notes,
    }


# ── What can I add? ──────────────────────────────────────────────────────────

def room_to_add(state: State, new_cash: float = 0.0) -> dict[str, Any]:
    """Rupees each stock can take before one of your own limits is hit, and what is under target."""
    p, rows = state.policy, [r for r in state.rows() if r.get("value")]
    if not rows:
        raise ValueError("No holdings yet: sync from Kite or import a file.")
    total = sum(r["value"] for r in rows)
    stocks = [r for r in rows if r["kind"] == "stock"]
    base = sum(r["value"] for r in stocks)

    def room(value: float, whole: float, limit: float) -> float:
        return math.inf if limit >= 1 else max(0.0, (limit * whole - value) / (1 - limit))

    whose = "your" if p.set_by_user else "the built-in"
    small = sum(r["value"] for r in stocks if r.get("size") in ("small", "mid"))
    out = []
    for r in stocks:
        options = [(room(r["value"], total, p.max_stock), 
                    f"{whose} {p.max_stock:.0%} limit for one stock")]
        if r.get("sector"):
            mine = sum(x["value"] for x in stocks if x.get("sector") == r["sector"])
            options.append((room(mine, base, p.max_sector),
                            f"{whose} {p.max_sector:.0%} limit for {r['sector']}"))
        if r.get("size") in ("small", "mid"):
            options.append((room(small, base, p.max_small_mid),
                            f"{whose} {p.max_small_mid:.0%} limit for small and mid-size companies"))
        amount, why = min(options)
        out.append({"id": r["id"], "name": r["name"], "weight": round(r["weight"], 4),
                    "sector": r.get("sector"), "size": r.get("size"),
                    "room": None if amount == math.inf else round(amount), "held_back_by": why})
    out.sort(key=lambda x: -(x["room"] if x["room"] is not None else math.inf))

    classes: dict[str, float] = {}
    for r in rows:
        classes[r["asset_class"]] = classes.get(r["asset_class"], 0.0) + r["value"]
    whole = total + max(0.0, new_cash)
    under = [{"asset_class": c, "now": round(classes.get(c, 0.0) / total, 4), "target": t,
              "rupees_short": round(t * whole - classes.get(c, 0.0))}
             for c, t in p.targets.items() if t * whole - classes.get(c, 0.0) >= 1]
    tiny = [r["name"] for r in stocks if r["weight"] < TINY]
    notes = ["Room is what the limits still allow. It is not a suggestion to buy: LearnTrade "
             "has no tested evidence about which of these will do better."]
    if not p.targets:
        notes.append("You have not set a target mix, so it cannot say which kind of asset is short. "
                     "Add [targets] to policy.toml.")
    if not p.set_by_user:
        notes.append("You have not set your own limits yet, so built-in starting points are used.")
    return {"portfolio_value": round(total), "limits_set_by_user": p.set_by_user, "stocks": out,
            "full": [x["name"] for x in out if x["room"] == 0],
            "under_target": sorted(under, key=lambda x: -x["rupees_short"]),
            "holdings_under_2_percent": tiny, "notes": notes}
