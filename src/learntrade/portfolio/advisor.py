"""
Decision support from the user's own rules: what needs attention, what a move back to the
targets would cost in tax and charges, and the year's capital-gains position.

Nothing here forecasts a price or picks a security. Every figure follows from the holdings, the
trade history and the limits in the policy.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Iterator
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from learntrade.core.types import InstrumentId
from learntrade.data.store import PITStore, by_stock
from learntrade.portfolio import journal, thesis
from learntrade.portfolio.book import portfolio_dir
from learntrade.portfolio.state import State
from learntrade.portfolio.tax import (
    Sale,
    bucket,
    category,
    estimate_tax,
    financial_year,
    long_term_from,
    preview_sale,
    year_summary,
)

_TRADED = ("stock", "etf")


def _priced(state: State) -> list[dict[str, Any]]:
    return [r for r in state.rows() if r.get("value")]


# ── Tax ──────────────────────────────────────────────────────────────────────

def tax_report(state: State, fy: str | None = None) -> dict[str, Any]:
    today = state.now.date()
    fy = fy or financial_year(today)
    out = year_summary(state.sales, state.info, fy, state.policy)

    price = {r["id"]: r["price"] for r in state.rows() if r.get("id") and r.get("price")}
    unrealised: dict[str, float] = defaultdict(float)
    soon: list[dict[str, Any]] = []
    losses: list[dict[str, Any]] = []
    for iid, lots in state.lots.items():
        px = price.get(iid)
        if px is None:
            continue
        meta = state.info.get(iid, {})
        cat, name, loss = category(meta), meta.get("name") or iid, 0.0
        for lot in lots:
            sale = Sale(iid, lot.quantity, lot.day, today, lot.price, px)
            unrealised[bucket(cat, sale)] += sale.gain
            loss += min(0.0, sale.gain)
            edge = long_term_from(cat, lot.day) if cat != "unknown" else None
            if edge and today <= edge <= today + timedelta(days=60) and sale.gain > 0:
                soon.append({"name": name, "quantity": round(lot.quantity, 3),
                             "gain": round(sale.gain, 2),
                             "long_term_on": (edge + timedelta(days=1)).isoformat()})
        if loss < -1:
            losses.append({"name": name, "unrealised_loss": round(loss, 2)})

    out["unrealised"] = {k: round(v, 2) for k, v in unrealised.items()}
    out["turning_long_term_soon"] = sorted(soon, key=lambda x: x["long_term_on"])
    out["lots_at_a_loss"] = sorted(losses, key=lambda x: x["unrealised_loss"])
    out["history_complete"] = not state.unmatched and all(
        r["status"] == "matched" for r in state.reconciliation)
    out["notes"] = [
        "Estimate only: charges are not deducted, surcharge and losses carried forward from "
        "earlier years are ignored. Compare with Console's Tax P&L before filing."]
    if not state.trades:
        out["notes"].insert(0, "No trade history: import your tradebook to get tax figures.")
    elif not out["history_complete"]:
        out["notes"].insert(0, "The trade history does not fully match your holdings, so these "
                               "figures are incomplete.")
    if state.unmatched:
        out["sales_without_a_recorded_buy"] = [
            {**u, "name": state.info.get(u["id"], {}).get("name") or u["id"]}
            for u in state.unmatched]
    return out


# ── Checks ───────────────────────────────────────────────────────────────────

def _beside(value: float, limit: float) -> str:
    """The value as a percentage, with a decimal when it would otherwise look equal to the limit."""
    whole = f"{value:.0%}"
    return f"{value:.1%}" if whole == f"{limit:.0%}" else whole


def _zone_alerts(store: PITStore, data_dir: Path, state: State) -> list[dict[str, Any]]:
    from learntrade.quant import zone_backtest
    from learntrade.quant.zones import HISTORY, zones_now

    ids = [r["id"] for r in _priced(state) if r["kind"] in _TRADED and r.get("id")]
    if not ids:
        return []
    frames = by_stock(store.query_bars([InstrumentId(i) for i in ids], as_of=state.now,
                                       since=state.now - HISTORY))
    out: list[dict[str, Any]] = []
    for r in _priced(state):
        frame = frames.get(r.get("id"))
        z = zones_now(frame) if frame is not None else None
        if not z:
            continue
        stats = zone_backtest.load(data_dir, r["id"].split(":")[0])
        for h, label in (("long", "long-term"), ("swing", "swing")):
            hz = z["horizons"].get(h)
            if not hz or hz["state"] not in ("below_stop", "above_sell_zone"):
                continue
            rec = zone_backtest.track_record(stats, h, hz["state"])
            tested = rec["verdict"] if rec else "not tested yet"
            if hz["state"] == "below_stop":
                out.append({"level": "watch", "rule": f"{h}_stop", "name": r["name"],
                            "short": f"below its {label} stop level of {hz['stop']:,.0f}, which "
                                     "comes from past prices and has not been back-tested",
                            "message": f"{r['name']} is below its {label} stop level "
                                       f"({hz['stop']:,.0f}), a level from past prices. Stop "
                                       "levels have not been back-tested."})
            elif h == "long":
                out.append({"level": "info", "rule": "long_sell_zone", "name": r["name"],
                            "record": tested,
                            "message": f"{r['name']} is above its long-term sell zone. "
                                       f"Rule record: {tested}."})
    return out


def checks(store: PITStore, data_dir: Path, state: State, remember: bool = False) -> dict[str, Any]:
    """
    What needs attention today, most urgent first.

    Each item has a level (act, watch or info), the rule and the name it is about, and a message; ``short``
    is the message without its subject, for a line that already names it. ``remember`` records what was
    shown, so that the next call can mark which items are new.
    """
    if not state.analysis:
        return {"items": [], "notes": ["No holdings yet: sync from Kite or import a file."]}
    items = [*_out_of_date(state), *_holding_limits(state), *_mix_limits(state),
             *thesis.alerts(store, data_dir, state), *_zone_alerts(store, data_dir, state),
             *_gaps_in_records(data_dir, state)]

    seen_path = portfolio_dir(data_dir) / "alerts_seen.json"
    try:
        seen = set(json.loads(seen_path.read_text()))
    except (FileNotFoundError, ValueError):
        seen = set()
    for i in items:
        i["new"] = f"{i['rule']}|{i['name']}" not in seen
    if remember:
        seen_path.write_text(json.dumps([f"{i['rule']}|{i['name']}" for i in items]))
    items.sort(key=lambda i: (("act", "watch", "info").index(i["level"]), not i["new"], i["name"]))
    p = state.policy
    return {"items": items, "policy": p.source, "targets_set": bool(p.targets),
            "notes": state.notes + ([] if p.targets else [
                "No target mix set, so only limits are checked. Add [targets] to policy.toml."])}


def _item(level: str, rule: str, name: str, message: str, short: str | None = None) -> dict[str, Any]:
    return {"level": level, "rule": rule, "name": name, "message": message,
            **({"short": short} if short else {})}


def _whose(state: State) -> str:
    return "your" if state.policy.set_by_user else "the built-in"


def _out_of_date(state: State) -> Iterator[dict[str, Any]]:
    imported = str(state.meta.get("imported_at") or "")[:10]
    age = (state.now.date() - date.fromisoformat(imported)).days if imported else 0
    if age > state.policy.stale_after_days:
        yield _item("watch", "stale", "holdings", f"Your holdings were last updated {age} days ago "
                    f"(from {state.meta.get('source')}). Sync from Kite first.",
                    f"Your holdings are from {age} days ago. If you have traded since, sync from Kite "
                    "or replace them with a new file.")
    prices = state.analysis["prices"]
    if prices and prices["stale"]:
        yield _item("watch", "stale_prices", "prices", f"{prices['text']} Update prices to bring the "
                    "values here up to date.")


def _holding_limits(state: State) -> Iterator[dict[str, Any]]:
    """Each holding: its size, its loss and its fall from the year's high."""
    p, whose = state.policy, _whose(state)
    for r in _priced(state):
        name, loss, fall = r["name"], -(r["pnl_pct"] or 0), -(r.get("from_1y_high") or 0)
        if r["kind"] == "stock" and r["weight"] > p.max_stock:
            share = _beside(r["weight"], p.max_stock)
            yield _item("act", "max_stock", name,
                        f"{name} is {share} of the portfolio; {whose} limit is {p.max_stock:.0%}.",
                        f"{share} of the portfolio (limit {p.max_stock:.0%}), so a 20% fall in it would "
                        f"take about {0.2 * r['weight']:.0%} off the total")
        if r["kind"] in _TRADED and loss and loss >= p.max_loss_from_cost:
            below = _beside(loss, p.max_loss_from_cost)
            yield _item("act", "loss_from_cost", name, f"{name} is {below} below your cost; {whose} limit "
                        f"is {p.max_loss_from_cost:.0%}.",
                        f"{below} below your cost (limit {p.max_loss_from_cost:.0%})")
        if r["kind"] in _TRADED and fall and fall >= p.max_fall_from_high:
            yield _item("watch", "fall_from_high", name, f"{name} is {fall:.0%} below its 1-year high.",
                        f"{fall:.0%} below its 1-year high")


def _mix_limits(state: State) -> Iterator[dict[str, Any]]:
    """The whole mix: sectors, small companies, the target mix, and holdings that move together."""
    p, whose, mix = state.policy, _whose(state), state.analysis["allocation"]
    for s in mix["sector"]:
        if s["label"] != "Unknown" and s["weight"] > p.max_sector:
            share = _beside(s["weight"], p.max_sector)
            yield _item("act", "max_sector", s["label"], f"{s['label']} is {share} of your directly held "
                        f"stocks; {whose} limit is {p.max_sector:.0%}.",
                        f"{share} of your directly held stocks (limit {p.max_sector:.0%}), and "
                        f"{s['weight_of_total']:.0%} of everything")
    small_mid = sum(x["weight"] for x in mix["size"] if x["label"].startswith(("Small", "Mid")))
    if small_mid > p.max_small_mid:
        share = _beside(small_mid, p.max_small_mid)
        yield _item("act", "max_small_mid", "small and mid caps", f"Small and mid-size companies are "
                    f"{share} of your stocks; {whose} limit is {p.max_small_mid:.0%}.",
                    f"{share} of your directly held stocks (limit {p.max_small_mid:.0%}); they usually "
                    "swing more than large ones, in both directions")
    have = {x["label"]: x["weight"] for x in mix["asset_class"]}
    for cls in sorted({*p.targets, *have}) if p.targets else ():
        now, target = have.get(cls, 0.0), p.targets.get(cls, 0.0)
        if abs(now - target) > p.band:
            off = (f"{now:.0%}, {abs(now - target) * 100:.0f} points "
                   f"{'above' if now > target else 'below'} your target of {target:.0%}")
            yield _item("act", "target", cls, f"{cls} is {off}.", off)
    for pair in state.analysis["risk"].get("moving_together", [])[:3]:
        yield _item("info", "moving_together", f"{pair['a']} + {pair['b']}",
                    f"{pair['a']} and {pair['b']} moved almost in step over the last year "
                    f"(correlation {pair['correlation']:.2f}).")


def _gaps_in_records(data_dir: Path, state: State) -> Iterator[dict[str, Any]]:
    """Where the trade history does not explain the holdings, and trades without a note."""
    unrecorded = [r["name"] for r in state.reconciliation
                  if r["status"] == "missing_history" and r["in_ledger"] <= 1e-9]
    if unrecorded:
        one = len(unrecorded) == 1
        yield _item("info", "no_history", "trade history",
                    f"{len(unrecorded)} holding{' has' if one else 's have'} no recorded trades, so "
                    f"returns and tax leave {'it' if one else 'them'} out. Import your Console tradebook.")
    for r in state.reconciliation:
        if r["status"] != "matched" and r["name"] not in unrecorded:
            yield _item("info", "history_mismatch", r["name"], f"{r['name']}: you hold {r['held']:g} but "
                        f"the trade history adds up to {r['in_ledger']:g}.")
    for t in journal.unlogged(data_dir, state):
        yield _item("info", "unlogged_trade", t["name"], f"{t['side'].title()} of {t['name']} on "
                    f"{t['day']} has no note in your decision journal.")


# ── Rebalancing ──────────────────────────────────────────────────────────────

def trade_cost(side: str, iid: str, quantity: float, price: float) -> float | None:
    """Estimated charges for one trade; None where they are not known (funds)."""
    from learntrade.markets.costs import compute_trade_cost
    from learntrade.markets.loader import get_pack

    if iid.startswith("AMFI:"):
        return None          # exit loads depend on the scheme
    return compute_trade_cost(side, quantity, price, get_pack(iid.split(":")[0])).total


def rebalance(state: State, new_cash: float = 0.0) -> dict[str, Any]:
    """
    Trims needed to get inside the limits and targets, and where new money would go.

    New money is put to work first: it dilutes overweight positions without any sale or tax.
    Sales are measured against the total including that money, matched against the oldest lots.
    """
    if not state.analysis:
        return {"sells": [], "buys": [], "notes": ["No holdings yet."]}
    p, rows = state.policy, _priced(state)
    current = sum(r["value"] for r in rows)
    total = current + max(0.0, new_cash)
    cut: dict[str, float] = defaultdict(float)          # instrument id -> rupees to sell
    why: dict[str, list[str]] = defaultdict(list)

    def trim(group: list[dict[str, Any]], amount: float, reason: str) -> None:
        for r in sorted(group, key=lambda r: -r["value"]):
            take = min(amount, r["value"] - cut[r["id"]])
            if amount <= 1 or take <= 0:
                continue
            cut[r["id"]] += take
            why[r["id"]].append(reason)
            amount -= take

    tradable = [r for r in rows if r.get("id")]
    for r in tradable:
        if r["kind"] == "stock" and r["value"] > p.max_stock * total:
            trim([r], r["value"] - p.max_stock * total, f"above the {p.max_stock:.0%} stock limit")
    stocks = [r for r in tradable if r["kind"] == "stock"]
    stock_total = sum(r["value"] for r in stocks)
    for sector in sorted({r["sector"] for r in stocks if r.get("sector")}):
        group = [r for r in stocks if r.get("sector") == sector]
        excess = sum(r["value"] - cut[r["id"]] for r in group) - p.max_sector * stock_total
        if excess > 1:
            trim(group, excess, f"{sector} above the {p.max_sector:.0%} sector limit")

    by_class: dict[str, float] = defaultdict(float)
    for r in rows:
        by_class[r["asset_class"]] += r["value"]
    gaps: dict[str, float] = {}
    for cls in set(p.targets) | (set(by_class) if p.targets else set()):
        target = p.targets.get(cls, 0.0)
        over = by_class.get(cls, 0.0) - target * total
        planned = sum(cut[r["id"]] for r in tradable if r["asset_class"] == cls)
        if over > p.band * total and over > planned:
            trim([r for r in tradable if r["asset_class"] == cls], over - planned,
                 f"{cls} above its {target:.0%} target")
        elif over < 0:
            gaps[cls] = -over

    buys: list[dict[str, Any]] = []
    proceeds = sum(cut.values())
    budget = max(0.0, new_cash) + proceeds
    wanted = sum(gaps.values())
    for cls, gap in sorted(gaps.items(), key=lambda kv: -kv[1]):
        amount = gap if wanted <= budget else gap * budget / wanted
        if amount >= 1:
            buys.append({"asset_class": cls, "amount": round(amount),
                         "gap_to_target": round(gap)})

    today = state.now.date()
    fy_gains = year_summary(state.sales, state.info, financial_year(today), p)["gains"]
    running = dict(fy_gains)
    sells: list[dict[str, Any]] = []
    for r in tradable:
        amount = cut.get(r["id"], 0.0)
        if amount <= 0:
            continue
        qty = amount / r["price"]
        qty = math.ceil(qty - 1e-9) if r["kind"] in _TRADED else round(qty, 3)
        qty = min(qty, r["quantity"])
        if qty <= 0:
            continue
        preview = preview_sale(state.lots.get(r["id"], []), qty, r["price"], today,
                               category(state.info.get(r["id"], {})))
        tax = None
        if preview["quantity_without_history"] <= 1e-6 and "unknown" not in preview["gains"]:
            before = estimate_tax(running, p)["estimated_tax"]
            for k, v in preview["gains"].items():
                running[k] = running.get(k, 0.0) + v
            tax = round(estimate_tax(running, p)["estimated_tax"] - before, 2)
        cost = trade_cost("sell", r["id"], qty, r["price"])
        sells.append({"name": r["name"], "id": r["id"], "quantity": qty,
                      "value": round(qty * r["price"]), "why": why[r["id"]],
                      "gain": round(sum(preview["gains"].values()), 2) if tax is not None else None,
                      "estimated_extra_tax": tax,
                      "estimated_charges": round(cost, 2) if cost is not None else None})

    notes = ["A list of what your limits and targets imply, not a recommendation to trade. "
             "Charges are estimates from the market's cost model; fund exit loads are not "
             "included."]
    if any(s["estimated_extra_tax"] is None for s in sells):
        notes.append("Tax is unknown where the trade history does not cover the units sold.")
    if not p.targets:
        notes.append("No target mix set, so only the stock and sector limits drive this.")
    if not sells and not buys:
        notes.append("Nothing to do: you are inside your limits and targets.")
    return {"new_cash": new_cash, "portfolio_value": round(current), "sells": sells,
            "buys": buys, "notes": notes}
