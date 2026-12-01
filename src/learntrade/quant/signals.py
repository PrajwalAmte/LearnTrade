"""
Buy / Hold / Sell calls for each time frame, with the reasons spelled out.

The calls come from plain rules over things that are measured:

  * where the price sits against the buy and sell zones (``zones``)
  * the trend (above or below the 50-day average)
  * the market profile: quality and value percentiles (``profile``)
  * for a stock you own: how much of your portfolio it is, and how far you are from your cost
  * what analysts say, shown beside the call but never changing it

Every call carries the TRACK RECORD of its zone rule from ``zone_backtest``: how often that
situation beat the market in past data. A call whose rule has not beaten an ordinary day is still
shown (it is what the rule says), but labelled "not backed by testing" so nobody mistakes a
zone for a forecast. LearnTrade describes what the rules say; it does not trade and this is not
personal financial advice.
"""

from __future__ import annotations

from typing import Any

from learntrade.quant.zone_backtest import track_record
from learntrade.quant.zones import HORIZONS

OVERWEIGHT = 0.15          # one holding above 15% of the portfolio
DEEP_LOSS = -0.25

# state -> (action if not held, action if held)
_BASE = {
    "in_buy_zone": ("Buy", "Add"),
    "buy_zone_downtrend": ("Wait", "Hold"),
    "between": ("Wait", "Hold"),
    "in_sell_zone": ("Wait", "Trim"),
    "above_sell_zone": ("Wait", "Trim"),
    "below_buy_zone": ("Avoid", "Review"),
    "below_stop": ("Avoid", "Sell"),
}
_MEANING = {
    "Buy": "The price is in the buy zone: the level this rule treats as a good entry.",
    "Add": "The price is in the buy zone, so adding to what you own fits this rule.",
    "Hold": "The price is between the zones: nothing for this rule to do.",
    "Wait": "Not at a good entry for this rule yet.",
    "Trim": "The price is in or above the sell zone: this rule would take some profit.",
    "Sell": "The price is below the stop level: the reason for holding at this level no longer applies.",
    "Review": "Support has broken, so the buy zone is no longer holding. Look at the stop level.",
    "Avoid": "Not a buy for this rule while the price is below its support.",
}


def _money(x: float) -> str:
    return f"{x:,.2f}".rstrip("0").rstrip(".") if abs(x) < 100 else f"{x:,.0f}"


def _horizon_call(h: str, hz: dict[str, Any], trend: str, price: float,
                  position: dict[str, Any] | None, profile: dict[str, Any] | None,
                  stats: dict[str, Any] | None, consensus: dict[str, Any] | None) -> dict[str, Any]:
    held = position is not None
    state = hz["state"]
    action = _BASE.get(state, ("Wait", "Hold"))[1 if held else 0]
    reasons = [f"{hz['state_text']}: price {_money(price)}, buy zone {_money(hz['buy'][0])} to "
               f"{_money(hz['buy'][1])}, sell zone {_money(hz['sell'][0])} to {_money(hz['sell'][1])}."]
    factors = (profile or {}).get("factors") or {}
    pct = lambda k: (factors.get(k) or {}).get("percentile")

    if state == "buy_zone_downtrend":
        reasons.append("The price is in the buy zone, but the trend is down (below its 50-day average), "
                       "so this waits for the trend to turn before buying.")
    if h in ("short", "swing") and trend == "down" and action in ("Buy", "Add"):
        reasons.append("The trend is down (price below its 50-day average), so this waits for the "
                       "trend to turn before buying.")
        action = "Hold" if held else "Wait"
    if h == "long":
        q, v = pct("quality"), pct("value")
        if q is not None and q < 30 and action in ("Buy", "Add"):
            reasons.append(f"Business quality is weak against the market (percentile {q}), so a low price "
                           "alone is not enough.")
            action = "Hold" if held else "Wait"
        elif action in ("Buy", "Add") and v is not None and v >= 70:
            reasons.append(f"It is also cheap against the market for its earnings and assets (percentile {v}).")
        if v is not None and v <= 25 and action in ("Trim", "Hold", "Wait") and state != "in_buy_zone":
            reasons.append(f"It is expensive against the market for its earnings and assets (percentile {v}).")
    if held:
        w, pnl = position.get("weight"), position.get("pnl_pct")
        if w is not None and w > OVERWEIGHT:
            if action in ("Add", "Buy"):
                reasons.append(f"It is already {w:.0%} of your portfolio, so adding more is not suggested.")
                action = "Hold"
            elif action in ("Trim", "Sell"):
                reasons.append(f"It is {w:.0%} of your portfolio, so a fall here would hurt more than most.")
            else:
                reasons.append(f"Note: it is {w:.0%} of your portfolio.")
        if h == "long" and pnl is not None and pnl <= DEEP_LOSS:
            reasons.append(f"You are {abs(pnl):.0%} below your cost. Judge it on today's price and outlook, "
                           "not on getting back to what you paid.")
    if consensus and consensus.get("analysts"):
        n, buy = consensus["analysts"], consensus["buy"]
        text = f"Analysts: {buy} of {n} rate it buy"
        if consensus.get("target_mean") and consensus.get("upside") is not None:
            text += f"; average target {_money(consensus['target_mean'])} ({consensus['upside']:+.0%} from today)"
        reasons.append(text + ".")
        if action in ("Buy", "Add") and buy / n < 0.35:
            reasons.append("Most analysts are not positive, which is worth weighing against the zone.")
        if action in ("Trim", "Sell") and buy / n > 0.65:
            reasons.append("Most analysts are positive, so this rule is more cautious than they are.")

    rule = track_record(stats, h, state) if action in ("Buy", "Add", "Trim", "Sell") else None
    conf = {"level": "na", "text": None, "summary": None}
    if rule:
        conf = {"level": rule["evidence"], "text": rule["verdict"], "summary": rule["summary"]}
    elif action in ("Buy", "Add", "Trim", "Sell"):
        conf = {"level": "none", "text": "Not tested yet",
                "summary": "No track record yet for this rule. Run the zone test to see how it did in past data."}
    return {
        "label": hz["label"], "action": action, "meaning": _MEANING.get(action),
        "buy": hz["buy"], "sell": hz["sell"], "stop": hz["stop"], "state": state,
        "levels": f"Buy {_money(hz['buy'][0])}–{_money(hz['buy'][1])} · "
                  f"Sell {_money(hz['sell'][0])}–{_money(hz['sell'][1])} · Stop {_money(hz['stop'])}",
        "reasons": reasons, "confidence": conf,
    }


def _overall(calls: dict[str, dict[str, Any]], held: bool) -> dict[str, Any]:
    a = {h: c["action"] for h, c in calls.items()}
    if held:
        if "Sell" in a.values():
            act, why = "Sell", "The price is below a stop level."
        elif a.get("long") == "Trim" or a.get("swing") == "Trim":
            act, why = "Trim", "The price is in or above a sell zone."
        elif "Review" in a.values():
            act, why = "Review", "Support has broken on at least one time frame."
        elif a.get("swing") == "Add" or a.get("long") == "Add":
            act, why = "Add", "The price is in a buy zone."
        else:
            act, why = "Hold", "The price is between the buy and sell zones."
    else:
        if a.get("long") == "Buy" and a.get("swing") == "Buy":
            act, why = "Buy", "The price is in the buy zone for both swing and long-term."
        elif "Buy" in a.values():
            act, why = "Buy", "The price is in a buy zone (" + ", ".join(
                calls[h]["label"].split(" (")[0].lower() for h, x in a.items() if x == "Buy") + " only)."
        elif all(x == "Avoid" for x in a.values()):
            act, why = "Avoid", "The price is below its support on every time frame."
        else:
            act, why = "Wait", "The price is not at a good entry on any time frame yet."
    return {"action": act, "reason": why}


def build_signals(zones: dict[str, Any] | None, profile: dict[str, Any] | None,
                  stats: dict[str, Any] | None, position: dict[str, Any] | None = None,
                  consensus: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """Calls for the three time frames plus an overall call. None if there are no zones."""
    if not zones or not zones.get("horizons"):
        return None
    calls = {h: _horizon_call(h, zones["horizons"][h], zones["trend"], zones["price"], position,
                              profile, stats, consensus)
             for h in HORIZONS if h in zones["horizons"]}
    return {"price": zones["price"], "trend": zones["trend"], "held": position is not None,
            "horizons": calls, "overall": _overall(calls, position is not None),
            "disclaimer": "Rules over past prices, shown with how they tested. Not a forecast, not "
                          "personal advice, and LearnTrade never trades."}
