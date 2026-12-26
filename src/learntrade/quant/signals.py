"""
Where the price sits in each time frame, and a Buy / Add / Trim / Sell call only when it is earned.

Everything comes from plain rules over things that are measured:

  * where the price sits against the buy and sell zones (``zones``)
  * the trend (above or below the 50-day average)
  * the market profile: quality and value percentiles (``profile``)
  * for a stock you own: how much of your portfolio it is, and how far you are from your cost
  * what analysts say, shown beside the result but never changing it

A call is an instruction, so it needs evidence. ``zone_backtest`` measures how often each rule beat
the market in past data, and ``action`` is filled in only when that rule is "supported". For every
other rule (weak, no edge, not tested) ``action`` is None and ``action_withheld`` is True, and
the reader gets ``position`` instead: a neutral description such as "Near the top of its range".
LearnTrade does not trade and this is not personal financial advice.
"""

from __future__ import annotations

from typing import Any

from learntrade.quant.zone_backtest import track_record
from learntrade.quant.zones import HORIZONS

OVERWEIGHT = 0.15          # one holding above 15% of the portfolio
DEEP_LOSS = -0.25
PROVEN = "supported"       # the only evidence level that earns an action word

# state -> what the rule says (if not held, if held). States not listed have nothing to say.
_RULE_ACTION: dict[str, tuple[str | None, str | None]] = {
    "in_buy_zone": ("Buy", "Add"),
    "in_sell_zone": (None, "Trim"),
    "above_sell_zone": (None, "Trim"),
    "below_stop": (None, "Sell"),
}
_MEANING = {
    "Buy": "The price is in the buy zone: the level this rule treats as a good entry.",
    "Add": "The price is in the buy zone, so adding to what you own fits this rule.",
    "Trim": "The price is in or above the sell zone: this rule would take some profit.",
    "Sell": "The price is below the stop level: the reason for holding at this level no longer applies.",
}

# time frame -> state -> (neutral label, what it means). Facts about past prices, no advice.
_DAYS = "of days in its own price history (up to 3 years)."
_POSITION: dict[str, dict[str, tuple[str, str]]] = {
    "short": {
        "in_buy_zone": ("Near its 10-day low", "Close to the lowest price of the last 10 days."),
        "buy_zone_downtrend": ("Near its 10-day low",
                               "Close to the lowest price of the last 10 days."),
        "between": ("Mid-range", "Between its 10-day low and its 10-day high."),
        "in_sell_zone": ("Near its 10-day high", "Close to the highest price of the last 10 days."),
        "above_sell_zone": ("Above its 10-day range",
                            "Above the highest price of the last 10 days."),
        "below_buy_zone": ("Below its 10-day range", "Below the lowest price of the last 10 days."),
        "below_stop": ("Below its 10-day range", "Below the lowest price of the last 10 days."),
    },
    "swing": {
        "in_buy_zone": ("Near its 50-day average",
                        "Close to its 50-day average, with the trend up."),
        "buy_zone_downtrend": ("Near its 20-day low",
                               "Close to the lowest price of the last 20 days."),
        "between": ("Mid-range", "Between its recent support and its 60-day high."),
        "in_sell_zone": ("Near its 60-day high", "Close to the highest price of the last 60 days."),
        "above_sell_zone": ("Above its 60-day range",
                            "Above the highest price of the last 60 days."),
        "below_buy_zone": ("Below its recent support",
                           "Below the level that held in recent weeks."),
        "below_stop": ("Below its recent support", "Below the level that held in recent weeks."),
    },
    "long": {
        "in_buy_zone": ("Near the bottom of its range", f"Lower than on about 70% or more {_DAYS}"),
        "between": ("Mid-range", f"Between the cheapest 30% and the dearest 20% {_DAYS}"),
        "in_sell_zone": ("Near the top of its range", f"Higher than on about 80% or more {_DAYS}"),
        "above_sell_zone": ("Above its usual range", f"Higher than on about 95% {_DAYS}"),
        "below_buy_zone": ("Below its usual range", f"Lower than on about 95% {_DAYS}"),
        "below_stop": ("Well below its usual range", "More than two typical daily moves under the "
                       f"level it stayed above on about 95% {_DAYS}"),
    },
}
# Order for grouping holdings: calls first, then from the top of the range to the bottom.
_GROUPS = ["Sell", "Trim", "Add", "Buy"] + [
    _POSITION[h][s][0] for h in ("long", "swing", "short")
    for s in ("above_sell_zone", "in_sell_zone", "between", "in_buy_zone", "buy_zone_downtrend",
              "below_buy_zone", "below_stop") if s in _POSITION[h]]


def group_by_call(rows: list[tuple[str, dict[str, Any]]]) -> dict[str, list[str]]:
    """{call, or position when no call is earned: names}, in reading order, from (name, overall)."""
    out: dict[str, list[str]] = {}
    labelled = [(overall["action"] or overall["position"], name) for name, overall in rows]
    for label, name in sorted(labelled, key=lambda r: _GROUPS.index(r[0])):
        out.setdefault(label, []).append(name)
    return out


def _money(x: float) -> str:
    return f"{x:,.2f}".rstrip("0").rstrip(".") if abs(x) < 100 else f"{x:,.0f}"


def _horizon_call(h: str, hz: dict[str, Any], trend: str, price: float,
                  position: dict[str, Any] | None, profile: dict[str, Any] | None,
                  stats: dict[str, Any] | None, consensus: dict[str, Any] | None) -> dict[str, Any]:
    held = position is not None
    state = hz["state"]
    rule_action = _RULE_ACTION.get(state, (None, None))[1 if held else 0]
    position_text, position_meaning = _POSITION[h].get(state) or _POSITION[h]["between"]
    reasons = [f"{hz['state_text']}: price {_money(price)}, buy zone {_money(hz['buy'][0])} to "
               f"{_money(hz['buy'][1])}, sell zone {_money(hz['sell'][0])} to {_money(hz['sell'][1])}."]
    factors = (profile or {}).get("factors") or {}

    if state == "buy_zone_downtrend":
        reasons.append("The trend is not up, so the buy rule does not apply.")
    if h in ("short", "swing") and trend == "down" and rule_action in ("Buy", "Add"):
        reasons.append("The trend is down (price below its 50-day average), so the buy rule does not "
                       "apply.")
        rule_action = None
    if h == "long":
        q, v = ((factors.get(k) or {}).get("percentile") for k in ("quality", "value"))
        if q is not None and q < 30 and rule_action in ("Buy", "Add"):
            reasons.append(f"Business quality is weak against the market (percentile {q}), so the buy "
                           "rule does not apply.")
            rule_action = None
        elif rule_action in ("Buy", "Add") and v is not None and v >= 70:
            reasons.append("It is also cheap against the market for its earnings and assets "
                           f"(percentile {v}).")
        if v is not None and v <= 25 and state in ("between", "in_sell_zone", "above_sell_zone"):
            reasons.append("It is expensive against the market for its earnings and assets "
                           f"(percentile {v}).")
    if held:
        w, pnl = position.get("weight"), position.get("pnl_pct")
        if w is not None and w > OVERWEIGHT:
            if rule_action == "Add":
                reasons.append(f"It is already {w:.0%} of your portfolio, so the buy rule does not apply.")
                rule_action = None
            else:
                reasons.append(f"It is {w:.0%} of your portfolio, so a fall here would hurt more than most.")
        if h == "long" and pnl is not None and pnl <= DEEP_LOSS:
            reasons.append(f"You are {abs(pnl):.0%} below your cost. Judge it on today's price and outlook, "
                           "not on getting back to what you paid.")
    if consensus and consensus.get("analysts"):
        n, buy = consensus["analysts"], consensus["buy"]
        text = f"Analysts: {buy} of {n} rate it buy"
        if consensus.get("target_mean") and consensus.get("upside") is not None:
            text += (f"; average target {_money(consensus['target_mean'])} "
                     f"({consensus['upside']:+.0%} from today)")
        reasons.append(text + ".")
        if rule_action in ("Buy", "Add") and buy / n < 0.35:
            reasons.append("Most analysts are not positive, which is worth weighing against the zone.")
        if rule_action in ("Trim", "Sell") and buy / n > 0.65:
            reasons.append("Most analysts are positive, so this rule is more cautious than they are.")

    conf = {"level": "na", "text": None, "summary": None}
    if rule_action:
        rule = track_record(stats, h, state)
        conf = ({"level": rule["evidence"], "text": rule["verdict"], "summary": rule["summary"]} if rule
                else {"level": "none", "text": "Not tested yet",
                      "summary": "Run the zone test to see how this rule did in past data."})
    action = rule_action if conf["level"] == PROVEN else None
    return {
        "label": hz["label"], "action": action, "position": position_text,
        "action_withheld": bool(rule_action and not action),
        "meaning": _MEANING[action] if action else position_meaning,
        "buy": hz["buy"], "sell": hz["sell"], "stop": hz["stop"], "state": state,
        "levels": f"Buy zone {_money(hz['buy'][0])}–{_money(hz['buy'][1])} · "
                  f"Sell zone {_money(hz['sell'][0])}–{_money(hz['sell'][1])} · Stop {_money(hz['stop'])}",
        "reasons": reasons, "confidence": conf,
    }


def _overall(calls: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """
    One line for the whole stock: the proven call if there is one (a Sell first, otherwise the longest
    time frame), else where the price sits in the longest time frame that has enough history.
    """
    longest_first = [calls[h] for h in reversed(HORIZONS) if h in calls]

    def name(c: dict[str, Any]) -> str:
        return c["label"].split(" (")[0]

    def low(text: str) -> str:
        return text[0].lower() + text[1:]

    main = longest_first[0]
    proven = [c for c in longest_first if c["action"]]
    if proven:
        pick = next((c for c in proven if c["action"] == "Sell"), proven[0])
        return {"action": pick["action"], "position": main["position"], "action_withheld": False,
                "reason": f"{name(pick)}: {low(pick['meaning'])} This rule held up in testing."}
    reason = f"{name(main)}: {low(main['meaning'])}"
    below = [name(c).lower() for c in longest_first if c["state"] == "below_stop"]
    if below:
        reason += f" It is below the stop level ({', '.join(below)})."
    return {"action": None, "position": main["position"], "reason": reason,
            "action_withheld": any(c["action_withheld"] for c in calls.values())}


def build_signals(zones: dict[str, Any] | None, profile: dict[str, Any] | None,
                  stats: dict[str, Any] | None, position: dict[str, Any] | None = None,
                  consensus: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """Position and any proven call per time frame, plus an overall line. None without zones."""
    if not zones or not zones.get("horizons"):
        return None
    calls = {h: _horizon_call(h, zones["horizons"][h], zones["trend"], zones["price"], position,
                              profile, stats, consensus)
             for h in HORIZONS if h in zones["horizons"]}
    return {"price": zones["price"], "trend": zones["trend"], "held": position is not None,
            "horizons": calls, "overall": _overall(calls),
            "disclaimer": "A buy or sell call is shown only when its rule held up in testing. Not "
                          "a forecast, not personal advice, and LearnTrade never trades."}
