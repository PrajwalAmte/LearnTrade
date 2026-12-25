"""
The portfolio checks arranged for a person to read: one line per stock, sector or class instead of
one per rule, the most important first, and nothing said twice.

``advisor.checks`` stays the full list, which assistants and the command line use. This only
groups it.
"""

from __future__ import annotations

from typing import Any

# What to read first within a group. Anything else keeps its place after these.
_ORDER = ("thesis", "max_stock", "max_sector", "max_small_mid", "target", "loss_from_cost",
          "fall_from_high", "long_stop", "swing_stop")
_TITLES = {"max_small_mid": "Small and mid-size companies"}
# These say the page itself is out of date, so they belong at its top and not among the holdings.
_OUT_OF_DATE = ("stale", "stale_prices")


def _rank(rule: str) -> int:
    rule = "thesis" if rule.startswith("thesis_") and rule != "thesis_review" else rule
    return _ORDER.index(rule) if rule in _ORDER else len(_ORDER)


def _join(names: list[str]) -> str:
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def attention(checked: dict[str, Any], analysis: dict[str, Any] | None,
              own_limits: bool) -> dict[str, Any]:
    """
    ``first`` (past a limit, or a reason that broke) and ``watch``: rows of ``name``, ``id`` and
    ``points``. ``also``: sentences worth knowing that no row covers. ``out_of_date``: what to
    refresh. ``own_limits`` is False while the built-in limits apply.
    """
    rows = (analysis or {}).get("holdings", [])
    ids = {r["name"]: r["id"] for r in rows if r.get("id")}
    size = {r["name"]: n for n, r in enumerate(rows)}            # rows come largest first
    items = checked["items"]

    groups: dict[str, dict[str, dict[str, Any]]] = {"act": {}, "watch": {}}
    place: dict[str, tuple[int, int]] = {}
    for i in sorted((i for i in items if i["level"] in groups and i["rule"] not in _OUT_OF_DATE),
                    key=lambda i: (i["level"] != "act", _rank(i["rule"]))):
        name = _TITLES.get(i["rule"], i["name"])
        # A stock past a limit keeps its lesser points on the same line.
        group = groups["act"] if name in groups["act"] else groups[i["level"]]
        place.setdefault(name, (_rank(i["rule"]), size.get(name, len(size))))
        group.setdefault(name, {"name": name, "id": ids.get(name), "points": []})["points"].append(
            i.get("short") or i["message"])

    def lines(level: str) -> list[dict[str, Any]]:
        return sorted(groups[level].values(), key=lambda x: place[x["name"]])

    # Worth knowing, minus whatever a row above already says.
    said = {(i["rule"], i["name"]) for i in items if i["level"] in ("act", "watch")}
    facts = [f for f in (analysis or {}).get("facts", []) if (f["rule"], f["name"]) not in said]
    also = [f["text"] for f in facts]
    said |= {(f["rule"], f["name"]) for f in facts}
    above: dict[str, list[str]] = {}
    for i in items:
        if i["level"] != "info" or (i["rule"], i["name"]) in said:
            continue
        if i["rule"] == "long_sell_zone":
            above.setdefault(i["record"], []).append(i["name"])
        else:
            also.append(i["message"])
    for record, names in above.items():
        names.sort(key=lambda n: size.get(n, len(size)))
        also.append(f"Above {'its' if len(names) == 1 else 'their'} long-term sell zone: "
                    f"{_join(names)}. That rule's record: {record}.")
    return {
        "own_limits": own_limits,
        "first": lines("act"),
        "watch": lines("watch"),
        "also": also,
        "out_of_date": [i.get("short") or i["message"] for i in items if i["rule"] in _OUT_OF_DATE],
    }


__all__ = ["attention"]
