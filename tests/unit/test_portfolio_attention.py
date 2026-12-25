"""The portfolio page says each thing once, in order of importance, and keeps to three tabs."""

from __future__ import annotations

import re
from html.parser import HTMLParser
from pathlib import Path

from learntrade.portfolio.advisor import _beside
from learntrade.portfolio.attention import attention

PAGE = Path(__file__).parents[2] / "src" / "learntrade" / "api" / "static" / "index.html"
HTML = PAGE.read_text()
JS = re.findall(r"<script>(.*?)</script>", HTML, re.S)[-1]


def item(level, rule, name, short=None, **more):
    return {"level": level, "rule": rule, "name": name, "message": f"{name}: {rule}.",
            **({"short": short} if short else {}), **more}


def held(*names):
    return [{"name": n, "id": f"XNSE:{n.upper()}"} for n in names]


def arrange(items, holdings=(), facts=(), own=False):
    analysis = {"holdings": list(holdings), "facts": list(facts)}
    return attention({"items": list(items)}, analysis, own)


# ── One line for each stock ──────────────────────────────────────────────────
def test_a_stock_that_sets_off_three_checks_gets_one_line():
    out = arrange([item("act", "loss_from_cost", "Ash", "62% below your cost"),
                   item("watch", "long_stop", "Ash", "below its stop level"),
                   item("watch", "fall_from_high", "Ash", "75% below its 1-year high"),
                   item("watch", "fall_from_high", "Elm", "31% below its 1-year high")],
                  held("Ash", "Elm"))
    assert out["first"] == [{"name": "Ash", "id": "XNSE:ASH", "points": [
        "62% below your cost", "75% below its 1-year high", "below its stop level"]}]
    assert [x["name"] for x in out["watch"]] == ["Elm"]


def test_broken_reasons_come_first_then_limits_then_losses_with_the_largest_holding_first():
    out = arrange([item("act", "loss_from_cost", "Small"), item("act", "loss_from_cost", "Big"),
                   item("act", "max_small_mid", "small and mid caps"),
                   item("act", "max_sector", "Energy"), item("act", "max_stock", "Huge"),
                   item("act", "thesis_sales_growth", "Tiny")],
                  held("Huge", "Big", "Small", "Tiny"))
    assert [x["name"] for x in out["first"]] == [
        "Tiny", "Huge", "Energy", "Small and mid-size companies", "Big", "Small"]
    assert out["first"][2]["id"] is None                  # a sector has no page to open


# ── Nothing said twice ───────────────────────────────────────────────────────
def test_facts_a_line_already_covers_are_not_repeated():
    facts = [{"rule": r, "name": n, "text": f"{n} fact"} for r, n in (
        ("loss_from_cost", "Ash"), ("max_stock", "A fund"), ("moving_together", "Ash + Elm"))]
    out = arrange([item("act", "loss_from_cost", "Ash"),
                   item("info", "moving_together", "Ash + Elm"),
                   item("info", "unlogged_trade", "Elm")], held("Ash", "Elm"), facts)
    assert out["also"] == ["A fund fact", "Ash + Elm fact", "Elm: unlogged_trade."]


def test_stocks_above_their_sell_zone_share_one_sentence_with_the_rules_record():
    zone = [item("info", "long_sell_zone", n, record="No proven edge in testing")
            for n in ("Cedar", "Ash", "Elm")]
    out = arrange(zone, held("Ash", "Elm", "Cedar"))
    assert out["also"] == ["Above their long-term sell zone: Ash, Elm and Cedar. "
                           "That rule's record: No proven edge in testing."]
    assert not out["first"] and not out["watch"]


def test_old_holdings_and_prices_go_to_the_top_of_the_page_instead():
    out = arrange([item("watch", "stale", "holdings", "Your holdings are from 7 days ago."),
                   item("watch", "stale_prices", "prices")])
    assert out["out_of_date"] == ["Your holdings are from 7 days ago.", "prices: stale_prices."]
    assert not out["watch"]


def test_a_share_just_over_the_limit_does_not_look_equal_to_it():
    assert _beside(0.1516, 0.15) == "15.2%" and _beside(0.19, 0.15) == "19%"


# ── With real holdings ───────────────────────────────────────────────────────
def test_every_check_and_every_fact_is_still_somewhere_on_the_page(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from learntrade.api.app import create_app
    from learntrade.core import config as cfgmod
    from learntrade.mcp_server import tool_portfolio, tool_portfolio_checks
    from tests.unit.test_portfolio_manage import _setup

    _setup(tmp_path)
    monkeypatch.setenv("LEARNTRADE_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(cfgmod, "_config", None)
    web = TestClient(create_app())
    manage = web.get("/api/app/portfolio/manage").json()
    facts = web.get("/api/app/portfolio").json()["facts"]
    a, items = manage["attention"], manage["checks"]["items"]
    assert manage["has_trades"] is True and a["own_limits"] is False
    assert any(i["level"] == "act" for i in items)
    named = {x["name"] for x in a["first"] + a["watch"]}
    also = " ".join(a["also"])
    for i in items:
        if i["level"] != "info" and i["rule"] not in ("stale", "stale_prices", "max_small_mid"):
            assert i["name"] in named, i
    for f in facts:
        covered = {(i["rule"], i["name"]) for i in items if i["level"] != "info"}
        assert (f["rule"], f["name"]) in covered or f["text"] in also, f

    # Assistants get the full sentences only once.
    assert all("short" not in i and i["message"] for i in tool_portfolio_checks(False)["items"])
    told = tool_portfolio()
    assert "facts" not in told and told["worth_knowing"] == [f["text"] for f in facts]


# ── The page ─────────────────────────────────────────────────────────────────
class _Inside(HTMLParser):
    """Which of the wanted boxes each element with an id sits in."""

    def __init__(self, wanted):
        super().__init__()
        self.wanted, self.open, self.where, self.order = wanted, [], {}, []

    def handle_starttag(self, tag, attrs):
        if tag in ("input", "br", "meta", "link", "use", "path", "circle", "polyline"):
            return
        i = dict(attrs).get("id")
        if i:
            self.where[i] = next((x for x in reversed(self.open) if x in self.wanted), None)
            self.order.append(i)
        self.open.append(i)

    def handle_startendtag(self, tag, attrs):
        pass

    def handle_endtag(self, tag):
        if tag not in ("input", "br", "meta", "link", "use", "path", "circle", "polyline"):
            self.open.pop()


def _boxes():
    p = _Inside({"pOverview", "pDecide", "pMoney", "vPf"})
    p.feed(re.search(r'<section id="vPf".*?</section>', HTML, re.S)[0])
    return p


def test_each_card_is_on_the_tab_where_it_belongs():
    where = _boxes().where
    tabs = {"pOverview": ("pfAlertCard", "pfTable", "pfDonut", "pfSectorCard", "pfNotes"),
            "pDecide": ("tcForm", "pfReasonCard", "pfRebCard", "pfIdeasCard"),
            "pMoney": ("pfNoTrades", "pfPerfCard", "pfTaxCard", "pfWaitCard", "pfGhostCard")}
    assert {c: where[c] for cards in tabs.values() for c in cards} == {
        c: tab for tab, cards in tabs.items() for c in cards}


def test_only_what_needs_attention_comes_before_the_holdings():
    order = [i for i in _boxes().order if i.endswith("Card") or i == "pfTable"]
    assert order[:2] == ["pfAlertCard", "pfTable"]


def test_without_a_tradebook_one_card_asks_for_it_and_the_empty_ones_stay_hidden():
    assert HTML.count("Add your tradebook to see your returns and tax") == 1
    assert "$('pfNoTrades').hidden = HAS_TRADES" in JS
    assert "$('pfPerfCard').hidden = $('pfTaxCard').hidden = !HAS_TRADES" in JS
    assert "$('pfWaitCard').hidden = $('pfGhostCard').hidden = !HAS_TRADES" in JS


def test_built_in_limits_are_not_called_yours():
    assert "From your own limits" not in HTML
    assert "a.own_limits ? 'Checked against your own limits" in JS


def test_a_long_term_idea_shows_the_long_term_zone():
    assert "id.pullback_record, 'swing_buy')" in JS and "id.cheap_record, 'long_buy')" in JS
