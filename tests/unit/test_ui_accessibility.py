"""The web page works by keyboard and with a screen reader, and its text is readable."""

from __future__ import annotations

import re
from html.parser import HTMLParser
from pathlib import Path

import pytest

PAGE = Path(__file__).parents[2] / "src" / "learntrade" / "api" / "static" / "index.html"
HTML = PAGE.read_text()
CSS = re.search(r"<style>(.*?)</style>", HTML, re.S)[1]
JS = re.findall(r"<script>(.*?)</script>", HTML, re.S)[-1]


class _Tags(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tags: list[tuple[str, dict]] = []

    def handle_starttag(self, tag, attrs):
        self.tags.append((tag, dict(attrs)))


def _tags():
    p = _Tags()
    p.feed(HTML)
    return p.tags


TAGS = _tags()
BY_ID = {a["id"]: (t, a) for t, a in TAGS if a.get("id")}


# ── Colours ──────────────────────────────────────────────────────────────────
def _theme(selector: str) -> dict[str, str]:
    block = re.search(re.escape(selector) + r"\{(.*?)\n\}", CSS, re.S)[1]
    return dict(re.findall(r"--([\w-]+):(#[0-9a-f]{3,6})\b", block))


LIGHT = _theme(":root")
THEMES = {"light": LIGHT, "dark": {**LIGHT, **_theme(':root[data-theme="dark"]')}}


def _ratio(a: str, b: str) -> float:
    def lum(h: str) -> float:
        h = h.lstrip("#")
        h = "".join(c * 2 for c in h) if len(h) == 3 else h
        parts = [int(h[i : i + 2], 16) / 255 for i in (0, 2, 4)]
        r, g, b = (v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in parts)
        return 0.2126 * r + 0.7152 * g + 0.0722 * b

    hi, lo = sorted((lum(a), lum(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


@pytest.mark.parametrize("theme", THEMES)
def test_text_stands_out_from_what_is_behind_it(theme):
    c = THEMES[theme]
    pages = ("bg", "surface", "surface2")
    pairs = [(t, b) for t in ("ink", "ink2", "muted", "accent", "good", "bad") for b in pages]
    pairs += [(t, t + "-soft") for t in ("accent", "good", "bad", "warn")]
    pairs += [("accent-ink", "accent"), ("ink2", "line")]
    found = {f"{t} on {b}": round(_ratio(c[t], c[b]), 2) for t, b in pairs}
    assert not {k: v for k, v in found.items() if v < 4.5}


@pytest.mark.parametrize("theme", THEMES)
def test_the_edge_of_a_box_you_type_in_can_be_seen(theme):
    c = THEMES[theme]
    assert _ratio(c["field"], c["surface"]) >= 3 and _ratio(c["field"], c["bg"]) >= 3


def test_both_ways_of_getting_dark_colours_agree():
    by_system = _theme(':root:not([data-theme="light"])')
    assert by_system == _theme(':root[data-theme="dark"]')


# ── Keyboard ─────────────────────────────────────────────────────────────────
def test_everything_that_opens_something_is_a_real_link_or_button():
    fake = [a for t, a in TAGS if t in ("div", "tr") and a.get("role") in ("button", "link")]
    assert not fake
    for props in re.findall(r"el\('a', \{(.*?)\}", JS):
        assert "href" in props, f"the keyboard cannot reach a link without an address: {props[:60]}"
    for tag, props in re.findall(r"el\('(tr|div)', \{(.*?)\}", JS):
        fake_link = "tabindex" in props or "role: 'link'" in props
        assert not fake_link, f"use a real link inside the {tag}: {props[:60]}"


def test_the_file_chooser_can_be_reached_by_keyboard():
    rule = re.search(r"\.drop input\{(.*?)\}", CSS)[1]
    assert "display:none" not in rule and "visibility:hidden" not in rule


def test_skip_to_content_does_not_leave_the_page_you_are_on():
    """The address after # picks the view, so following #content opened the Stocks page."""
    assert re.search(r"querySelector\('\.skip'\)\.onclick = e => \{ e\.preventDefault\(\)", JS)


def test_tabs_are_joined_to_what_they_show_and_answer_to_the_arrow_keys():
    tabs = [a for t, a in TAGS if a.get("role") == "tab"]
    # Three on a stock's page and three on the portfolio's.
    assert [a["id"].split("-")[0] for a in tabs] == ["tab"] * 3 + ["ptab"] * 3
    for tab in tabs:
        panel = BY_ID[tab["aria-controls"]][1]
        assert panel["role"] == "tabpanel" and panel["aria-labelledby"] == tab["id"]
    assert "ArrowRight" in JS and "ArrowLeft" in JS
    assert "wireTabs($('dTabs'), setTab)" in JS and "wireTabs($('pfTabs'), setPfTab)" in JS


# ── Screen readers ───────────────────────────────────────────────────────────
def test_an_answer_is_not_read_out_again_for_every_word_that_arrives():
    """The chat is redrawn as text streams in; only the finished answer is announced."""
    chat = BY_ID["askChat"][1]
    assert "aria-live" not in chat and chat.get("role") not in ("log", "status", "alert")
    assert BY_ID["say"][1]["role"] == "status"
    assert "announce(" in re.search(r"async function sendAsk\(.*?\n\}", JS, re.S)[0]


def test_every_view_has_a_name_a_title_and_can_take_the_focus():
    views = re.findall(r"'(\w+)'", re.search(r"const VIEWS = \[(.*?)\];", JS)[1])
    for v in views:
        assert BY_ID[v][1].get("tabindex") == "-1"
    calls = re.findall(r"(?<!function )\bview\(('v\w+'.*?)\);", JS)
    assert {c.split("'")[1] for c in calls} == set(views)
    for c in calls:
        assert c.count(",") == 2, f"view({c}) does not say what the page is called"
    assert "document.title = " in JS


def test_every_field_and_button_has_a_name():
    labelled = {a["for"] for t, a in TAGS if t == "label" and a.get("for")}
    for tag, a in TAGS:
        if tag in ("input", "select", "textarea"):
            assert a.get("aria-label") or a["id"] in labelled, f"{a['id']} has no label"
        if a.get("role") == "progressbar":
            assert a.get("aria-label") or a.get("aria-labelledby")
    empty = [a for t, a in TAGS if t == "label" and not a.get("for")]
    assert not empty, f"labels that belong to nothing: {empty}"


def test_problems_are_announced():
    for box in ("startErr", "jobErr", "rankErr", "pfErr"):
        assert BY_ID[box][1].get("role") == "alert"
