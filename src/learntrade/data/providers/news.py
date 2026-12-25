"""
News providers — free, key-less, global.

Two providers, both producing ``kind="news"`` observations:

* ``rss``   — per-instrument RSS feeds built from URL templates. Default is the
              Yahoo Finance headline feed. Feeds only expose *recent* items, so
              history accumulates from the day you start pulling.
* ``gdelt`` — GDELT DOC 2.0 API (global, multilingual, ~3 months of history).
              Needs a text query per instrument; we use the bare symbol plus any
              company name supplied in ``request.extra["names"]``.

Point-in-time: ``available_at`` is the article's *published* time (an article
cannot be known before it is published). ``pit_level`` is ``"partial"`` because
publisher timestamps are self-reported and feeds can be edited after the fact.
"""

from __future__ import annotations

import logging
import re
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Iterable
from xml.etree import ElementTree as ET

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

from learntrade.core.types import InstrumentId, Observation
from learntrade.data.providers.base import FetchRequest, PitLevel, ProviderCapability

logger = logging.getLogger(__name__)

DEFAULT_RSS_TEMPLATES = [
    "https://feeds.finance.yahoo.com/rss/2.0/headline?s={ticker}&region=US&lang=en-US",
]

# Yahoo ticker suffix per MIC (kept local so this module has no Yahoo-provider dependency).
_MIC_SUFFIX = {
    "XNSE": ".NS", "XBOM": ".BO", "XLON": ".L", "XTKS": ".T", "XHKG": ".HK",
    "XASX": ".AX", "XTSE": ".TO", "XETR": ".DE", "XPAR": ".PA", "XSES": ".SI",
}


def _ticker(iid: InstrumentId) -> str:
    return f"{iid.symbol}{_MIC_SUFFIX.get(iid.mic, '')}"


def _parse_dt(text: str | None) -> datetime | None:
    if not text:
        return None
    text = text.strip()
    try:
        dt = parsedate_to_datetime(text)  # RFC 822 (RSS)
    except (TypeError, ValueError):
        try:
            dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            try:  # GDELT: 20240115T120000Z
                dt = datetime.strptime(text, "%Y%m%dT%H%M%SZ")
            except ValueError:
                return None
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def _clean(text: str | None) -> str:
    if not text:
        return ""
    # Feeds embed HTML in descriptions; strip tags cheaply.
    out, depth = [], 0
    for ch in text:
        if ch == "<":
            depth += 1
        elif ch == ">" and depth:
            depth -= 1
        elif not depth:
            out.append(ch)
    return " ".join("".join(out).split())


def parse_rss(xml_text: str) -> list[dict]:
    """Parse RSS 2.0 / Atom into ``[{title, summary, link, published}]``."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        logger.warning("Unparseable RSS feed: %s", exc)
        return []
    items: list[dict] = []
    for item in root.iter("item"):
        items.append({
            "title": _clean(item.findtext("title")),
            "summary": _clean(item.findtext("description")),
            "link": (item.findtext("link") or "").strip(),
            "published": _parse_dt(item.findtext("pubDate")),
        })
    ns = "{http://www.w3.org/2005/Atom}"
    for entry in root.iter(f"{ns}entry"):
        link_el = entry.find(f"{ns}link")
        items.append({
            "title": _clean(entry.findtext(f"{ns}title")),
            "summary": _clean(entry.findtext(f"{ns}summary")),
            "link": (link_el.get("href") if link_el is not None else "") or "",
            "published": _parse_dt(entry.findtext(f"{ns}updated") or entry.findtext(f"{ns}published")),
        })
    return items


def _to_observation(
    iid: InstrumentId, source_id: str, article: dict, request: FetchRequest
) -> Observation | None:
    published: datetime | None = article.get("published")
    # No timestamp -> we can't place it in time without risking lookahead. Drop it.
    if published is None or not article.get("title"):
        return None
    if published < request.since or published > request.until:
        return None
    return Observation(
        instrument_id=iid,
        source_id=source_id,
        kind="news",
        event_time=published,
        available_at=published,
        payload={
            "title": article["title"],
            "summary": article.get("summary", ""),
            "url": article.get("link", ""),
        },
        pit_level="partial",
    )


class RSSNewsProvider:
    id = "rss"
    capabilities: set[ProviderCapability] = {"news"}
    markets: set[str] | str = "*"
    pit_level: dict[ProviderCapability, PitLevel] = {"news": "partial"}
    licence = (
        "Headlines/summaries belong to their publishers. Stored locally for "
        "personal research only; do not redistribute."
    )
    _MIN_INTERVAL = 0.5

    def __init__(self, templates: list[str] | None = None) -> None:
        self._templates = templates or DEFAULT_RSS_TEMPLATES
        self._last = 0.0

    def fetch(self, request: FetchRequest) -> Iterable[Observation]:
        for iid in sorted(request.instruments):
            iid = InstrumentId(iid)
            seen: set[str] = set()
            for tpl in self._templates:
                url = tpl.format(ticker=_ticker(iid), symbol=iid.symbol, mic=iid.mic)
                try:
                    body = self._get(url)
                except Exception as exc:
                    logger.warning("RSS fetch failed for %s (%s): %s", iid, url, exc)
                    continue
                for art in parse_rss(body):
                    obs = _to_observation(iid, self.id, art, request)
                    key = (art.get("link") or art.get("title", "")).lower()
                    if obs is None or key in seen:
                        continue
                    seen.add(key)
                    yield obs

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=8))
    def _get(self, url: str) -> str:
        wait = self._MIN_INTERVAL - (time.time() - self._last)
        if wait > 0:
            time.sleep(wait)
        self._last = time.time()
        with httpx.Client(timeout=20, follow_redirects=True,
                          headers={"User-Agent": "LearnTrade/0.1 (research)"}) as c:
            r = c.get(url)
            r.raise_for_status()
            return r.text


# Google News edition (country, language) per exchange.
_GN_EDITION = {"XNSE": ("IN", "en-IN"), "XBOM": ("IN", "en-IN"), "XNYS": ("US", "en-US"),
               "XNAS": ("US", "en-US"), "XLON": ("GB", "en-GB"), "XASX": ("AU", "en-AU"),
               "XTSE": ("CA", "en-CA"), "XSES": ("SG", "en-SG"), "XHKG": ("HK", "en-HK")}
_CORP_SUFFIX = re.compile(r"\b(limited|ltd\.?|inc\.?|corporation|corp\.?|plc|company|co\.?)\s*$", re.I)


def company_search_name(name: str | None, symbol: str) -> str:
    """The name to search news for: the company's name without 'Limited' and the like."""
    n = (name or "").strip()
    while n and _CORP_SUFFIX.search(n):
        n = _CORP_SUFFIX.sub("", n).strip(" ,.")
    return n or symbol


class GoogleNewsProvider:
    """
    Headlines about a company's brokerage calls, targets and rating changes (Google News search RSS).

    Yahoo's per-ticker feed is mostly generic market news. This searches for the company by name
    together with words brokers use ("target price", "buy", "upgrade"), which surfaces lines such as
    "Motilal Oswal retains Buy on X, target Rs 1,200" from the financial press. Needs no key; the
    publishers own the headlines and they are kept for personal use only.
    """
    id = "gnews"
    capabilities: set[ProviderCapability] = {"news"}
    markets: set[str] | str = "*"
    pit_level: dict[ProviderCapability, PitLevel] = {"news": "partial"}
    licence = "Headlines belong to their publishers. Stored locally for personal research only."
    _URL = "https://news.google.com/rss/search"
    _MIN_INTERVAL = 1.2

    def __init__(self) -> None:
        self._last = 0.0

    def fetch(self, request: FetchRequest) -> Iterable[Observation]:
        names: dict[str, str] = request.extra.get("names", {})
        days = max(1, min(90, int((request.until - request.since).days) + 1))
        for iid in sorted(request.instruments):
            iid = InstrumentId(iid)
            name = company_search_name(names.get(str(iid)), iid.symbol)
            gl, hl = _GN_EDITION.get(iid.mic, ("US", "en-US"))
            about = ("share OR shares OR stock OR results OR order OR profit"
                     if request.extra.get("topic") == "company" else
                     "target price OR buy OR sell OR rating OR upgrade OR downgrade OR brokerage")
            query = f'"{name}" ({about}) when:{days}d'
            try:
                body = self._get({"q": query, "hl": hl, "gl": gl, "ceid": f"{gl}:{hl.split('-')[0]}"})
            except Exception as exc:
                logger.warning("Google News fetch failed for %s: %s", iid, exc)
                continue
            seen: set[str] = set()
            for art in parse_rss(body):
                obs = _to_observation(iid, self.id, art, request)
                key = (art.get("title") or "").lower()
                if obs is None or key in seen:
                    continue
                seen.add(key)
                yield obs

    @retry(stop=stop_after_attempt(2), wait=wait_exponential(multiplier=2, min=2, max=10))
    def _get(self, params: dict) -> str:
        wait = self._MIN_INTERVAL - (time.time() - self._last)
        if wait > 0:
            time.sleep(wait)
        self._last = time.time()
        with httpx.Client(timeout=20, follow_redirects=True,
                          headers={"User-Agent": "Mozilla/5.0 (Macintosh) LearnTrade/0.1 (research)"}) as c:
            r = c.get(self._URL, params=params)
            r.raise_for_status()
            return r.text


class GDELTNewsProvider:
    id = "gdelt"
    capabilities: set[ProviderCapability] = {"news"}
    markets: set[str] | str = "*"
    pit_level: dict[ProviderCapability, PitLevel] = {"news": "partial"}
    licence = "GDELT is open data; article text belongs to the publishers."
    _URL = "https://api.gdeltproject.org/api/v2/doc/doc"
    _MIN_INTERVAL = 5.5  # GDELT asks for ~1 request / 5 s

    def __init__(self, max_records: int = 50) -> None:
        self._max = max_records
        self._last = 0.0

    def fetch(self, request: FetchRequest) -> Iterable[Observation]:
        names: dict[str, str] = request.extra.get("names", {})
        for iid in sorted(request.instruments):
            iid = InstrumentId(iid)
            term = names.get(str(iid)) or iid.symbol
            params = {
                "query": f'"{term}" sourcelang:english',
                "mode": "artlist",
                "format": "json",
                "maxrecords": str(self._max),
                "startdatetime": request.since.strftime("%Y%m%d%H%M%S"),
                "enddatetime": request.until.strftime("%Y%m%d%H%M%S"),
                "sort": "datedesc",
            }
            try:
                data = self._get(params)
            except Exception as exc:
                logger.warning("GDELT fetch failed for %s: %s", iid, exc)
                continue
            for a in data.get("articles", []):
                art = {
                    "title": _clean(a.get("title")),
                    "summary": "",
                    "link": a.get("url", ""),
                    "published": _parse_dt(a.get("seendate")),
                }
                obs = _to_observation(iid, self.id, art, request)
                if obs is not None:
                    yield obs

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=2, min=2, max=20))
    def _get(self, params: dict) -> dict:
        wait = self._MIN_INTERVAL - (time.time() - self._last)
        if wait > 0:
            time.sleep(wait)
        self._last = time.time()
        with httpx.Client(timeout=30) as c:
            r = c.get(self._URL, params=params)
            r.raise_for_status()
            return r.json() if r.text.strip().startswith("{") else {}
