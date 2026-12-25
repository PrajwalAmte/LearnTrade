"""
What other people say: broker calls found in news headlines, and analyst consensus.

Two outside sources, both shown with their origin and date and never mixed into LearnTrade's own
numbers:

  * Broker calls in headlines. News feeds carry lines like "Jefferies upgrades TCS to Buy, raises
    target to Rs 4,600". A pattern match pulls out the broker, the rating and the target price.
    Only lines naming a known broker plus a rating or a target are kept.
  * Analyst consensus: how many analysts rate a stock buy / hold / sell and the average target
    price, read from the public Yahoo Finance analysis page. That page is a website, not a
    supported data feed, so it can change or refuse; when it does, consensus is simply not shown.

Analysts' targets are opinions and tend to be optimistic; the page says so.
"""

from __future__ import annotations

import json
import logging
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx

logger = logging.getLogger(__name__)

# Fictional firms used by the demo workspace's sample headlines.
DEMO_BROKERS = ["Halden Securities", "Corvale Capital", "Northgate Research", "Ember Street Partners"]

BROKERS = DEMO_BROKERS + [
    "Motilal Oswal", "Jefferies", "Nomura", "CLSA", "Kotak Securities", "Kotak Institutional Equities",
    "ICICI Securities", "ICICI Direct", "HDFC Securities", "Axis Securities", "Axis Direct",
    "Goldman Sachs", "Morgan Stanley", "Citi", "Citigroup", "JPMorgan", "J.P. Morgan", "Macquarie",
    "UBS", "BofA Securities", "Bank of America", "Emkay", "Nuvama", "Prabhudas Lilladher",
    "Anand Rathi", "Sharekhan", "Systematix", "Elara", "Antique", "Ambit", "Investec", "HSBC",
    "Bernstein", "Barclays", "Credit Suisse", "Deutsche Bank", "IIFL Securities", "Philip Capital",
    "Choice Broking", "Geojit", "SBI Securities", "SBICAP Securities", "Religare", "Edelweiss",
    "Dolat Capital", "Centrum", "Keynote", "Monarch", "JM Financial", "Equirus", "Ventura",
    "Wells Fargo", "Piper Sandler", "Evercore", "Raymond James", "RBC", "Mizuho", "Daiwa",
]
_BROKER_RE = re.compile(r"\b(" + "|".join(re.escape(b) for b in sorted(BROKERS, key=len, reverse=True)) + r")\b", re.I)

_BUY = r"strong buy|buy|accumulate|add|outperform|overweight|positive|top pick|bullish"
_HOLD = r"hold|neutral|equal[- ]weight|market perform|in[- ]line|sector perform|mkt perform"
_SELL = r"sell|reduce|underperform|underweight|negative|bearish"
_RATING_RE = re.compile(rf"\b(?P<buy>{_BUY})\b|\b(?P<hold>{_HOLD})\b|\b(?P<sell>{_SELL})\b", re.I)
_TARGET_RE = re.compile(
    r"(?:target(?:\s+price)?|\bTP\b|\bPT\b)[^\d₹$€£]{0,30}(?:Rs\.?|₹|INR|\$|USD)?\s*([\d][\d,]*(?:\.\d+)?)", re.I)
_AFTER_RE = re.compile(r"\b(upgrades?|downgrades?|maintains?|reiterates?|initiates?|retains?|raises?|cuts?|lowers?)\b", re.I)


def parse_broker_call(title: str) -> dict[str, Any] | None:
    """{broker, rating, target, action} from a headline, or None if it is not a broker call."""
    if not title:
        return None
    b = _BROKER_RE.search(title)
    if not b:
        return None
    rating = None
    for m in _RATING_RE.finditer(title):
        # Skip ratings that are really part of another word group ("add" in "address" is guarded
        # by \b; "hold" in "stake hold" is rare in headlines naming a broker).
        rating = "buy" if m.group("buy") else "hold" if m.group("hold") else "sell"
        break
    t = _TARGET_RE.search(title)
    target = None
    if t:
        try:
            target = float(t.group(1).replace(",", ""))
        except ValueError:
            target = None
    if rating is None and target is None:
        return None
    a = _AFTER_RE.search(title)
    return {"broker": b.group(1), "rating": rating, "target": target,
            "action": a.group(1).lower() if a else None}


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower().replace("&", " and ")).strip()


def is_about(title: str, symbol: str, name: str | None) -> bool:
    """Whether a headline is about THIS company. A news search for one stock also returns
    roundups ("3 Buy picks by Motilal Oswal") and other companies' calls; those do not belong
    on this stock's page, so the headline must name the company (or its ticker)."""
    t = f" {_norm(title)} "
    candidates = {_norm(symbol)}
    if name:
        n = _norm(name)
        for suffix in (" limited", " ltd", " inc", " corporation", " corp", " plc", " company"):
            n = n.removesuffix(suffix)
        candidates.add(n)
        candidates.add(n.replace(" and ", " "))
        words = n.split()
        if len(words) >= 2:
            candidates.add(" ".join(words[:2]))
    candidates.discard("")
    return any(f" {c} " in t for c in candidates if len(c) >= 2)


def broker_calls(corpus: Any, instrument_id: str, as_of: datetime, days: int = 90,
                 limit: int = 12, name: str | None = None) -> list[dict[str, Any]]:
    """Broker calls found in stored headlines for one stock, newest first, with date and link.
    Only headlines that name the company (or ticker) count; repeats of the same headline are merged."""
    as_of_naive = as_of.replace(tzinfo=None)
    docs = corpus.list_documents(as_of=as_of_naive, doc_type="news", instrument_id=instrument_id,
                                 since=as_of_naive - timedelta(days=days), limit=200)
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    symbol = instrument_id.split(":")[-1]
    for d in docs:
        title = d.get("title") or ""
        call = parse_broker_call(title)
        if call is None or not is_about(title, symbol, name):
            continue
        key = _norm(title)[:70]
        if key in seen:
            continue
        seen.add(key)
        meta = d.get("metadata")
        if isinstance(meta, str):
            try:
                meta = json.loads(meta)
            except ValueError:
                meta = {}
        out.append({**call, "date": f"{d['available_at']:%Y-%m-%d}", "title": d["title"],
                    "url": (meta or {}).get("url"), "source": d.get("source_id")})
        if len(out) >= limit:
            break
    return out


def summarise_calls(calls: list[dict[str, Any]], price: float | None) -> dict[str, Any]:
    """Counts and the average target across the broker calls seen (one latest call per broker)."""
    latest: dict[str, dict[str, Any]] = {}
    for c in calls:                                  # newest first: keep the first per broker
        latest.setdefault(c["broker"].lower(), c)
    ratings = [c["rating"] for c in latest.values() if c["rating"]]
    targets = [c["target"] for c in latest.values() if c["target"]]
    out: dict[str, Any] = {
        "brokers": len(latest),
        "buy": ratings.count("buy"), "hold": ratings.count("hold"), "sell": ratings.count("sell"),
    }
    if targets and price:
        mean = sum(targets) / len(targets)
        out.update(mean_target=round(mean, 2), upside=round(mean / price - 1, 4))
    return out


# ── Analyst consensus (Yahoo Finance analysis page) ──────────────────────────────────────────

_UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
                     "(KHTML, like Gecko) Chrome/126.0 Safari/537.36"}
_PAGE = "https://finance.yahoo.com/quote/{ticker}/analysis/"
_MIN_GAP = 1.0
_last_call = 0.0


def parse_consensus(page_html: str) -> dict[str, Any] | None:
    """Pull analyst counts and targets out of the JSON blobs embedded in the analysis page."""
    fin: dict[str, Any] = {}
    trend: dict[str, Any] = {}
    for blob in re.findall(r'<script type="application/json"[^>]*>(.*?)</script>', page_html, re.S):
        if "recommendationTrend" not in blob and "targetMeanPrice" not in blob:
            continue
        try:
            body = json.loads(json.loads(blob).get("body") or "{}")
            res = body["quoteSummary"]["result"][0]
        except (ValueError, KeyError, IndexError, TypeError):
            continue
        fin = fin or res.get("financialData") or {}
        t = (res.get("recommendationTrend") or {}).get("trend") or []
        trend = trend or (t[0] if t else {})
    if not fin and not trend:
        return None
    g = lambda k: (fin.get(k) or {}).get("raw") if isinstance(fin.get(k), dict) else fin.get(k)
    buy = int(trend.get("strongBuy", 0)) + int(trend.get("buy", 0))
    sell = int(trend.get("sell", 0)) + int(trend.get("strongSell", 0))
    hold = int(trend.get("hold", 0))
    n = g("numberOfAnalystOpinions") or (buy + hold + sell)
    if not n:
        return None
    price, mean = g("currentPrice"), g("targetMeanPrice")
    return {
        "analysts": int(n), "buy": buy, "hold": hold, "sell": sell, "key": fin.get("recommendationKey"),
        "target_mean": mean, "target_low": g("targetLowPrice"), "target_high": g("targetHighPrice"),
        "price": price, "upside": round(mean / price - 1, 4) if mean and price else None,
        "source": "Yahoo Finance analyst page",
    }


def fetch_consensus(ticker: str, cache_path: Path | None = None, max_age_hours: float = 24,
                    cache_only: bool = False) -> dict[str, Any] | None:
    """Consensus for a Yahoo ticker (e.g. TCS.NS), cached for a day. None if unavailable.
    With ``cache_only`` nothing is downloaded (used where many stocks are shown at once)."""
    global _last_call
    cache: dict[str, Any] = {}
    if cache_path:
        try:
            cache = json.loads(Path(cache_path).read_text())
        except (FileNotFoundError, ValueError):
            cache = {}
        hit = cache.get(ticker)
        # A failed lookup (rate limit, changed page) is remembered for 15 minutes only, so a
        # temporary refusal does not hide the consensus for a whole day.
        ttl = max_age_hours * 3600 if hit and hit.get("data") else 900
        if hit and time.time() - hit["at"] < ttl:
            return hit["data"]
        if cache_only:
            return hit["data"] if hit else None
    elif cache_only:
        return None
    wait = _MIN_GAP - (time.time() - _last_call)
    if wait > 0:
        time.sleep(wait)
    _last_call = time.time()
    try:
        r = httpx.get(_PAGE.format(ticker=ticker), headers=_UA, timeout=20, follow_redirects=True)
        r.raise_for_status()
        data = parse_consensus(r.text)
    except Exception as exc:
        logger.info("Analyst consensus not available for %s: %s", ticker, exc)
        data = None
    if cache_path:
        cache[ticker] = {"at": time.time(), "data": data}
        try:
            Path(cache_path).write_text(json.dumps(cache))
        except OSError:
            pass
    return data
