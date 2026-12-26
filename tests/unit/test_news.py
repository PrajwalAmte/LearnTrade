"""News: reading feeds, storing each article once, and never showing one before it was published."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

from learntrade.core.types import InstrumentId, Observation
from learntrade.data.news import NewsStore, recent_headlines
from learntrade.data.providers.base import FetchRequest
from learntrade.data.providers.news import (
    GDELTNewsProvider,
    GoogleNewsProvider,
    RSSNewsProvider,
    company_search_name,
    parse_rss,
)
from learntrade.data.store import PITStore

RSS = """<?xml version="1.0"?><rss version="2.0"><channel>
<item><title>Reliance posts record quarterly results</title>
<description>&lt;p&gt;Profit up 12%&lt;/p&gt;</description>
<link>http://x/1</link><pubDate>Mon, 15 Jan 2024 10:00:00 GMT</pubDate></item>
<item><title>No timestamp article</title><link>http://x/2</link></item>
<item><title>Too old</title><link>http://x/3</link>
<pubDate>Mon, 01 Jan 2023 10:00:00 GMT</pubDate></item>
</channel></rss>"""
PUBLISHED = datetime(2024, 1, 15, 10, tzinfo=UTC)
JANUARY = FetchRequest("news", datetime(2024, 1, 1, tzinfo=UTC), datetime(2024, 2, 1, tzinfo=UTC),
                       {InstrumentId("XNSE:RELIANCE")}, {"names": {"XNSE:RELIANCE": "Reliance Industries Limited"}})


def article(iid: str, title: str, url: str) -> Observation:
    return Observation(instrument_id=InstrumentId(iid), source_id="rss", kind="news", event_time=PUBLISHED,
                       available_at=PUBLISHED, payload={"title": title, "summary": "", "url": url})


def test_feeds_are_read_without_their_html():
    items = parse_rss(RSS)
    assert items[0]["summary"] == "Profit up 12%" and items[0]["published"] == PUBLISHED
    assert items[1]["published"] is None
    assert parse_rss("not a feed") == []


def test_articles_without_a_time_or_outside_the_period_are_dropped(monkeypatch):
    source = RSSNewsProvider(["http://feed/{ticker}"])
    monkeypatch.setattr(source, "_get", lambda url: SimpleNamespace(text=RSS))
    out = list(source.fetch(JANUARY))
    assert [o.payload["title"] for o in out] == ["Reliance posts record quarterly results"]
    assert out[0].available_at == PUBLISHED


def test_google_news_is_searched_by_the_company_name(monkeypatch):
    asked = {}
    source = GoogleNewsProvider()
    monkeypatch.setattr(source, "_get", lambda url, params: asked.update(params) or SimpleNamespace(text=RSS))
    assert len(list(source.fetch(JANUARY))) == 1
    assert asked["q"].startswith('"Reliance Industries" (') and asked["gl"] == "IN"
    assert company_search_name("Apple Inc.", "AAPL") == "Apple"
    assert company_search_name(None, "AAPL") == "AAPL"


def test_gdelt_errors_sent_as_plain_text_give_no_articles(monkeypatch):
    source = GDELTNewsProvider()
    monkeypatch.setattr(source, "_get", lambda url, params: SimpleNamespace(text="Please limit requests"))
    assert list(source.fetch(JANUARY)) == []


def test_two_articles_at_the_same_moment_are_both_kept(tmp_path):
    with PITStore(tmp_path) as store:
        store.ingest([article("XNSE:TCS", "A", "u1"), article("XNSE:TCS", "B", "u2")])
        found = store.query_observations(as_of=PUBLISHED + timedelta(days=1),
                                         since=PUBLISHED - timedelta(days=1), kind="news")
    assert found.height == 2


def test_an_article_is_stored_once_and_shown_only_after_it_was_published(tmp_path):
    both = [article("XNSE:TCS", "Sector news", "u"), article("XNSE:INFY", "Sector news", "u")]
    assert recent_headlines(tmp_path, "XNSE:INFY", PUBLISHED) == []             # nothing downloaded yet
    with NewsStore(tmp_path) as news:
        assert news.add(both) == 1 and news.add(both) == 0
    assert recent_headlines(tmp_path, "XNSE:INFY", PUBLISHED + timedelta(days=1)) == ["2024-01-15: Sector news"]
    assert recent_headlines(tmp_path, "XNSE:INFY", PUBLISHED - timedelta(hours=1)) == []
    assert recent_headlines(tmp_path, "XNSE:INFY", PUBLISHED + timedelta(days=30), days=7) == []
    assert recent_headlines(tmp_path, "XNSE:WIPRO", PUBLISHED + timedelta(days=1)) == []
