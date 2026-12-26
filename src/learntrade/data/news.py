"""
Stored news headlines (``data/corpus.duckdb``).

An article is stored once, with every company it was found for. Queries take ``as_of`` and leave out
anything published later.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import duckdb

from learntrade.core.types import Observation


class NewsStore:
    def __init__(self, data_dir: Path) -> None:
        data_dir.mkdir(parents=True, exist_ok=True)
        self._con = duckdb.connect(str(news_file(data_dir)))
        self._con.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                doc_id         VARCHAR PRIMARY KEY,
                instrument_ids JSON,
                available_at   TIMESTAMP NOT NULL,
                ingested_at    TIMESTAMP NOT NULL,
                source_id      VARCHAR NOT NULL,
                doc_type       VARCHAR NOT NULL,
                title          VARCHAR,
                body           VARCHAR,
                metadata       JSON
            )
        """)

    def add(self, observations: Iterable[Observation]) -> int:
        """Store articles; returns how many were new."""
        articles: dict[str, tuple[Observation, set[str]]] = {}
        for o in observations:
            if o.kind == "news" and o.instrument_id is not None:
                text = "\n".join([o.payload.get("title", ""), o.payload.get("summary", ""),
                                  o.payload.get("url", "")]).strip()
                articles.setdefault(text, (o, set()))[1].add(str(o.instrument_id))
        before = self.count()
        for text, (o, ids) in articles.items():
            self._con.execute(
                "INSERT OR IGNORE INTO documents (doc_id, instrument_ids, available_at, ingested_at, "
                "source_id, doc_type, title, body, metadata) VALUES (?, ?, ?, ?, ?, 'news', ?, ?, ?)",
                ["sha256:" + hashlib.sha256(text.encode()).hexdigest(), json.dumps(sorted(ids)),
                 o.available_at.astimezone(UTC).replace(tzinfo=None),
                 datetime.now(UTC).replace(tzinfo=None), o.source_id,
                 o.payload.get("title", ""), text, json.dumps({"url": o.payload.get("url", "")})])
        return self.count() - before

    def articles(self, instrument_id: str, as_of: datetime, days: int, limit: int) -> list[dict[str, Any]]:
        """One company's articles from the last ``days`` days, newest first."""
        until = as_of.replace(tzinfo=None)
        cur = self._con.execute(
            "SELECT available_at, source_id, title, metadata FROM documents "
            "WHERE doc_type = 'news' AND available_at <= ? AND available_at >= ? "
            "AND json_contains(instrument_ids, ?) ORDER BY available_at DESC LIMIT ?",
            [until, until - timedelta(days=days), f'"{instrument_id}"', limit])
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, row, strict=True)) for row in cur.fetchall()]

    def headlines(self, instrument_id: str, as_of: datetime, days: int = 14, limit: int = 8) -> list[str]:
        """``"YYYY-MM-DD: title"`` lines, newest first."""
        return [f"{a['available_at']:%Y-%m-%d}: {a['title']}"
                for a in self.articles(instrument_id, as_of, days, limit)]

    def count(self) -> int:
        return int(self._con.execute("SELECT COUNT(*) FROM documents").fetchall()[0][0])

    def close(self) -> None:
        self._con.close()

    def __enter__(self) -> NewsStore:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def news_file(data_dir: Path) -> Path:
    return Path(data_dir) / "corpus.duckdb"


def recent_headlines(data_dir: Path, instrument_id: str, as_of: datetime, **window: int) -> list[str]:
    """Stored headlines for one company; none if no news was ever downloaded."""
    if not news_file(data_dir).exists():
        return []
    with NewsStore(data_dir) as news:
        return news.headlines(instrument_id, as_of, **window)
