"""
Corpus store — Parquet + DuckDB FTS for filings, transcripts and news.

Each document is stored once, keyed by its SHA-256 content hash.
Full-text search uses DuckDB's built-in FTS extension.
Extracted evidence (Phase 4) will reference documents by doc_id.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import polars as pl


def _to_pl(result: Any) -> pl.DataFrame:
    # `result` is the connection after execute(); rebuild the frame from its rows (the arrow
    # shortcut on a connection is deprecated and warns on every call).
    cols = [d[0] for d in result.description]
    rows = result.fetchall()
    return pl.DataFrame(rows, schema=cols, orient="row", infer_schema_length=None) if rows \
        else pl.DataFrame({c: [] for c in cols})


class CorpusStore:
    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._con = duckdb.connect(str(db_path))
        self._init_schema()

    def _init_schema(self) -> None:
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
                metadata       JSON,
                pit_level      VARCHAR NOT NULL DEFAULT 'partial'
            )
        """)
        self._con.execute("""
            CREATE TABLE IF NOT EXISTS evidence (
                doc_id       VARCHAR PRIMARY KEY,
                available_at TIMESTAMP NOT NULL,
                extracted_at TIMESTAMP NOT NULL,
                evidence     JSON NOT NULL
            )
        """)
        # DuckDB FTS index — created lazily on first search
        self._fts_ready = False

    def _ensure_fts(self) -> None:
        if self._fts_ready:
            return
        try:
            self._con.execute("""
                PRAGMA create_fts_index(
                    'documents', 'doc_id', 'title', 'body',
                    stemmer='english', stopwords='english',
                    ignore='(\\.|[^a-z])+', strip_accents=1,
                    lower=1, overwrite=1
                )
            """)
            self._fts_ready = True
        except Exception:
            self._fts_ready = True  # FTS may not be supported; fallback to LIKE

    def ingest_document(
        self,
        text: str,
        instrument_ids: list[str],
        available_at: datetime,
        source_id: str,
        doc_type: str,
        title: str = "",
        metadata: dict[str, Any] | None = None,
        pit_level: str = "partial",
    ) -> str:
        """Ingest a document; return its doc_id. Idempotent on re-ingest."""
        doc_id = "sha256:" + hashlib.sha256(text.encode()).hexdigest()
        self._con.execute(
            """
            INSERT OR IGNORE INTO documents
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                doc_id,
                json.dumps(instrument_ids),
                available_at,
                datetime.now(timezone.utc).replace(tzinfo=None),
                source_id,
                doc_type,
                title,
                text,
                json.dumps(metadata or {}),
                pit_level,
            ],
        )
        self._fts_ready = False  # index needs rebuild
        return doc_id

    def search(
        self,
        query: str,
        as_of: datetime,
        instrument_id: str | None = None,
        limit: int = 20,
    ) -> pl.DataFrame:
        """Return documents matching query, visible at as_of."""
        self._ensure_fts()
        base_filter = "available_at <= ?"
        params: list[Any] = [as_of]
        if instrument_id:
            base_filter += " AND json_contains(instrument_ids, ?)"
            params.append(f'"{instrument_id}"')

        try:
            result = _to_pl(self._con.execute(
                f"""
                SELECT doc_id, instrument_ids, available_at, source_id, doc_type, title,
                       fts_main_documents.match_bm25(doc_id, ?) AS score
                FROM documents
                WHERE {base_filter}
                  AND score IS NOT NULL
                ORDER BY score DESC
                LIMIT ?
                """,
                [query] + params + [limit],
            ))
        except Exception:
            # Fallback: simple LIKE search
            result = _to_pl(self._con.execute(
                f"""
                SELECT doc_id, instrument_ids, available_at, source_id, doc_type, title,
                       1.0 AS score
                FROM documents
                WHERE {base_filter}
                  AND (title ILIKE ? OR body ILIKE ?)
                ORDER BY available_at DESC
                LIMIT ?
                """,
                params + [f"%{query}%", f"%{query}%", limit],
            ))
        return result

    def get_document(self, doc_id: str) -> dict[str, Any] | None:
        rows = self._con.execute(
            "SELECT * FROM documents WHERE doc_id = ?", [doc_id]
        ).fetchall()
        if not rows:
            return None
        cols = [d[0] for d in self._con.description]
        return dict(zip(cols, rows[0]))

    def list_documents(
        self,
        as_of: datetime,
        doc_type: str | None = None,
        instrument_id: str | None = None,
        since: datetime | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """Newest-first documents visible at ``as_of`` (``available_at <= as_of``)."""
        where, params = ["available_at <= ?"], [as_of]
        if doc_type:
            where.append("doc_type = ?")
            params.append(doc_type)
        if since:
            where.append("available_at >= ?")
            params.append(since)
        if instrument_id:
            where.append("json_contains(instrument_ids, ?)")
            params.append(f'"{instrument_id}"')
        cur = self._con.execute(
            "SELECT doc_id, instrument_ids, available_at, source_id, doc_type, title, "
            "body, metadata FROM documents WHERE " + " AND ".join(where)
            + " ORDER BY available_at DESC LIMIT ?",
            params + [limit],
        )
        cols = [d[0] for d in cur.description]
        out = [dict(zip(cols, r)) for r in cur.fetchall()]
        for row in out:
            row["instrument_ids"] = json.loads(row["instrument_ids"] or "[]")
        return out

    def save_evidence(self, evidence: Any) -> None:
        """Persist one ExtractedEvidence (keyed by doc_id; extracted once, never redone)."""
        self._con.execute(
            "INSERT OR REPLACE INTO evidence VALUES (?, ?, ?, ?)",
            [evidence.doc_id, evidence.available_at, datetime.now(timezone.utc).replace(tzinfo=None),
             evidence.model_dump_json()],
        )

    def unextracted_documents(
        self, as_of: datetime, doc_type: str | None = "news", limit: int = 200
    ) -> list[dict[str, Any]]:
        """Documents visible at ``as_of`` that have no evidence row yet."""
        where, params = ["d.available_at <= ?", "e.doc_id IS NULL"], [as_of]
        if doc_type:
            where.append("d.doc_type = ?")
            params.append(doc_type)
        cur = self._con.execute(
            "SELECT d.doc_id, d.instrument_ids, d.available_at, d.title, d.body "
            "FROM documents d LEFT JOIN evidence e ON d.doc_id = e.doc_id WHERE "
            + " AND ".join(where) + " ORDER BY d.available_at DESC LIMIT ?",
            params + [limit],
        )
        cols = [c[0] for c in cur.description]
        out = [dict(zip(cols, r)) for r in cur.fetchall()]
        for row in out:
            row["instrument_ids"] = json.loads(row["instrument_ids"] or "[]")
        return out

    def load_evidence(
        self, as_of: datetime, since: datetime | None = None
    ) -> list[Any]:
        """Evidence visible at ``as_of`` (PIT: ``available_at <= as_of``)."""
        from learntrade.llm.extraction.schemas import ExtractedEvidence

        where, params = ["available_at <= ?"], [as_of]
        if since:
            where.append("available_at >= ?")
            params.append(since)
        rows = self._con.execute(
            "SELECT evidence FROM evidence WHERE " + " AND ".join(where)
            + " ORDER BY available_at", params,
        ).fetchall()
        return [ExtractedEvidence.model_validate_json(r[0]) for r in rows]

    def document_count(self) -> int:
        return self._con.execute("SELECT COUNT(*) FROM documents").fetchone()[0]

    def close(self) -> None:
        self._con.close()
