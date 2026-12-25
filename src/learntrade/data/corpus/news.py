"""
News pipeline helpers: PIT-store observations -> corpus documents -> headlines/evidence.

No LLM is needed for ingestion or headlines. Evidence extraction (LLM, optional,
cached per document) is a separate step so a user without an API key still gets
news in ``analyze`` and the escalation rules.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Any, Iterable

from learntrade.core.types import Observation
from learntrade.data.corpus.store import CorpusStore

logger = logging.getLogger(__name__)

# Headline keywords -> event tags. Deterministic, language-limited (English), and
# deliberately conservative: they only decide whether to *escalate* research,
# never the forecast itself.
EVENT_KEYWORDS: dict[str, tuple[str, ...]] = {
    "earnings": ("earnings", "quarterly results", "q1 results", "q2 results",
                 "q3 results", "q4 results", "profit", "eps"),
    "guidance": ("guidance", "outlook", "forecast cut", "raises forecast", "lowers forecast"),
    "corporate_action": ("dividend", "buyback", "stock split", "merger", "acquisition",
                         "takeover", "rights issue", "delisting"),
}


def ingest_news(observations: Iterable[Observation], corpus: CorpusStore) -> int:
    """Store news observations as corpus documents. Returns number of new documents.

    One document per unique article (title+url) even if several instruments
    matched it; ``instrument_ids`` lists all of them.
    """
    grouped: dict[str, dict[str, Any]] = {}
    for o in observations:
        if o.kind != "news" or o.instrument_id is None:
            continue
        title = o.payload.get("title", "")
        url = o.payload.get("url", "")
        text = f"{title}\n{o.payload.get('summary', '')}\n{url}".strip()
        g = grouped.setdefault(text, {"obs": o, "ids": set(), "title": title, "url": url})
        g["ids"].add(str(o.instrument_id))

    before = corpus.document_count()
    for text, g in grouped.items():
        o: Observation = g["obs"]
        corpus.ingest_document(
            text=text,
            instrument_ids=sorted(g["ids"]),
            available_at=o.available_at.replace(tzinfo=None),
            source_id=o.source_id,
            doc_type="news",
            title=g["title"],
            metadata={"url": g["url"]},
            pit_level=o.pit_level,
        )
    return corpus.document_count() - before


def tag_events(headlines: Iterable[str]) -> set[str]:
    text = " ".join(headlines).lower()
    return {tag for tag, kws in EVENT_KEYWORDS.items() if any(k in text for k in kws)}


def recent_headlines(
    corpus: CorpusStore,
    instrument_id: str,
    as_of: datetime,
    days: int = 14,
    limit: int = 8,
) -> list[str]:
    """Newest-first ``"YYYY-MM-DD: title"`` strings visible at ``as_of``."""
    as_of_naive = as_of.replace(tzinfo=None)
    docs = corpus.list_documents(
        as_of=as_of_naive, doc_type="news", instrument_id=instrument_id,
        since=as_of_naive - timedelta(days=days), limit=limit,
    )
    return [f"{d['available_at']:%Y-%m-%d}: {d['title']}" for d in docs]


def evidence_summary_for(
    corpus: CorpusStore, instrument_id: str, as_of: datetime, days: int = 14
) -> dict[str, float]:
    """Mean of recent extracted-evidence features for one instrument (empty if none)."""
    from learntrade.llm.extraction.feature_bridge import FEATURE_NAMES, evidence_to_features

    as_of_naive = as_of.replace(tzinfo=None)
    evs = [
        e for e in corpus.load_evidence(as_of_naive, since=as_of_naive - timedelta(days=days))
        if instrument_id in e.instrument_ids
    ]
    if not evs:
        return {}
    acc: dict[str, list[float]] = defaultdict(list)
    for e in evs:
        for k, v in evidence_to_features(e).items():
            acc[k].append(float(v))
    return {k: sum(acc[k]) / len(acc[k]) for k in FEATURE_NAMES}
