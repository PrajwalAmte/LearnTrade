"""
SEC EDGAR provider — 10-K, 10-Q, 8-K filings with true available_at timestamps.

Uses the SEC EDGAR submissions API (no key required; User-Agent header mandatory).
acceptanceDateTime is the exact UTC moment EDGAR accepted the filing — this gives
pit_level = "full", making SEC EDGAR data safe for validated backtests.

Set LEARNTRADE_SEC_USER_AGENT="Your Name your@email.com" in .env as required by SEC.
Rate limit: max 10 requests/second per SEC policy.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timedelta, timezone
from typing import Iterable, Literal

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

from learntrade.core.types import InstrumentId, Observation
from learntrade.data.providers.base import (
    FetchRequest,
    PitLevel,
    ProviderCapability,
)

logger = logging.getLogger(__name__)

FILING_FORMS = {"10-K", "10-Q", "8-K", "10-K/A", "10-Q/A", "DEF 14A", "S-1", "S-11"}


class SECEDGARProvider:
    id = "sec_edgar"
    capabilities: set[ProviderCapability] = {"filings", "fundamentals"}
    markets: set[str] = {"XNYS", "XNAS", "XASE"}
    pit_level: dict[ProviderCapability, PitLevel] = {"filings": "full", "fundamentals": "full"}
    licence = "SEC EDGAR data is public domain. User-Agent header with contact info required."

    _TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
    _SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
    _FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
    _MIN_INTERVAL = 0.12  # 10 req/s max

    def __init__(self, user_agent: str) -> None:
        if not user_agent or "@" not in user_agent:
            raise ValueError(
                "SEC EDGAR requires a User-Agent with your name and email. "
                "Set LEARNTRADE_SEC_USER_AGENT='Your Name your@email.com' in .env"
            )
        self._user_agent = user_agent
        self._headers = {"User-Agent": user_agent, "Accept": "application/json"}
        self._ticker_cik: dict[str, int] | None = None
        self._last_request_time = 0.0

    def fetch(self, request: FetchRequest) -> Iterable[Observation]:
        self._ensure_ticker_map()
        forms = request.extra.get("forms", FILING_FORMS)
        for instrument_id in sorted(request.instruments):
            cik = self._cik_for(instrument_id.symbol)
            if cik is None:
                logger.debug("No CIK found for %s", instrument_id.symbol)
                continue
            if request.capability == "fundamentals":
                yield from self._fetch_fundamentals(instrument_id, cik, request.since)
                continue
            yield from self._fetch_filings(instrument_id, cik, request.since, request.until, forms)

    def _cik_for(self, symbol: str) -> int | None:
        if not self._ticker_cik:
            return None
        # SEC writes share classes with a dash (BRK-B); our symbols use a dot (BRK.B).
        return self._ticker_cik.get(symbol) or self._ticker_cik.get(symbol.replace(".", "-"))

    def _fetch_fundamentals(
        self, instrument_id: InstrumentId, cik: int, since: datetime
    ) -> Iterable[Observation]:
        """Statements with the TRUE filing date (companyfacts), back to ``since`` minus 2 years
        so the first year in the training window still has a prior year to measure growth."""
        try:
            data = self._get_json(self._FACTS_URL.format(cik=cik))
        except Exception as exc:
            logger.warning("EDGAR company facts error for %s: %s", instrument_id, exc)
            return
        yield from parse_company_facts(instrument_id, data, since - timedelta(days=730))

    def _ensure_ticker_map(self) -> None:
        if self._ticker_cik is not None:
            return
        self._rate_limit()
        try:
            data = self._get_json(self._TICKERS_URL)
            self._ticker_cik = {
                v["ticker"]: int(v["cik_str"]) for v in data.values()
            }
            logger.info("Loaded %d ticker→CIK mappings from SEC EDGAR", len(self._ticker_cik))
        except Exception as exc:
            cause = getattr(getattr(exc, "last_attempt", None), "exception", lambda: None)() or exc
            status = getattr(getattr(cause, "response", None), "status_code", None)
            if status in (403, 429):
                logger.warning(
                    "SEC EDGAR refused the request (HTTP %s). Set LEARNTRADE_SEC_USER_AGENT in .env "
                    "to your real name and email, e.g. 'Jane Doe jane@example.com' (SEC requires it). "
                    "Falling back to Yahoo for company financials.", status)
            else:
                logger.warning("Could not load SEC EDGAR ticker map: %s", cause)
            self._ticker_cik = {}

    def _fetch_filings(
        self,
        instrument_id: InstrumentId,
        cik: int,
        since: datetime,
        until: datetime,
        forms: set[str],
    ) -> Iterable[Observation]:
        self._rate_limit()
        try:
            data = self._get_json(self._SUBMISSIONS_URL.format(cik=cik))
        except Exception as exc:
            logger.warning("EDGAR submissions error for CIK %d: %s", cik, exc)
            return

        recent = data.get("filings", {}).get("recent", {})
        accessions = recent.get("accessionNumber", [])
        filing_dates = recent.get("filingDate", [])
        form_types = recent.get("form", [])
        acceptance_dts = recent.get("acceptanceDateTime", [])
        primary_docs = recent.get("primaryDocument", [])

        for i in range(len(accessions)):
            form = form_types[i] if i < len(form_types) else ""
            if form not in forms:
                continue

            fd_str = filing_dates[i] if i < len(filing_dates) else None
            if not fd_str:
                continue
            event_time = datetime.strptime(fd_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
            if event_time < since or event_time > until:
                continue

            # True available_at: EDGAR acceptance timestamp (UTC)
            adt = acceptance_dts[i] if i < len(acceptance_dts) else None
            if adt:
                try:
                    available_at = datetime.fromisoformat(adt.replace("Z", "+00:00"))
                except ValueError:
                    available_at = event_time + timedelta(hours=18)
            else:
                available_at = event_time + timedelta(hours=18)

            yield Observation(
                instrument_id=instrument_id,
                source_id="sec_edgar",
                kind="filing",
                event_time=event_time,
                available_at=available_at,
                payload={
                    "accession_number": accessions[i],
                    "form": form,
                    "filing_date": fd_str,
                    "cik": cik,
                    "primary_document": primary_docs[i] if i < len(primary_docs) else None,
                    "url": (
                        f"https://www.sec.gov/Archives/edgar/data/{cik}/"
                        f"{accessions[i].replace('-', '')}/{primary_docs[i] if i < len(primary_docs) else ''}"
                    ),
                },
                pit_level="full",
            )

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=10))
    def _get_json(self, url: str) -> dict:
        self._rate_limit()
        with httpx.Client(headers=self._headers, timeout=30) as client:
            resp = client.get(url)
            resp.raise_for_status()
            return resp.json()

    def _rate_limit(self) -> None:
        elapsed = time.time() - self._last_request_time
        if elapsed < self._MIN_INTERVAL:
            time.sleep(self._MIN_INTERVAL - elapsed)
        self._last_request_time = time.time()


# ── Company facts → statements ────────────────────────────────────────────────

# Companies change which XBRL tag they use over the years, so each metric lists tags in order of
# preference; the first tag that has a value for a given period wins.
_DURATION_TAGS: dict[str, list[str]] = {
    "revenue": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax",
                "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueNet",
                "SalesRevenueGoodsNet"],
    "gross_profit": ["GrossProfit"],
    "net_income": ["NetIncomeLoss", "ProfitLoss"],
    "eps": ["EarningsPerShareDiluted", "EarningsPerShareBasicAndDiluted"],
    "cfo": ["NetCashProvidedByUsedInOperatingActivities"],
}
_INSTANT_TAGS: dict[str, list[str]] = {
    "equity": ["StockholdersEquity",
               "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"],
    "assets": ["Assets"],
    "debt": ["LongTermDebt", "LongTermDebtNoncurrent", "DebtAndCapitalLeaseObligations"],
    "shares": ["CommonStockSharesOutstanding"],
}
_SHARES_FALLBACK = ["WeightedAverageNumberOfDilutedSharesOutstanding"]   # duration tag
_PERIOD_DAYS = {"annual": (340, 380), "quarterly": (80, 100)}


def _d(text: str) -> datetime:
    return datetime.strptime(text, "%Y-%m-%d").replace(tzinfo=timezone.utc)


def _entries(gaap: dict, tag: str) -> list[dict]:
    units = (gaap.get(tag) or {}).get("units") or {}
    out: list[dict] = []
    for unit_rows in units.values():
        out.extend(unit_rows)
    return out


def parse_company_facts(
    instrument_id: InstrumentId, facts: dict, since: datetime
) -> list[Observation]:
    """
    Turn an EDGAR ``companyfacts`` document into one observation per annual / quarterly statement.

    For each number the FIRST filing that reported it is used (later filings repeat the same
    figure as a prior-year comparison, or restate it), and ``available_at`` is the filing date of
    the latest of the statement's numbers plus one day, so nothing is used before it was public.
    """
    gaap = ((facts or {}).get("facts") or {}).get("us-gaap") or {}
    if not gaap:
        return []

    # (period kind, period end) -> metric -> (value, filed)
    stmts: dict[tuple[str, str], dict[str, tuple[float, str]]] = {}

    def keep(key: tuple[str, str], metric: str, val: float, filed: str) -> None:
        cur = stmts.setdefault(key, {}).get(metric)
        if cur is None or filed < cur[1]:
            stmts[key][metric] = (float(val), filed)

    def first_filed(rows: list[dict]) -> dict[tuple, dict]:
        best: dict[tuple, dict] = {}
        for r in rows:
            if r.get("val") is None or not r.get("end") or not r.get("filed"):
                continue
            k = (r["end"], r.get("start"))
            if k not in best or r["filed"] < best[k]["filed"]:
                best[k] = r
        return best

    def duration_metric(metric: str, tags: list[str]) -> None:
        done: set[tuple[str, str]] = set()          # periods already filled by a better tag
        for tag in tags:
            for (end, start), r in first_filed(_entries(gaap, tag)).items():
                if not start:
                    continue
                days = (_d(end) - _d(start)).days
                for kind, (lo, hi) in _PERIOD_DAYS.items():
                    if lo <= days <= hi and (kind, end) not in done and not (
                            metric in stmts.get((kind, end), {})):
                        keep((kind, end), metric, r["val"], r["filed"])
                        done.add((kind, end))

    for metric, tags in _DURATION_TAGS.items():
        duration_metric(metric, tags)

    period_ends = {end for (_, end) in stmts}
    for metric, tags in _INSTANT_TAGS.items():
        have: set[str] = set()
        for tag in tags:
            for (end, _start), r in first_filed(_entries(gaap, tag)).items():
                if end in period_ends and end not in have:
                    have.add(end)
                    for kind in ("annual", "quarterly"):
                        if (kind, end) in stmts:
                            keep((kind, end), metric, r["val"], r["filed"])
    # Share count fallback for companies that never report an instant count under the tag above.
    for tag in _SHARES_FALLBACK:
        for (end, start), r in first_filed(_entries(gaap, tag)).items():
            if not start:
                continue
            days = (_d(end) - _d(start)).days
            for kind, (lo, hi) in _PERIOD_DAYS.items():
                if lo <= days <= hi and (kind, end) in stmts and "shares" not in stmts[(kind, end)]:
                    keep((kind, end), "shares", r["val"], r["filed"])

    out: list[Observation] = []
    ingested_at = datetime.now(tz=timezone.utc)
    for (kind, end), metrics in sorted(stmts.items()):
        event_time = _d(end)
        if event_time < since or len(metrics) < 3 or not (
                "net_income" in metrics or "revenue" in metrics):
            continue
        filed = max(f for _, f in metrics.values())
        out.append(Observation(
            instrument_id=instrument_id,
            source_id="sec_edgar",
            kind="fundamental",
            event_time=event_time,
            available_at=_d(filed) + timedelta(days=1),     # public by the end of the filing day
            ingested_at=ingested_at,
            payload={"period": kind, "period_end": end, "filed": filed,
                     **{m: v for m, (v, _) in metrics.items()}},
            source_version=kind,
            pit_level="full",
        ))
    return out
