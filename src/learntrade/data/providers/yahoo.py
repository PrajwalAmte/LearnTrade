"""
Yahoo Finance provider — EOD bars via the v8 chart API.

pit_level = "none": Yahoo has no restatement vintages, so available_at is set
to the ingestion time. Use this data for research only, never for validated
backtests (which will show a PIT-level warning in their reports).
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

# Yahoo suffix by MIC
_MIC_SUFFIX: dict[str, str] = {
    "XLON": ".L",
    "XETR": ".DE",
    "XTKS": ".T",
    "XBOM": ".BO",
    "XNSE": ".NS",
    "XASX": ".AX",
    "XHKG": ".HK",
    "XTSE": ".TO",
    "XPAR": ".PA",
    "XAMS": ".AS",
}


# Index benchmarks whose Yahoo symbol is not "<symbol><suffix>".
_SYMBOL_ALIAS: dict[str, str] = {
    "XNSE:NIFTY50": "^NSEI",
    "XBOM:SENSEX": "^BSESN",
    "XNSE:NIFTY500": "^CRSLDX",
}


# Yahoo's statement series -> our metric names. Fetched for both annual and quarterly periods.
_FUNDAMENTAL_FIELDS: dict[str, str] = {
    "TotalRevenue": "revenue",
    "GrossProfit": "gross_profit",
    "NetIncome": "net_income",
    "DilutedEPS": "eps",
    "StockholdersEquity": "equity",
    "OrdinarySharesNumber": "shares",
    "TotalAssets": "assets",
    "TotalDebt": "debt",
    "OperatingCashFlow": "cfo",
}

# Yahoo gives the period-end date but not the filing date. A statement is treated as public
# this many days AFTER its period ends (deliberately on the late side of typical filing
# deadlines, so the model never sees a number before the market could have).
FUNDAMENTAL_LAG_DAYS: dict[str, int] = {"quarterly": 60, "annual": 90}


class YahooProvider:
    id = "yahoo"
    capabilities: set[ProviderCapability] = {"bars_daily", "fundamentals", "corporate_actions"}
    markets: Literal["*"] = "*"
    pit_level: dict[ProviderCapability, PitLevel] = {"bars_daily": "none", "fundamentals": "partial",
                                                  "corporate_actions": "partial"}
    licence = (
        "Yahoo Finance data is for personal, non-commercial research use only. "
        "See https://legal.yahoo.com/us/en/yahoo/terms/product-atos/apiforydn/index.html"
    )

    _CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
    _HEADERS = {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
        "Accept": "application/json",
    }
    # Minimum seconds between requests (Yahoo informal rate limit)
    _MIN_INTERVAL = 0.3

    def __init__(self) -> None:
        self._last_request_time = 0.0

    _FUNDAMENTALS_URL = (
        "https://query1.finance.yahoo.com/ws/fundamentals-timeseries/v1/finance/timeseries/{ticker}"
    )

    def fetch(self, request: FetchRequest) -> Iterable[Observation]:
        for instrument_id in sorted(request.instruments):
            if request.capability == "fundamentals":
                yield from self._fetch_fundamentals(instrument_id)
            elif request.capability == "corporate_actions":
                yield from self._fetch_splits(instrument_id)
            else:
                yield from self._fetch_bars(instrument_id, request.since, request.until)

    def _fetch_splits(self, instrument_id: InstrumentId) -> Iterable[Observation]:
        """Stock splits (ex-dates and ratios), needed to put per-share financials and
        split-adjusted prices in the same units; and dividends, for portfolio returns."""
        ticker = self._to_yahoo_ticker(instrument_id)
        if ticker.startswith("^"):
            return
        self._rate_limit()
        try:
            with httpx.Client(headers=self._HEADERS, timeout=30) as client:
                resp = client.get(self._CHART_URL.format(ticker=ticker), params={
                    "interval": "1mo", "period1": 946684800,
                    "period2": int(datetime.now(tz=timezone.utc).timestamp()),
                    "events": "div,split"})
                resp.raise_for_status()
                data = resp.json()
        except Exception as exc:
            logger.warning("Yahoo splits error for %s: %s", ticker, exc)
            return
        yield from parse_splits(instrument_id, data)
        yield from parse_dividends(instrument_id, data)

    def _fetch_fundamentals(self, instrument_id: InstrumentId) -> Iterable[Observation]:
        """Annual and quarterly statements. Indices/ETFs simply return nothing."""
        ticker = self._to_yahoo_ticker(instrument_id)
        if ticker.startswith("^"):
            return
        self._rate_limit()
        types = ",".join(
            f"{period}{field}" for period in ("annual", "quarterly") for field in _FUNDAMENTAL_FIELDS
        )
        try:
            with httpx.Client(headers=self._HEADERS, timeout=30) as client:
                resp = client.get(
                    self._FUNDAMENTALS_URL.format(ticker=ticker),
                    params={"type": types, "merge": "false", "period1": 1100000000,
                            "period2": int(datetime.now(tz=timezone.utc).timestamp()) + 86400 * 400},
                )
                resp.raise_for_status()
                data = resp.json()
        except Exception as exc:
            logger.warning("Yahoo fundamentals error for %s: %s", ticker, exc)
            return
        yield from parse_fundamentals(instrument_id, data)

    def _fetch_bars(
        self, instrument_id: InstrumentId, since: datetime, until: datetime
    ) -> Iterable[Observation]:
        ticker = self._to_yahoo_ticker(instrument_id)
        self._rate_limit()
        try:
            data = self._get_chart(ticker, since, until)
        except httpx.HTTPStatusError as exc:
            logger.warning("Yahoo Finance HTTP %s for %s", exc.response.status_code, ticker)
            return
        except Exception as exc:
            logger.warning("Yahoo Finance error for %s: %s", ticker, exc)
            return

        result = (data.get("chart") or {}).get("result") or []
        if not result:
            logger.debug("No Yahoo data for %s", ticker)
            return

        result = result[0]
        meta = result.get("meta") or {}
        if meta.get("instrumentType"):
            # What kind of asset this is (EQUITY, ETF, INDEX, MUTUALFUND): funds and indices are
            # not companies and must not be scored like one.
            today = datetime.now(tz=timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
            yield Observation(
                instrument_id=instrument_id, source_id="yahoo", kind="other",
                event_time=today, available_at=datetime.now(tz=timezone.utc),
                payload={"instrument_type": meta.get("instrumentType"),
                         "name": meta.get("longName") or meta.get("shortName")},
                source_version="instrument_meta", pit_level="none",
            )
        timestamps = result.get("timestamp") or []
        quote = (result.get("indicators") or {}).get("quote") or [{}]
        quote = quote[0]
        adjclose_list = (
            ((result.get("indicators") or {}).get("adjclose") or [{}])[0]
            .get("adjclose") or [None] * len(timestamps)
        )
        ingested_at = datetime.now(tz=timezone.utc)

        for i, ts in enumerate(timestamps):
            event_time = datetime.fromtimestamp(ts, tz=timezone.utc)
            # Skip days outside the requested range
            if event_time < since or event_time > until:
                continue
            yield Observation(
                instrument_id=instrument_id,
                source_id="yahoo",
                kind="bar",
                event_time=event_time,
                available_at=ingested_at,  # no PIT guarantee
                payload={
                    "open": quote.get("open", [None])[i],
                    "high": quote.get("high", [None])[i],
                    "low": quote.get("low", [None])[i],
                    "close": quote.get("close", [None])[i],
                    "volume": quote.get("volume", [None])[i],
                    "adj_close": adjclose_list[i],
                },
                pit_level="none",
            )

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=10))
    def _get_chart(self, ticker: str, since: datetime, until: datetime) -> dict:
        with httpx.Client(headers=self._HEADERS, timeout=30) as client:
            resp = client.get(
                self._CHART_URL.format(ticker=ticker),
                params={
                    "interval": "1d",
                    "period1": int(since.timestamp()),
                    "period2": int(until.timestamp()),
                    "events": "div,splits",
                },
            )
            resp.raise_for_status()
            return resp.json()

    def _rate_limit(self) -> None:
        elapsed = time.time() - self._last_request_time
        if elapsed < self._MIN_INTERVAL:
            time.sleep(self._MIN_INTERVAL - elapsed)
        self._last_request_time = time.time()

    def _to_yahoo_ticker(self, instrument_id: InstrumentId) -> str:
        alias = _SYMBOL_ALIAS.get(str(instrument_id))
        if alias:
            return alias
        suffix = _MIC_SUFFIX.get(instrument_id.mic, "")
        symbol = instrument_id.symbol
        if instrument_id.mic in ("XNYS", "XNAS") and "." in symbol:
            symbol = symbol.replace(".", "-")   # Yahoo writes BRK.B as BRK-B
        return f"{symbol}{suffix}"


def parse_fundamentals(instrument_id: InstrumentId, data: dict) -> list[Observation]:
    """
    Turn a Yahoo fundamentals-timeseries response into one observation per statement.

    event_time is the period end; available_at is the period end plus a conservative
    reporting lag (``FUNDAMENTAL_LAG_DAYS``), because the real filing date is not provided.
    """
    by_period: dict[tuple[str, str], dict] = {}
    results = ((data or {}).get("timeseries") or {}).get("result") or []
    for res in results:
        types = (res.get("meta") or {}).get("type") or []
        if not types:
            continue
        series = types[0]
        for period in ("annual", "quarterly"):
            if not series.startswith(period):
                continue
            name = _FUNDAMENTAL_FIELDS.get(series[len(period):])
            if name is None:
                continue
            for item in res.get(series) or []:
                if not item:
                    continue
                raw = ((item.get("reportedValue") or {}).get("raw"))
                end = item.get("asOfDate")
                if raw is None or not end:
                    continue
                by_period.setdefault((period, end), {})[name] = float(raw)
    ingested_at = datetime.now(tz=timezone.utc)
    out: list[Observation] = []
    for (period, end), metrics in sorted(by_period.items()):
        try:
            event_time = datetime.strptime(end, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        except ValueError:
            continue
        out.append(Observation(
            instrument_id=instrument_id,
            source_id="yahoo",
            kind="fundamental",
            event_time=event_time,
            available_at=event_time + timedelta(days=FUNDAMENTAL_LAG_DAYS[period]),
            ingested_at=ingested_at,
            payload={"period": period, "period_end": end, **metrics},
            source_version=period,
            pit_level="partial",
        ))
    return out


def parse_splits(instrument_id: InstrumentId, data: dict) -> list[Observation]:
    """Yahoo chart ``events.splits`` -> one observation per split (ratio 4.0 means 4-for-1)."""
    result = ((data or {}).get("chart") or {}).get("result") or []
    splits = ((result[0] if result else {}).get("events") or {}).get("splits") or {}
    out: list[Observation] = []
    for item in splits.values():
        num, den, ts = item.get("numerator"), item.get("denominator"), item.get("date")
        if not num or not den or ts is None:
            continue
        when = datetime.fromtimestamp(ts, tz=timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
        out.append(Observation(
            instrument_id=instrument_id, source_id="yahoo", kind="corporate_action",
            event_time=when, available_at=when,
            payload={"type": "split", "ratio": float(num) / float(den)},
            source_version="split", pit_level="partial",
        ))
    return sorted(out, key=lambda o: o.event_time)


def parse_dividends(instrument_id: InstrumentId, data: dict) -> list[Observation]:
    """Yahoo chart ``events.dividends`` -> one observation per ex-date (amount per share, on
    today's split basis)."""
    result = ((data or {}).get("chart") or {}).get("result") or []
    events = ((result[0] if result else {}).get("events") or {}).get("dividends") or {}
    out: list[Observation] = []
    for item in events.values():
        amount, ts = item.get("amount"), item.get("date")
        if not amount or ts is None:
            continue
        when = datetime.fromtimestamp(ts, tz=timezone.utc).replace(
            hour=0, minute=0, second=0, microsecond=0)
        out.append(Observation(
            instrument_id=instrument_id, source_id="yahoo", kind="corporate_action",
            event_time=when, available_at=when,
            payload={"type": "dividend", "amount": float(amount)},
            source_version="dividend", pit_level="partial",
        ))
    return sorted(out, key=lambda o: o.event_time)
