"""
FRED / ALFRED macro data provider.

Uses the ALFRED (Archival Federal Reserve Economic Data) API to retrieve
vintage-aware observations. Each observation records the date it was
first published (realtime_start), giving pit_level = "full".

An API key is free at https://fred.stlouisfed.org/docs/api/api_key.html
Set LEARNTRADE_FRED_API_KEY in .env. Without a key, FRED still works but
rate-limits aggressively (120 requests/minute shared across all anonymous IPs).
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from typing import Iterable, Literal

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

from learntrade.core.types import Observation
from learntrade.data.providers.base import (
    FetchRequest,
    PitLevel,
    ProviderCapability,
)

logger = logging.getLogger(__name__)

# Core macroeconomic series shipped by default
DEFAULT_SERIES: dict[str, str] = {
    "DGS10":     "10-Year Treasury Constant Maturity Rate",
    "DGS2":      "2-Year Treasury Constant Maturity Rate",
    "DGS1MO":    "1-Month Treasury Constant Maturity Rate",
    "FEDFUNDS":  "Federal Funds Effective Rate",
    "CPIAUCSL":  "CPI: All Urban Consumers",
    "UNRATE":    "Unemployment Rate",
    "INDPRO":    "Industrial Production Index",
    "VIXCLS":    "CBOE Volatility Index (VIX)",
    "BAA10Y":    "Baa Corporate Bond Spread over 10Y Treasury",
    "DCOILWTICO":"WTI Crude Oil Price",
    "DTWEXBGS":  "Trade-Weighted USD Index (Broad)",
    "M2SL":      "M2 Money Stock",
}


class FREDProvider:
    id = "fred"
    capabilities: set[ProviderCapability] = {"macro"}
    markets: Literal["*"] = "*"
    pit_level: dict[ProviderCapability, PitLevel] = {"macro": "full"}
    licence = (
        "FRED/ALFRED data is public domain. "
        "Free API key required for sustained use: https://fred.stlouisfed.org/"
    )

    _ALFRED_URL = "https://api.stlouisfed.org/fred/series/observations"
    _MIN_INTERVAL = 0.6  # stay comfortably under 120 req/min without a key

    def __init__(self, api_key: str = "") -> None:
        self._api_key = api_key
        self._last_request_time = 0.0

    def fetch(self, request: FetchRequest) -> Iterable[Observation]:
        series_ids = request.extra.get("series_ids", list(DEFAULT_SERIES.keys()))
        for series_id in series_ids:
            yield from self._fetch_series(
                series_id, request.since, request.until, request.as_of
            )

    def _fetch_series(
        self,
        series_id: str,
        since: datetime,
        until: datetime,
        as_of: datetime,
    ) -> Iterable[Observation]:
        self._rate_limit()
        try:
            data = self._get_observations(series_id, since, until, as_of)
        except httpx.HTTPStatusError as exc:
            logger.warning("FRED HTTP %s for series %s", exc.response.status_code, series_id)
            return
        except Exception as exc:
            logger.warning("FRED error for series %s: %s", series_id, exc)
            return

        for obs in data.get("observations", []):
            value_str = obs.get("value", ".")
            if value_str == ".":  # FRED's missing-value marker
                continue
            try:
                value = float(value_str)
            except ValueError:
                continue

            event_time = datetime.strptime(obs["date"], "%Y-%m-%d").replace(
                tzinfo=timezone.utc
            )
            # realtime_start = first vintage when this value was published
            available_at = datetime.strptime(obs["realtime_start"], "%Y-%m-%d").replace(
                tzinfo=timezone.utc
            )
            yield Observation(
                instrument_id=None,
                source_id="fred",
                kind="macro",
                event_time=event_time,
                available_at=available_at,
                payload={
                    "series_id": series_id,
                    "value": value,
                    "unit": "",
                    "realtime_end": obs.get("realtime_end"),
                },
                pit_level="full",
            )

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=2, min=2, max=30))
    def _get_observations(
        self,
        series_id: str,
        since: datetime,
        until: datetime,
        as_of: datetime,
    ) -> dict:
        params: dict = {
            "series_id": series_id,
            "file_type": "json",
            "observation_start": since.strftime("%Y-%m-%d"),
            "observation_end": until.strftime("%Y-%m-%d"),
            # ALFRED vintage parameters: get data as it was known at as_of
            "realtime_start": "1776-07-04",
            "realtime_end": as_of.strftime("%Y-%m-%d"),
        }
        if self._api_key:
            params["api_key"] = self._api_key

        with httpx.Client(timeout=30) as client:
            resp = client.get(self._ALFRED_URL, params=params)
            resp.raise_for_status()
            return resp.json()

    def _rate_limit(self) -> None:
        elapsed = time.time() - self._last_request_time
        if elapsed < self._MIN_INTERVAL:
            time.sleep(self._MIN_INTERVAL - elapsed)
        self._last_request_time = time.time()
