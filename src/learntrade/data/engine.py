"""
Downloads data from the configured sources into the store.

Prices and corporate actions come from the first source that works. Company financials and news come
from every source listed, because they complement each other (the SEC for US companies, Yahoo for the
rest).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime

from learntrade.core.config import AppConfig
from learntrade.core.types import InstrumentId, Observation
from learntrade.data.providers.base import DataProvider, FetchRequest
from learntrade.data.providers.registry import make_provider
from learntrade.data.store import PITStore

logger = logging.getLogger(__name__)

_REBASE_TOLERANCE = 0.002   # 0.2%: larger than rounding, smaller than any dividend or split


@dataclass
class PullResult:
    provider_id: str
    capability: str
    market: str
    observations_added: int
    duration_seconds: float
    error: str | None = None

    @property
    def success(self) -> bool:
        return self.error is None


@dataclass
class PullSummary:
    results: list[PullResult] = field(default_factory=list)

    @property
    def total_added(self) -> int:
        return sum(r.observations_added for r in self.results)

    @property
    def errors(self) -> list[PullResult]:
        return [r for r in self.results if not r.success]


def _timed_fetch(provider: DataProvider, request: FetchRequest) -> tuple[list[Observation], float]:
    start = time.monotonic()
    return list(provider.fetch(request)), time.monotonic() - start


class DataEngine:
    def __init__(self, config: AppConfig, store: PITStore,
                 find_provider: Callable[[str], DataProvider | None] | None = None) -> None:
        self._config = config
        self._store = store
        self._find_provider = find_provider or (lambda name: make_provider(name, config))

    def pull(
        self,
        since: datetime,
        until: datetime,
        markets: list[str] | None = None,
        capabilities: set[str] | None = None,
        instruments: set[InstrumentId] | None = None,
    ) -> PullSummary:
        """Download ``capabilities`` (default: daily prices) for each market's stocks, or only for
        ``instruments``. A source that fails is noted in the summary; it never stops the others."""
        summary = PullSummary()
        for market in markets or self._config.markets_enabled:
            for cap in capabilities or {"bars_daily"}:
                todo = list(self._requests(market, cap, since, until, instruments))
                every_source = cap in ("fundamentals", "news")
                # News sources are different sites, so they are asked at the same time. Each still
                # keeps its own pause between requests.
                waiting = {}
                if cap == "news":
                    with ThreadPoolExecutor(max(1, len(todo))) as pool:
                        waiting = {pid: pool.submit(_timed_fetch, p, r) for pid, p, r in todo}
                for pid, provider, request in todo:
                    t0 = time.monotonic()
                    try:
                        obs, took = (waiting[pid].result() if pid in waiting
                                     else _timed_fetch(provider, request))
                        stored_from = time.monotonic()
                        n = (self._ingest_bars(provider, obs, until) if cap == "bars_daily"
                             else self._store.ingest(obs))
                        summary.results.append(PullResult(
                            pid, cap, market, n, took + time.monotonic() - stored_from))
                        if not every_source:
                            break
                    except Exception as exc:
                        logger.warning("%s failed: %s", pid, exc)
                        summary.results.append(
                            PullResult(pid, cap, market, 0, time.monotonic() - t0, str(exc)))
        return summary

    def _requests(self, market: str, cap: str, since: datetime, until: datetime,
                  instruments: set[InstrumentId] | None,
                  ) -> Iterator[tuple[str, DataProvider, FetchRequest]]:
        """What to ask each configured source for, in order of preference."""
        p = self._config.data.providers
        names = {"bars_daily": p.prices, "fundamentals": p.fundamentals, "news": p.news,
                 "corporate_actions": p.corporate_actions}.get(cap, [])
        # The list as of `until` (usually now), not `since`: a list saved today did not exist then.
        wanted = (self._instruments(market, until, cap) if instruments is None
                  else {i for i in instruments if i.mic == market})
        if wanted and cap == "bars_daily":
            wanted = wanted | self._benchmark(market)
        extra = {"names": self._company_names(wanted)} if cap == "news" else {}
        for name in names:
            provider = self._find_provider(name)
            if (provider is not None and cap in provider.capabilities
                    and (provider.markets == "*" or market in provider.markets)):
                yield name, provider, FetchRequest(cap, since, until, wanted, extra)

    def _ingest_bars(self, provider: DataProvider, obs: list[Observation], until: datetime) -> int:
        """
        Store price bars, re-downloading a stock's whole history when its adjustment changed.

        Adjusted prices are revised backwards after every split and dividend. A refresh that
        only fetches recent days would leave the stored older days on the old basis and create
        a fake jump (a 4-for-1 split looks like a 75% one-day drop). So the overlap with what is
        already stored is compared, and any stock whose stored prices no longer match is
        re-fetched from its first stored day, overwriting the old values.
        """
        bars: dict[InstrumentId, list[Observation]] = {}
        for o in obs:
            if o.kind == "bar" and o.instrument_id:
                bars.setdefault(o.instrument_id, []).append(o)
        stale = [iid for iid, rows in sorted(bars.items()) if self._readjusted(iid, rows)]
        added = self._store.ingest(obs, replace=True)
        for iid in stale:
            first = self._store.first_bar_time(iid)
            if first is None:
                continue
            logger.info("%s: prices were re-adjusted (split or dividend); reloading its history", iid)
            try:
                full = list(provider.fetch(FetchRequest("bars_daily", first, until, {iid})))
                self._store.ingest(full, replace=True)
            except Exception as exc:
                logger.warning("could not reload %s: %s", iid, exc)
        return added

    def _readjusted(self, iid: InstrumentId, bars: list[Observation]) -> bool:
        """Do the first few downloaded prices differ from the ones stored for the same days?"""
        probe = sorted(bars, key=lambda o: o.event_time)[:5]
        stored = self._store.stored_bar_closes(iid, [o.event_time for o in probe])
        for o in probe:
            new = o.payload.get("adj_close") or o.payload.get("close")
            old = stored.get(o.event_time.astimezone(UTC).replace(tzinfo=None))
            if new and old and abs(float(new) / old - 1.0) > _REBASE_TOLERANCE:
                return True
        return False

    def _benchmark(self, market: str) -> set[InstrumentId]:
        """The market's index, needed to measure returns against it. It is downloaded like a stock
        but never joins the stock list, so it is never ranked or trained on."""
        from learntrade.markets.loader import get_pack
        try:
            benchmark = get_pack(market).benchmark
        except Exception:                       # a market without a pack
            return set()
        return {InstrumentId(benchmark)} if benchmark else set()

    def _company_names(self, ids: set[InstrumentId]) -> dict[str, str]:
        """Company names the price source reported, for searching news by name."""
        meta = self._store.instrument_meta([str(i) for i in ids])
        return {k: v["name"] for k, v in meta.items() if v.get("name")}

    def _instruments(self, market: str, as_of: datetime, cap: str) -> set[InstrumentId]:
        # Prices and financials cover everyone who was ever in the list or the model's list. News is
        # slow and per company, so only the user's own list gets headlines.
        ids = (self._store.get_universe_union(market, as_of) if cap == "news"
               else self._store.get_pull_union(market, as_of))
        if not ids:
            logger.warning("No stock list for %s. Add one with "
                           "`learntrade universe import <file.csv> --mic %s`.", market, market)
        return set(ids)
