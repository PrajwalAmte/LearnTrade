"""
Data engine — orchestrates pulls across providers with fallback and retry.

The engine reads the provider preference order from config, resolves providers
via ProviderRegistry, pulls data for each market/capability combination, and
writes observations to the PIT store. Failed providers are skipped and the
next in the list is tried.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from learntrade.core.config import AppConfig, get_config, get_secrets
from learntrade.core.types import InstrumentId, Observation
from learntrade.data.providers.base import FetchRequest, ProviderCapability
from learntrade.data.providers.registry import ProviderRegistry
from learntrade.data.store.pit import PITStore

logger = logging.getLogger(__name__)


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
    started_at: datetime = field(default_factory=lambda: datetime.now(tz=timezone.utc))
    finished_at: datetime | None = None

    @property
    def total_added(self) -> int:
        return sum(r.observations_added for r in self.results)

    @property
    def errors(self) -> list[PullResult]:
        return [r for r in self.results if not r.success]

    def finish(self) -> None:
        self.finished_at = datetime.now(tz=timezone.utc)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_observations_added": self.total_added,
            "duration_seconds": (
                (self.finished_at - self.started_at).total_seconds()
                if self.finished_at
                else None
            ),
            "results": [
                {
                    "provider": r.provider_id,
                    "capability": r.capability,
                    "market": r.market,
                    "added": r.observations_added,
                    "duration_s": round(r.duration_seconds, 2),
                    "error": r.error,
                }
                for r in self.results
            ],
        }


def _timed_fetch(provider: Any, request: FetchRequest) -> tuple[list[Observation], float]:
    start = time.monotonic()
    return list(provider.fetch(request)), time.monotonic() - start


class DataEngine:
    """
    Orchestrates data pulls for all configured markets and capabilities.

    Usage:
        engine = DataEngine.from_config(store)
        summary = engine.pull(since=datetime(2020, 1, 1, tzinfo=utc), until=now)
    """

    def __init__(
        self,
        config: AppConfig,
        store: PITStore,
        provider_registry: ProviderRegistry | None = None,
    ) -> None:
        self._config = config
        self._store = store
        self._registry = provider_registry or ProviderRegistry(config, get_secrets())

    @classmethod
    def from_config(cls, store: PITStore, config: AppConfig | None = None) -> "DataEngine":
        cfg = config or get_config()
        return cls(cfg, store)

    # ── Pull ──────────────────────────────────────────────────────────────

    def pull(
        self,
        since: datetime,
        until: datetime,
        markets: list[str] | None = None,
        capabilities: set[str] | None = None,
        instruments: set[InstrumentId] | None = None,
    ) -> PullSummary:
        """
        Pull data for all configured markets and capabilities.

        Provider fallback: if the first provider for a capability fails,
        the engine tries the next one in config order.
        """
        markets = markets or self._config.markets_enabled
        caps: set[ProviderCapability] = capabilities or {"bars_daily", "macro"}  # type: ignore[assignment]
        summary = PullSummary()

        for market in markets:
            for cap in caps:
                todo = self._requests(market, cap, since, until, instruments)
                # Every news source runs, and each is a different site, so they are asked at the
                # same time. Each still keeps its own pause between requests.
                waiting = {}
                if cap == "news":
                    todo = list(todo)
                    with ThreadPoolExecutor(max(1, len(todo))) as pool:
                        waiting = {pid: pool.submit(_timed_fetch, p, r) for pid, p, r in todo}
                for pid, provider, request in todo:
                    t0 = time.monotonic()
                    try:
                        logger.info(
                            "Pulling %s from %s for %s (%d instruments)…",
                            cap, pid, market, len(request.instruments),
                        )
                        obs, took = (waiting[pid].result() if pid in waiting
                                     else _timed_fetch(provider, request))
                        stored_from = time.monotonic()
                        if cap in ("bars_daily", "bars_intraday"):
                            n = self._ingest_bars(provider, cap, obs, market, until)
                        else:
                            n = self._store.ingest(obs)
                        summary.results.append(
                            PullResult(pid, cap, market, n, took + time.monotonic() - stored_from)
                        )
                        logger.info("  → %d observations added", n)
                        if cap not in ("fundamentals", "news"):
                            break  # success — stop trying fallback providers
                        # Fundamentals sources complement each other (SEC for US filers,
                        # Yahoo for everyone else), so every configured one runs.
                    except Exception as exc:
                        err = str(exc)
                        logger.warning("  %s failed: %s — trying next provider", pid, err)
                        summary.results.append(
                            PullResult(pid, cap, market, 0, time.monotonic() - t0, err)
                        )
                        continue

        summary.finish()
        return summary

    # ── Helpers ───────────────────────────────────────────────────────────

    def _requests(self, market: str, cap: str, since: datetime, until: datetime,
                  instruments: set[InstrumentId] | None) -> Iterator[tuple[str, Any, FetchRequest]]:
        """What to ask each configured provider for, in order of preference."""
        for pid in self._get_provider_ids(cap):
            provider = self._registry.get(pid)
            if provider is None:
                continue
            if provider.markets != "*" and market not in provider.markets:
                continue
            if cap not in provider.capabilities:
                continue

            # Resolve against `until` (the pull's end date, usually "now"),
            # not `since` — a universe snapshot registered today has
            # available_at ~= now, which is after `since` for any
            # historical pull and would otherwise always resolve to
            # zero instruments.
            wanted = self._resolve_instruments(market, until, cap) if instruments is None else {
                i for i in instruments if str(i).startswith(f"{market}:")}
            if wanted and cap in ("bars_daily", "bars_intraday"):
                wanted = wanted | self._benchmark_instruments(market)
            yield pid, provider, FetchRequest(
                capability=cap,
                since=since,
                until=until,
                instruments=wanted,
                market=market,
                extra={"names": self._company_names(wanted)} if cap == "news" else None,
            )

    _REBASE_TOLERANCE = 0.002   # 0.2%: larger than rounding, smaller than any dividend or split

    def _ingest_bars(self, provider, cap, obs: list, market: str, until: datetime) -> int:
        """
        Store price bars, re-downloading a stock's whole history when its adjustment changed.

        Adjusted prices are revised backwards after every split and dividend. A refresh that
        only fetches recent days would leave the stored older days on the old basis and create
        a fake jump (a 4-for-1 split looks like a 75% one-day drop). So the overlap with what is
        already stored is compared, and any stock whose stored prices no longer match is
        re-fetched from its first stored day, overwriting the old values.
        """
        by_inst: dict[str, list] = {}
        for o in obs:
            if o.kind == "bar" and o.instrument_id:
                by_inst.setdefault(str(o.instrument_id), []).append(o)
        stale: set[InstrumentId] = set()
        for iid, rows in by_inst.items():
            rows.sort(key=lambda o: o.event_time)
            probe = rows[:5]
            stored = self._store.stored_bar_closes(iid, [o.event_time for o in probe])
            for o in probe:
                new = o.payload.get("adj_close") or o.payload.get("close")
                old = stored.get(o.event_time.astimezone(timezone.utc).replace(tzinfo=None))
                if new and old and abs(float(new) / old - 1.0) > self._REBASE_TOLERANCE:
                    stale.add(InstrumentId(iid))
                    break
        added = self._store.ingest(obs, replace=True)
        for iid in sorted(stale):
            first = self._store.first_bar_time(iid)
            if first is None:
                continue
            logger.info("  %s: prices were re-adjusted (split or dividend); reloading its history", iid)
            try:
                full = list(provider.fetch(FetchRequest(
                    capability=cap, since=first, until=until, instruments={iid}, market=market)))
                self._store.ingest(full, replace=True)
            except Exception as exc:
                logger.warning("  could not reload %s: %s", iid, exc)
        return added

    def _get_provider_ids(self, capability: str) -> list[str]:
        p = self._config.data.providers
        cap_map: dict[str, list[str]] = {
            "bars_daily":        p.prices,
            "bars_intraday":     p.prices,
            "fundamentals":      p.fundamentals,
            "filings":           p.filings,
            "macro":             p.macro,
            "news":              p.news,
            "corporate_actions": p.corporate_actions,
        }
        return cap_map.get(capability, [])

    def _benchmark_instruments(self, market: str) -> set[InstrumentId]:
        """The market's benchmark index/ETF, so excess-return labels can be built.

        It is fetched like any instrument but is NOT added to the universe, so it
        never shows up in rankings or as a training row.
        """
        try:
            from learntrade.markets.loader import get_pack
            bm = get_pack(market).benchmark
            return {InstrumentId(bm)} if bm else set()
        except Exception:
            return set()

    def _company_names(self, ids: set[InstrumentId]) -> dict[str, str]:
        """Company names the price source reported, for searching news by name."""
        try:
            meta = self._store.instrument_meta([str(i) for i in ids])
            return {k: v["name"] for k, v in meta.items() if v.get("name")}
        except Exception:
            return {}

    def _resolve_instruments(self, market: str, as_of: datetime, cap: str = "") -> set[InstrumentId]:
        """Return instruments for a market, from universe store or explicit config."""
        # 1. Try universe store
        try:
            # Everyone who was ever a member (not just today's list), so the prices of
            # stocks that were in the universe in the past are loaded as well.
            # News is per company and slow to fetch, so only the user's own list (not the
            # whole model universe) gets headlines; prices and financials cover the universe.
            ids = (self._store.get_universe_union(market, as_of) if cap == "news"
                   else self._store.get_pull_union(market, as_of))
            if ids:
                return set(ids)
        except Exception:
            pass

        # 2. Fall back to explicit list in config
        entry = self._config.universe.get(market)
        if entry and entry.instruments:
            return {InstrumentId(f"{market}:{sym}") for sym in entry.instruments}

        logger.warning(
            "No universe configured for %s. "
            "Add instruments to [universe.%s] in learntrade.toml or run "
            "`learntrade universe import --mic %s --file instruments.csv`.",
            market, market, market,
        )
        return set()
