"""
Data provider protocol and fetch request model.

Every built-in and third-party provider implements ``DataProvider``.
Providers are discovered via the ``learntrade.providers`` entry-point group.
"""

from __future__ import annotations

from datetime import datetime
from typing import Iterable, Literal, Protocol, runtime_checkable

from learntrade.core.types import InstrumentId, Observation


ProviderCapability = Literal[
    "bars_daily",
    "bars_intraday",
    "fundamentals",
    "filings",
    "news",
    "macro",
    "corporate_actions",
    "universe_history",
    "quotes",
]

PitLevel = Literal["full", "partial", "none"]


class FetchRequest:
    """
    Parameters for a single provider fetch call.

    ``as_of``       — point-in-time cutoff; only data *available* by this time.
    ``since``       — earliest event_time to fetch.
    ``instruments`` — empty set means fetch all instruments the provider covers.
    """

    def __init__(
        self,
        capability: ProviderCapability,
        since: datetime,
        until: datetime,
        as_of: datetime | None = None,
        instruments: set[InstrumentId] | None = None,
        market: str | None = None,
        extra: dict | None = None,
    ) -> None:
        self.capability = capability
        self.since = since
        self.until = until
        self.as_of = as_of or until
        self.instruments: set[InstrumentId] = instruments or set()
        self.market = market
        self.extra: dict = extra or {}


@runtime_checkable
class DataProvider(Protocol):
    """
    Contract every data provider must satisfy.

    Providers are stateless value objects; authentication is handled via
    ``AppSecrets`` (env / OS keychain), not stored on the provider instance.
    """

    id: str
    capabilities: set[ProviderCapability]
    markets: set[str] | Literal["*"]           # MICs supported, or "*" for all
    pit_level: dict[ProviderCapability, PitLevel]
    licence: str                                # usage / redistribution notice

    def fetch(self, request: FetchRequest) -> Iterable[Observation]:
        """Yield normalised Observations for the given request."""
        ...
