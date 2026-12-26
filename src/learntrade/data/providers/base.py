"""What a data source looks like, and what it is asked for."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal, Protocol

from learntrade.core.types import InstrumentId, Observation

ProviderCapability = Literal["bars_daily", "fundamentals", "corporate_actions", "news"]


@dataclass
class FetchRequest:
    capability: ProviderCapability
    since: datetime
    until: datetime
    instruments: set[InstrumentId] = field(default_factory=set)
    extra: dict[str, Any] = field(default_factory=dict)      # news: company names, topic


class DataProvider(Protocol):
    id: str
    capabilities: set[ProviderCapability]
    markets: set[str] | Literal["*"]           # exchange codes it covers, or "*" for all

    def fetch(self, request: FetchRequest) -> Iterable[Observation]: ...
