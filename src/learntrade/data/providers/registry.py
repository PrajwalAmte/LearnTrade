"""
Provider registry — builds and caches provider instances from config and secrets.

Provider instances are singletons within a process. Secrets are read from
AppSecrets (env / OS keychain) and injected into provider constructors here,
never stored in config files.
"""

from __future__ import annotations

import logging
from typing import Any

from learntrade.core.config import AppConfig, AppSecrets
from learntrade.data.providers.base import DataProvider, ProviderCapability

logger = logging.getLogger(__name__)


class ProviderRegistry:
    """
    Builds provider instances on demand and caches them.
    Unknown provider IDs are silently skipped so the data engine
    can degrade gracefully when optional providers are not configured.
    """

    def __init__(self, config: AppConfig, secrets: AppSecrets) -> None:
        self._config = config
        self._secrets = secrets
        self._cache: dict[str, DataProvider] = {}

    def get(self, provider_id: str) -> DataProvider | None:
        if provider_id in self._cache:
            return self._cache[provider_id]
        provider = self._build(provider_id)
        if provider:
            self._cache[provider_id] = provider
        return provider

    def _build(self, provider_id: str) -> DataProvider | None:
        try:
            if provider_id == "yahoo":
                from learntrade.data.providers.yahoo import YahooProvider
                return YahooProvider()

            if provider_id == "fred":
                from learntrade.data.providers.fred import FREDProvider
                return FREDProvider(api_key=self._secrets.fred_api_key)

            if provider_id == "sec_edgar":
                if not self._secrets.sec_user_agent:
                    logger.warning(
                        "sec_edgar provider skipped: LEARNTRADE_SEC_USER_AGENT not set"
                    )
                    return None
                from learntrade.data.providers.sec_edgar import SECEDGARProvider
                return SECEDGARProvider(user_agent=self._secrets.sec_user_agent)

            if provider_id == "rss":
                from learntrade.data.providers.news import RSSNewsProvider
                templates = getattr(self._config.data, "news_feeds", None) or None
                return RSSNewsProvider(templates=templates)

            if provider_id == "gnews":
                from learntrade.data.providers.news import GoogleNewsProvider
                return GoogleNewsProvider()

            if provider_id == "gdelt":
                from learntrade.data.providers.news import GDELTNewsProvider
                return GDELTNewsProvider()

            if provider_id == "fmp":
                if not self._secrets.fmp_api_key:
                    logger.debug("fmp provider skipped: LEARNTRADE_FMP_API_KEY not set")
                    return None
                # TODO: implement FMP provider
                logger.debug("FMP provider not yet implemented")
                return None

            if provider_id == "polygon":
                if not self._secrets.polygon_api_key:
                    logger.debug("polygon provider skipped: LEARNTRADE_POLYGON_API_KEY not set")
                    return None
                # TODO: implement Polygon provider
                return None

            # Attempt plugin lookup via entry points
            from learntrade.core.registry import get_registry
            registry = get_registry()
            try:
                cls = registry.get_provider(provider_id)
                return cls()
            except KeyError:
                logger.debug("Unknown provider %r — not registered", provider_id)
                return None

        except Exception as exc:
            logger.warning("Failed to build provider %r: %s", provider_id, exc)
            return None

    def list_available(self) -> list[str]:
        return list(self._cache.keys())
