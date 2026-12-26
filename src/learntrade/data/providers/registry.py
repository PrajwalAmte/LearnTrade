"""The data sources that can be named under [data.providers] in the settings file."""

from __future__ import annotations

import logging

from learntrade.core.config import AppConfig, AppSecrets
from learntrade.data.providers.base import DataProvider

logger = logging.getLogger(__name__)


def make_provider(name: str, config: AppConfig) -> DataProvider | None:
    """The source called ``name``, or None if there is no such source or it is not set up."""
    if name == "yahoo":
        from learntrade.data.providers.yahoo import YahooProvider
        return YahooProvider()
    if name == "sec_edgar":
        from learntrade.data.providers.sec_edgar import SECEDGARProvider
        user_agent = AppSecrets().sec_user_agent
        if "@" not in user_agent:
            logger.warning("SEC financials skipped: set LEARNTRADE_SEC_USER_AGENT to your name and "
                           "email in .env (the SEC requires it).")
            return None
        return SECEDGARProvider(user_agent)
    if name == "rss":
        from learntrade.data.providers.news import RSSNewsProvider
        return RSSNewsProvider(config.data.news_feeds)
    if name == "gnews":
        from learntrade.data.providers.news import GoogleNewsProvider
        return GoogleNewsProvider()
    if name == "gdelt":
        from learntrade.data.providers.news import GDELTNewsProvider
        return GDELTNewsProvider()
    logger.warning("There is no data source called %r.", name)
    return None
