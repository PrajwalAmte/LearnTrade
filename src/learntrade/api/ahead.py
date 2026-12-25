"""Loading the slow libraries before they are needed, so that the first page or question does not
wait for them. It only imports; it opens no data."""

from __future__ import annotations

import logging
import threading


def load_libraries() -> None:
    try:
        from learntrade.api.routes import workspace  # noqa: F401
        from learntrade.portfolio import advisor, ghost, moves, performance, thesis, tradecheck  # noqa: F401
        from learntrade.quant import screener, signals, zone_backtest, zones  # noqa: F401
    except Exception:                  # whatever needs it will say what is wrong
        logging.getLogger(__name__).debug("could not load ahead of time", exc_info=True)


def start_loading() -> None:
    threading.Thread(target=load_libraries, daemon=True).start()
