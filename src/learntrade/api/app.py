"""
The local web server: one static page (``static/index.html``, plain HTML and JavaScript) and the
routes it gets its data from.
"""

from __future__ import annotations

import importlib
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from learntrade import __version__
from learntrade.api.routes import ask, portfolio, setup, stocks


@asynccontextmanager
async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
    # The models' library takes about a second to load. Doing that now, in the background, means the
    # first ranked list does not have to wait for it.
    threading.Thread(target=importlib.import_module, args=("sklearn.isotonic",), daemon=True).start()
    yield
    await ask.keeper.close()              # do not leave the AI tool running


def create_app() -> FastAPI:
    app = FastAPI(title="LearnTrade", version=__version__, docs_url="/api/docs", redoc_url=None,
                  openapi_url="/api/openapi.json", lifespan=_lifespan)

    @app.get("/api/health")
    def health() -> dict[str, str]:
        """The start scripts wait for this before they open the browser."""
        return {"status": "ok", "version": __version__}

    for part in (setup, stocks, portfolio, ask):
        app.include_router(part.router, prefix="/api/app")
    app.mount("/", StaticFiles(directory=Path(__file__).parent / "static", html=True), name="ui")
    return app


app = create_app()
