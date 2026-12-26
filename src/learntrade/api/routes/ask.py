"""
The Ask page: sends a question to the AI tool the user already has (see ``learntrade.ask``).
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from learntrade.api.common import data_dir, not_busy
from learntrade.ask import Keeper, ask, assistants
from learntrade.portfolio.book import load_holdings

router = APIRouter(prefix="/ask")
_asking = asyncio.Lock()
keeper = Keeper()                         # the assistant that waits for the next question


async def _previous_one_stopped() -> bool:
    """Stop, then a new question straight away: give the old one a moment to end."""
    for _ in range(30):
        if not _asking.locked():
            return True
        await asyncio.sleep(0.1)
    return False


def _only_json(request: Request) -> None:
    # A page on another site can post plain text here without the browser asking first, but not JSON.
    if "application/json" not in request.headers.get("content-type", ""):
        raise HTTPException(415, "Send JSON.")


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    text: str


class Chat(BaseModel):
    level: Literal["beginner", "experienced"] = "beginner"
    history: list[Turn] = []


class Question(Chat):
    question: str = Field(min_length=1, max_length=2000)
    assistant: Literal["claude", "codex"] = "claude"


@router.get("")
def ask_info() -> dict[str, Any]:
    """Which AI tools are installed, and whether there is a portfolio to ask about."""
    holdings, _ = load_holdings(data_dir())
    stocks = [h.name for h in holdings if h.kind == "stock" and h.id]
    return {"assistants": assistants(), "holdings": len(holdings), "example": stocks[:1]}


@router.post("/ready", dependencies=[Depends(_only_json)])
async def get_ready(body: Chat) -> dict[str, bool]:
    """Start Claude Code before the question comes. This sends it nothing about the portfolio."""
    if not await _previous_one_stopped():
        return {"ready": False}
    async with _asking:
        return {"ready": await keeper.ready(data_dir(), body.level,
                                            [(t.role, t.text) for t in body.history])}


@router.post("", dependencies=[Depends(_only_json)])
async def ask_question(body: Question) -> StreamingResponse:
    """The answer as one JSON object per line: doing, text, answer, error."""
    not_busy()
    if not await _previous_one_stopped():
        raise HTTPException(409, "Still answering another question. Wait for it or stop it first.")

    async def lines() -> AsyncIterator[str]:
        async with _asking:
            answer = ask(body.question, data_dir(), body.assistant,
                         [t.model_dump() for t in body.history], body.level, keeper)
            try:
                async for event in answer:
                    yield json.dumps(event, ensure_ascii=False) + "\n"
            finally:
                await answer.aclose()     # the page was closed or Stop was pressed

    return StreamingResponse(lines(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})
