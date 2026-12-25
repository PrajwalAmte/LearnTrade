"""
The page's Ask screen and the "before you trade" tools.

Asking sends the question to the AI tool the user already has (see ``learntrade.ask``). Everything
else here is worked out on this computer. Nothing in this module can place an order.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from learntrade.api import jobs
from learntrade.ask import Keeper

router = APIRouter(tags=["ask"])
_asking = asyncio.Lock()
keeper = Keeper()                         # the assistant that waits for the next question


async def _previous_one_stopped() -> bool:
    """Stop, then a new question straight away: give the old one a moment to end."""
    for _ in range(30):
        if not _asking.locked():
            return True
        await asyncio.sleep(0.1)
    return False


def _data_dir() -> Any:
    from learntrade.core.config import get_config
    return get_config().workspace.data_dir


def _with_state(work: Callable[[Any, Any, Any], dict[str, Any]]) -> dict[str, Any]:
    """Run ``work(store, data_dir, state)``; a mistake in what was typed becomes a plain message."""
    from learntrade.data.store.pit import PITStore
    from learntrade.portfolio.state import load_state

    if jobs.is_busy():
        raise HTTPException(503, "LearnTrade is busy updating data. Try again in a minute.")
    data_dir = _data_dir()
    try:
        store = PITStore(data_dir, lock_wait=5)
    except Exception as exc:              # DuckDB: another program is using the file
        raise HTTPException(503, "Your data is in use by another LearnTrade window or an AI tool. "
                                 "Try again in a moment.") from exc
    try:
        state = load_state(store, data_dir)
        if not state.holdings:
            raise HTTPException(409, "Add your holdings first.")
        return work(store, data_dir, state)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    finally:
        store.close()


# ── Ask ──────────────────────────────────────────────────────────────────────

class Turn(BaseModel):
    role: Literal["user", "assistant"]
    text: str


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    assistant: Literal["claude", "codex"] = "claude"
    level: Literal["beginner", "experienced"] = "beginner"
    history: list[Turn] = []


@router.get("/ask")
def ask_info() -> dict[str, Any]:
    """Which AI tools are installed, and whether there is a portfolio to ask about."""
    from learntrade.ask import assistants
    from learntrade.portfolio.book import load_holdings

    holdings, _ = load_holdings(_data_dir())
    stocks = [h.name for h in holdings if h.kind == "stock" and h.id]
    return {"assistants": assistants(), "holdings": len(holdings), "example": stocks[:1]}


class Chat(BaseModel):
    level: Literal["beginner", "experienced"] = "beginner"
    history: list[Turn] = []


def _only_json(request: Request) -> None:
    # A page on another site can post plain text here without the browser asking first, but not JSON.
    if "application/json" not in request.headers.get("content-type", ""):
        raise HTTPException(415, "Send JSON.")


@router.post("/ask/ready")
async def get_ready(body: Chat, request: Request) -> dict[str, bool]:
    """Start Claude Code before the question comes. This sends it nothing about the portfolio."""
    _only_json(request)
    if not await _previous_one_stopped():
        return {"ready": False}
    async with _asking:
        return {"ready": await keeper.ready(_data_dir(), body.level,
                                            [(t.role, t.text) for t in body.history])}


@router.post("/ask")
async def ask_question(body: Question, request: Request) -> StreamingResponse:
    """The answer as one JSON object per line: doing, text, answer, error."""
    from learntrade.ask import ask

    _only_json(request)
    if jobs.is_busy():
        raise HTTPException(503, "LearnTrade is busy updating data. Try again in a minute.")
    if not await _previous_one_stopped():
        raise HTTPException(409, "Still answering another question. Wait for it or stop it first.")
    data_dir = _data_dir()

    async def lines() -> AsyncIterator[str]:
        async with _asking:
            answer = ask(body.question, data_dir, body.assistant,
                         [t.model_dump() for t in body.history], body.level, keeper)
            try:
                async for event in answer:
                    yield json.dumps(event, ensure_ascii=False) + "\n"
            finally:
                await answer.aclose()     # the page was closed or Stop was pressed

    return StreamingResponse(lines(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


# ── Before you trade ─────────────────────────────────────────────────────────

@router.get("/portfolio/insights")
def insights() -> dict[str, Any]:
    """Past habits in rupees, lots worth waiting for, reasons for owning, and room under limits."""
    from learntrade.portfolio import thesis
    from learntrade.portfolio.ghost import ghost
    from learntrade.portfolio.tradecheck import price_of_waiting, room_to_add

    return _with_state(lambda store, data_dir, state: {
        "ghost": ghost(state), "waiting": price_of_waiting(state),
        "reasons": thesis.review(store, data_dir, state), "room": room_to_add(state)})


class Check(BaseModel):
    what: Literal["buy", "sell", "why"]
    symbol: str = Field(min_length=1, max_length=80)
    amount: float | None = Field(default=None, gt=0)
    quantity: float | None = Field(default=None, gt=0)
    days: int = Field(default=30, ge=5, le=365)


@router.post("/portfolio/check")
def check(body: Check) -> dict[str, Any]:
    """Facts about one purchase, sale or price move. A stock that is not stored yet is looked up."""
    from learntrade.portfolio.moves import explain_move
    from learntrade.portfolio.tradecheck import check_buy, check_sell

    def work(store: Any, data_dir: Any, state: Any) -> dict[str, Any]:
        if body.what == "buy":
            if body.amount is None:
                raise ValueError("Give the amount in rupees.")
            return check_buy(store, data_dir, state, body.symbol, body.amount, download=True)
        if body.what == "sell":
            return check_sell(store, data_dir, state, body.symbol, body.quantity)
        return explain_move(store, data_dir, state, body.symbol, body.days, download=True)

    return _with_state(work)


# ── Reasons for owning ───────────────────────────────────────────────────────

class Condition(BaseModel):
    metric: str
    op: Literal["below", "above"]
    value: float


class Reason(BaseModel):
    symbol: str = Field(min_length=1, max_length=80)
    why: str = Field(min_length=1, max_length=1000)
    breaks_if: list[Condition] = []
    in_words: str | None = Field(default=None, max_length=500)


class Verdict(BaseModel):
    holds: bool
    because: str = Field(default="", max_length=500)


@router.post("/portfolio/reasons")
def save_reason(body: Reason) -> dict[str, Any]:
    from learntrade.portfolio import thesis

    return _with_state(lambda store, data_dir, state: thesis.add(
        store, data_dir, state, body.symbol, body.why,
        [c.model_dump() for c in body.breaks_if], body.in_words or None))


@router.post("/portfolio/reasons/{reason_id}")
def answer_reason(reason_id: str, body: Verdict) -> dict[str, Any]:
    """"Still true" sets the next review date; "no longer true" closes it and keeps it on file."""
    from learntrade.portfolio import thesis

    return _with_state(lambda _s, data_dir, state: (
        thesis.still_true(data_dir, state, reason_id) if body.holds
        else thesis.close(data_dir, state, reason_id, body.because)))
