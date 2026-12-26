"""
The Portfolio page, and the "Before you trade" tools on the Ask page.

Everything is worked out on this computer. Nothing here can place an order.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import PurePosixPath
from typing import Any, Literal

from fastapi import APIRouter, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from learntrade.api.common import data_dir, not_busy, open_store, start_job
from learntrade.api.jobs import Step
from learntrade.data.store import PITStore
from learntrade.portfolio import thesis
from learntrade.portfolio.advisor import checks, rebalance, tax_report
from learntrade.portfolio.attention import attention
from learntrade.portfolio.book import portfolio_dir
from learntrade.portfolio.ghost import ghost
from learntrade.portfolio.moves import explain_move
from learntrade.portfolio.overview import overview
from learntrade.portfolio.performance import performance
from learntrade.portfolio.state import load_state
from learntrade.portfolio.tradecheck import check_buy, check_sell, price_of_waiting, room_to_add

router = APIRouter(prefix="/portfolio")
MAX_UPLOAD = 5 * 1024 * 1024
_NEWS = Step("Fetching headlines and broker calls for your holdings",
             ["news", "pull", "--portfolio", "--days", "30"], optional=True)


@router.get("")
def portfolio() -> dict[str, Any]:
    """What you hold: value, spread, risk and where each price sits."""
    with open_store() as store:
        return overview(store, data_dir())


@router.get("/manage")
def manage(new_cash: float = 0.0) -> dict[str, Any]:
    """Returns, tax, what needs attention, and what the limits imply."""
    with open_store() as store:
        state = load_state(store, data_dir())
        if not state.holdings:
            return {"ready": False}
        checked = checks(store, data_dir(), state)
        return {"ready": True, "performance": performance(state), "tax": tax_report(state),
                "has_trades": bool(state.trades), "checks": checked,
                "attention": attention(checked, state.analysis, state.policy.set_by_user),
                "rebalance": rebalance(state, max(0.0, new_cash))}


@router.post("/import")
async def import_files(files: list[UploadFile] = File(...)) -> dict[str, Any]:
    """Save the uploaded broker exports, then read them and fetch prices in the background."""
    not_busy()
    uploads = portfolio_dir(data_dir()) / "uploads"
    uploads.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(tz=UTC).strftime("%Y%m%d_%H%M%S")
    paths: list[str] = []
    for i, f in enumerate(files):
        # Just the file's name, from whatever path the browser sends.
        name = PurePosixPath((f.filename or f"file{i}.csv").replace("\\", "/")).name
        name = re.sub(r"[^A-Za-z0-9._-]+", "_", name)[-80:]
        if not name.lower().endswith((".csv", ".xlsx", ".xlsm", ".txt")):
            raise HTTPException(400, f"{f.filename}: please upload a CSV or Excel (.xlsx) file.")
        content = await f.read()
        if len(content) > MAX_UPLOAD:
            raise HTTPException(400, f"{f.filename} is larger than 5 MB; that is not a holdings file.")
        path = uploads / f"{stamp}_{i}_{name}"
        path.write_bytes(content)
        paths.append(str(path))
    return start_job("Importing your portfolio", [
        Step("Reading your holdings and finding each one", ["portfolio", "import", *paths]), _NEWS])


@router.post("/refresh")
def refresh() -> dict[str, Any]:
    return start_job("Updating portfolio prices", [
        Step("Getting the latest prices and NAVs", ["portfolio", "refresh"]), _NEWS])


# ── Before you trade ─────────────────────────────────────────────────────────

def _with_state(work: Callable[[Any, Any, Any], dict[str, Any]]) -> dict[str, Any]:
    """Run ``work(store, data_dir, state)``; a mistake in what was typed becomes a plain message."""
    with open_store() as store:
        try:
            state = load_state(store, data_dir())
            if state.holdings:
                return work(store, data_dir(), state)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
    raise HTTPException(409, "Add your holdings first.")


@router.get("/insights")
def insights() -> dict[str, Any]:
    """Past habits in rupees, lots worth waiting for, reasons for owning, and room under limits."""
    return _with_state(lambda store, folder, state: {
        "ghost": ghost(state), "waiting": price_of_waiting(state),
        "reasons": thesis.review(store, folder, state), "room": room_to_add(state)})


class Check(BaseModel):
    what: Literal["buy", "sell", "why"]
    symbol: str = Field(min_length=1, max_length=80)
    amount: float | None = Field(default=None, gt=0)
    quantity: float | None = Field(default=None, gt=0)
    days: int = Field(default=30, ge=5, le=365)


@router.post("/check")
def check(body: Check) -> dict[str, Any]:
    """Facts about one purchase, sale or price move. A stock that is not stored yet is looked up."""
    def work(store: PITStore, folder: Any, state: Any) -> dict[str, Any]:
        if body.what == "buy":
            if body.amount is None:
                raise ValueError("Give the amount in rupees.")
            return check_buy(store, folder, state, body.symbol, body.amount, download=True)
        if body.what == "sell":
            return check_sell(store, folder, state, body.symbol, body.quantity)
        return explain_move(store, folder, state, body.symbol, body.days, download=True)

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


@router.post("/reasons")
def save_reason(body: Reason) -> dict[str, Any]:
    return _with_state(lambda store, folder, state: thesis.add(
        store, folder, state, body.symbol, body.why,
        [c.model_dump() for c in body.breaks_if], body.in_words or None))


@router.post("/reasons/{reason_id}")
def answer_reason(reason_id: str, body: Verdict) -> dict[str, Any]:
    """"Still true" sets the next review date; "no longer true" closes it and keeps it on file."""
    return _with_state(lambda _store, folder, state: (
        thesis.still_true(folder, state, reason_id) if body.holds
        else thesis.close(folder, state, reason_id, body.because)))
