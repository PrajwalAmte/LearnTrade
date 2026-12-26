"""Choosing stocks, downloading their data and training the models, as background jobs."""

from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from learntrade.api import jobs
from learntrade.api.common import data_dir, open_store, start_job
from learntrade.api.jobs import Step
from learntrade.data.index_history import MODEL_INDEX, SUPPORTED
from learntrade.markets.loader import get_pack, list_packs
from learntrade.quant.horizons import HORIZONS
from learntrade.stocks import overview

router = APIRouter()
_SYMBOL = re.compile(r"[A-Z0-9][A-Z0-9.&\-]{0,19}")
MIN_STOCKS, MAX_STOCKS = 8, 300

# Prices go back further than the model learns from, so that the zone rules are tested on more of them.
PRICE_YEARS, TRAIN_YEARS = 5, 3


@router.get("/state")
def state() -> dict[str, Any]:
    """What the page needs to decide what to show first."""
    job = jobs.active_job()
    out: dict[str, Any] = {"busy": jobs.is_busy(), "job": job.public() if job else None,
                           "markets": [], "models": [], "news_articles": 0}
    if out["busy"]:
        return out
    with open_store() as store:
        out.update(overview(store, data_dir()))
    return {**out, "portfolio": (data_dir() / "portfolio" / "holdings.json").exists()}


@router.get("/markets")
def markets() -> dict[str, Any]:
    packs = [get_pack(mic) for mic in list_packs()]
    return {"markets": [{"mic": p.mic, "name": p.name, "country": p.country, "currency": p.currency}
                        for p in packs]}


@router.get("/jobs/{job_id}")
def job_status(job_id: str) -> dict[str, Any]:
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "Unknown task")
    return job.public()


class StartRequest(BaseModel):
    mode: Literal["demo", "real"]
    mic: str | None = None
    symbols: str | None = None      # typed by the user, separated by commas, spaces or new lines
    index: str | None = None        # or a built-in index, e.g. "SP500"


@router.post("/start")
def start(req: StartRequest) -> dict[str, Any]:
    if req.mode == "demo":
        return start_job("Setting up the demo", [
            Step("Creating practice data (fake stocks)", ["demo"]),
            *_train("XNYS", "2015-01-01", "Teaching the model on that data"),
            _test_zones("XNYS", "Testing the buy and sell zone rules on that data")])
    if req.index:
        key = req.index.upper()
        if key not in SUPPORTED:
            raise HTTPException(400, f"Built-in indexes: {', '.join(SUPPORTED)}.")
        mic, name = SUPPORTED[key]
        return start_job(f"Setting up the {name}", [
            Step(f"Loading the {name} members and when each joined",
                 ["universe", "fetch-index", key, "--since", _years_ago(PRICE_YEARS)]),
            *_download(mic, "a few minutes for ~500 stocks"),
            *_train(mic, _years_ago(TRAIN_YEARS)), _test_zones(mic)])

    mic = (req.mic or "").upper()
    if mic not in list_packs():
        raise HTTPException(400, f"Unknown market {mic!r}.")
    symbols = _symbols(req.symbols or "")
    model_index = MODEL_INDEX.get(mic)          # a broad index the market's model learns from
    if not symbols:
        raise HTTPException(400, "Please enter at least one stock.")
    if not model_index and len(symbols) < MIN_STOCKS:
        raise HTTPException(400, f"Please enter at least {MIN_STOCKS} stocks — for this market the model "
                                 "learns from your list, so it needs a handful to compare.")
    if len(symbols) > MAX_STOCKS:
        raise HTTPException(400, f"Please start with {MAX_STOCKS} stocks or fewer.")
    data_dir().mkdir(parents=True, exist_ok=True)
    listed = data_dir() / f"ui_universe_{mic}.csv"
    listed.write_text("\n".join(["symbol", *symbols]) + "\n")
    steps = [Step("Saving your stock list", ["universe", "import", str(listed), "--mic", mic])]
    if model_index:
        steps.append(Step(f"Loading the {SUPPORTED[model_index][1]}, so the model learns from companies "
                          "of every size", ["universe", "fetch-index", model_index, "--role", "model",
                                            "--since", _years_ago(PRICE_YEARS)]))
    return start_job(f"Setting up {mic}", [
        *steps, *_download(mic, "about 10 minutes the first time" if model_index else None),
        *_train(mic, _years_ago(TRAIN_YEARS)), _test_zones(mic),
        Step("Fetching recent news headlines", ["news", "pull", "--market", mic], optional=True)])


@router.post("/refresh")
def refresh() -> dict[str, Any]:
    """Update every market that has real data. Only the prices are needed: a model that cannot be trained
    again stays as it was, and must not keep the next market from its new prices."""
    mics = [m["mic"] for m in state()["markets"] if not m["demo"]]
    if not mics and not jobs.is_busy():
        raise HTTPException(400, "There is no real market data to refresh. The demo uses fake data.")
    month_ago = (datetime.now(tz=UTC) - timedelta(days=30)).strftime("%Y-%m-%d")
    steps: list[Step] = []
    for mic in mics:
        steps += [
            Step(f"Getting the latest {mic} prices", _pull(mic, "bars_daily", month_ago)),
            Step(f"Fetching {mic} news", ["news", "pull", "--market", mic], optional=True),
            Step(f"Updating {mic} company financials", _pull(mic, _FINANCIALS), optional=True),
            *_train(mic, _years_ago(TRAIN_YEARS), f"Re-teaching the {mic} model", needed=False),
            _test_zones(mic, f"Re-testing the {mic} buy and sell zone rules")]
    return start_job("Updating your data", steps)


# ── Steps ────────────────────────────────────────────────────────────────────

_FINANCIALS = "fundamentals,corporate_actions"


def _years_ago(years: int) -> str:
    return (datetime.now(tz=UTC) - timedelta(days=365 * years)).strftime("%Y-%m-%d")


def _pull(mic: str, what: str, since: str | None = None) -> list[str]:
    return ["data", "pull", "--market", mic, *(["--since", since] if since else []), "--capabilities", what]


def _download(mic: str, how_long: str | None) -> list[Step]:
    return [Step(f"Downloading {PRICE_YEARS} years of prices" + (f" ({how_long})" if how_long else ""),
                 _pull(mic, "bars_daily", _years_ago(PRICE_YEARS))),
            Step("Loading company financials (earnings, valuation)", _pull(mic, _FINANCIALS), optional=True)]


def _train(mic: str, since: str, title: str = "Teaching the model", needed: bool = True) -> list[Step]:
    """One step per horizon. Setting up needs only the 1-month model: a short history may be too little
    for the 3-month one."""
    return [Step(f"{title} ({HORIZONS[h].label})",
                 ["train", "--market", mic, "--since", since, "--horizon", h],
                 optional=not needed or h != "swing_20d")
            for h in ("swing_20d", "swing_5d", "positional_60d")]


def _test_zones(mic: str, title: str = "Testing the buy and sell zone rules on past prices") -> Step:
    return Step(title, ["zones", "test", "--market", mic], optional=True)


def _symbols(text: str) -> list[str]:
    found = list(dict.fromkeys(t for t in re.split(r"[\s,;]+", text.upper()) if t))
    wrong = [t for t in found if not _SYMBOL.fullmatch(t)]
    if wrong:
        raise HTTPException(400, f"These don't look like stock symbols: {', '.join(wrong[:5])}")
    return found
