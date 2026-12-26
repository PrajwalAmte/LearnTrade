"""The Stocks page."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException

from learntrade import stocks
from learntrade.api.common import data_dir, open_store
from learntrade.core.types import InstrumentId

router = APIRouter()


@router.get("/rank")
def rank(market: str, horizon: str = "swing_20d", model: str = "ridge") -> dict[str, Any]:
    try:
        with open_store() as store:
            return stocks.ranked(store, data_dir(), market, horizon, model)
    except ValueError as exc:                   # an unknown horizon or model
        raise HTTPException(400, str(exc)) from exc


@router.get("/stock/{instrument_id}")
def stock(instrument_id: str, horizon: str = "swing_20d", model: str = "ridge") -> dict[str, Any]:
    try:
        iid = InstrumentId(instrument_id)
    except ValueError:
        raise HTTPException(400, "Expected something like XNYS:SYM01") from None
    try:
        return stocks.one_stock(open_store, data_dir(), iid, horizon, model)
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc
