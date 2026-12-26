"""
The Stocks page: which markets are set up, a market's ranked list, and everything known about one stock.

A forecast is shown only when testing found an edge (see ``quant.trust``). Prices, financials, zones
and the profile are measured, so they are always shown.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import polars as pl

from learntrade.core.types import Forecast, InstrumentId
from learntrade.data.analyst import broker_calls, fetch_consensus, summarise_calls
from learntrade.data.freshness import list_dates
from learntrade.data.news import NewsStore, news_file, recent_headlines
from learntrade.data.providers.yahoo import yahoo_ticker
from learntrade.data.store import PITStore
from learntrade.features.fundamentals import snapshot
from learntrade.quant import zone_backtest
from learntrade.quant.forecasts import forecast_unlisted, todays_forecasts
from learntrade.quant.horizons import get_horizon
from learntrade.quant.profile import profiles
from learntrade.quant.reliability import model_reliability
from learntrade.quant.signals import build_signals
from learntrade.quant.trust import (
    NO_EDGE_NOTE,
    QUICK_NOTE,
    gate_forecast,
    is_company,
    non_company_note,
    price_summary,
    why_unfamiliar,
)
from learntrade.quant.zones import HISTORY, zones_now

logger = logging.getLogger(__name__)
CONSENSUS_CACHE = "analyst_cache.json"


def overview(store: PITStore, data_dir: Path) -> dict[str, Any]:
    """The markets with a stock list, the trained models and how many news articles are stored."""
    markets, now = [], datetime.now(tz=UTC)
    for m in store.bar_summary_by_market():
        # Only the stock LIST counts. A market with nothing but the prices of portfolio holdings has
        # nothing to rank, so it is left out.
        listed = len(store.get_universe(m["mic"], now))
        if listed or m["demo"]:
            markets.append({"mic": m["mic"], "instruments": listed or m["n"], "demo": bool(m["demo"]),
                            "last_bar": (list_dates(store, m["mic"]) or {}).get("date")})
    models = []
    for f in sorted((Path(data_dir) / "models").glob("*.pkl")):
        if not f.stem.endswith("_calibrator"):
            market, *horizon = f.stem.split("_")[:3]
            models.append({"market": market, "horizon": "_".join(horizon), "file": f.name})
    articles = 0
    if news_file(data_dir).exists():
        with NewsStore(data_dir) as news:
            articles = news.count()
    return {"markets": markets, "models": models, "news_articles": articles}


def ranked(store: PITStore, data_dir: Path, market: str, horizon: str = "swing_20d",
           model: str = "ridge") -> dict[str, Any]:
    """A market's stock list, strongest forecast first."""
    ranking = todays_forecasts(store, data_dir, market, horizon, model)
    if ranking.problem or not ranking.forecasts:
        return {"ready": False, "reason": ranking.problem or "No forecasts could be made."}
    reliability = model_reliability(store, data_dir, market, horizon, model, ranking.trained)

    meta = store.instrument_meta([str(f.instrument_id) for f in ranking.forecasts])
    companies = [f for f in ranking.forecasts if _is_company(meta, f.instrument_id)]
    funds = [f for f in ranking.forecasts if f not in companies]
    companies.sort(key=lambda f: f.expected_return, reverse=True)
    measured = _profiles(store, data_dir, [str(f.instrument_id) for f in companies], market)

    rows, withheld = [], False
    for place, f in enumerate(companies):
        shown = _gate(f, reliability["level"])
        withheld = shown["gated"]
        factors = (measured.get(str(f.instrument_id)) or {}).get("factors", {})
        rows.append({
            "rank": place + 1, "instrument": str(f.instrument_id), "symbol": f.instrument_id.symbol,
            "name": _name(meta, f.instrument_id), "expected_return": shown["expected_return"],
            "p_up": shown["p_up"], "risk": f.volatility,
            # A strength label is a forecast too, so it is only given with evidence.
            "label": None if withheld else _strength(1 - place / max(len(companies) - 1, 1)),
            "profile": {k: v["percentile"] for k, v in factors.items()}})
    return {
        "ready": True, "market": market, "horizon": horizon, "horizon_label": get_horizon(horizon).label,
        "source": ranking.source, "rough": not ranking.trained, "count": len(rows), "rows": rows,
        "gated": withheld, "gate_note": _why_withheld(ranking.trained) if withheld else None,
        # Funds and indices are not companies: listed apart, never ranked.
        "not_ranked": [{"instrument": str(f.instrument_id), "symbol": f.instrument_id.symbol,
                        "name": _name(meta, f.instrument_id)} for f in funds],
        "reliability": reliability}


def one_stock(open_store: Callable[[], PITStore], data_dir: Path, iid: InstrumentId,
              horizon: str = "swing_20d", model: str = "ridge", download: bool = True) -> dict[str, Any]:
    """
    Everything about one stock. One that is not in the list needs ``download``, which fetches its
    prices and scores it against the list.

    Raises ValueError with the reason when nothing can be said about it.
    """
    now = datetime.now(tz=UTC)
    with open_store() as store:
        ranking = todays_forecasts(store, data_dir, iid.mic, horizon, model)
        forecast = next((f for f in ranking.forecasts if f.instrument_id == iid), None)
        trained, source, outside = ranking.trained, ranking.source, None
        if forecast is None:
            if not download:
                raise ValueError(f"{iid} is not in your {iid.mic} list. Call again with download=True "
                                 "to fetch its prices and score it against your list.")
            forecast = forecast_unlisted(store, data_dir, iid, horizon, model)
            trained, source = True, "trained model, single-stock check"
            better = sum(f.expected_return > forecast.expected_return for f in ranking.forecasts)
            outside = {"would_rank": better + 1, "of": len(ranking.forecasts) + 1}
            now = datetime.now(tz=UTC)
        reliability = model_reliability(store, data_dir, iid.mic, horizon, model, trained)

        meta = store.instrument_meta([str(iid)])
        name, kind = _name(meta, iid), (meta.get(str(iid)) or {}).get("type")
        company = _is_company(meta, iid)
        shown, note = _gate(forecast, reliability["level"]), None
        unfamiliar: list[str] = []
        if shown["gated"]:
            note = _why_withheld(trained)
        if outside and company:
            members = [str(m) for m in store.get_model_current(iid.mic, now)]
            unfamiliar = why_unfamiliar(store, str(iid), members, now)
            if unfamiliar:
                shown = _gate(forecast, None)
                note = ("Not scored: this stock is very different from the stocks the model learned "
                        "from, so its score would not mean anything. " + " ".join(unfamiliar))
        if not company:
            shown.update(gated=True, expected_return=None, p_up=None, low=None, high=None)
            note = non_company_note(kind)
        if shown["gated"] and outside:
            outside = {"of": outside["of"]}          # no "would rank N of M" without evidence

        bars = store.query_bars([iid], as_of=now, since=now - HISTORY)
        zones, tested = zones_now(bars), zone_backtest.load(data_dir, iid.mic)
        prices = (bars.with_columns(pl.col("close").cast(pl.Float64, strict=False)).drop_nulls("close")
                  .filter(pl.col("event_time") >= now - timedelta(days=380)))
        closes = prices["close"].to_list()
        financials = snapshot(store, str(iid), closes[-1] if closes else None, now) if company else {}
        profile = _profiles(store, data_dir, [str(iid)], iid.mic, {str(iid): company}).get(str(iid))
        position = _position(store, data_dir, str(iid))

    # The data file is closed by now: a slow website must not keep other windows waiting.
    analysts = _analysts(data_dir, iid, name, zones, now) if company else None
    return {
        "instrument": str(iid), "symbol": iid.symbol, "name": name, "horizon": horizon,
        "horizon_label": get_horizon(horizon).label, "source": source, "rough": not trained,
        "is_company": company,
        "asset_type": kind if company or (kind or "EQUITY").upper() != "EQUITY" else "FUND_OR_INDEX",
        **shown, "gate_note": note, "unfamiliar": unfamiliar, "risk": forecast.volatility,
        "outside": outside, "reliability": reliability,
        "price_summary": price_summary(closes),
        "closes": [{"d": f"{d:%Y-%m-%d}", "c": c}
                   for d, c in zip(prices["event_time"][-120:], closes[-120:], strict=True)],
        "news": recent_headlines(data_dir, str(iid), now), "fundamentals": financials, "profile": profile,
        "zones": zones, "analysts": analysts,
        "signals": build_signals(zones, profile, tested, position, (analysts or {}).get("consensus")),
        "zone_stats": tested and {k: tested.get(k) for k in ("computed_at", "data_from", "data_through",
                                                              "stocks")}}


def _gate(f: Forecast, level: str | None) -> dict[str, Any]:
    return gate_forecast(f.expected_return, f.p_positive, f.quantiles.q05, f.quantiles.q95, level)


def _why_withheld(trained: bool) -> str:
    return NO_EDGE_NOTE if trained else QUICK_NOTE


def _strength(share: float) -> str:
    """In words, from a place in the list (1 = strongest, 0 = weakest)."""
    return ("Among the strongest" if share >= 0.8 else "Above average" if share >= 0.6 else
            "Middle of the pack" if share > 0.4 else "Below average" if share > 0.2 else
            "Among the weakest")


def _name(meta: dict[str, dict[str, Any]], iid: str) -> str | None:
    return (meta.get(str(iid)) or {}).get("name")


def _is_company(meta: dict[str, dict[str, Any]], iid: str) -> bool:
    return is_company((meta.get(str(iid)) or {}).get("type"), str(iid), _name(meta, iid))


def _profiles(store: PITStore, data_dir: Path, ids: list[str], market: str,
              company: dict[str, bool] | None = None) -> dict[str, dict[str, Any]]:
    """An extra: the page still loads without it."""
    try:
        return profiles(store, ids, market, data_dir, company=company)
    except Exception:
        logger.warning("No profiles for %s", market, exc_info=True)
        return {}


def _position(store: PITStore, data_dir: Path, iid: str) -> dict[str, Any] | None:
    """This stock's weight and profit or loss in the saved portfolio, if it is held."""
    from learntrade.portfolio.analysis import analyse
    from learntrade.portfolio.book import load_holdings

    holdings, _ = load_holdings(data_dir)
    if not any(h.id == iid for h in holdings):
        return None
    row = next(r for r in analyse(store, holdings)["holdings"] if r["id"] == iid)
    return {"weight": row["weight"], "pnl_pct": row["pnl_pct"]}


def _analysts(data_dir: Path, iid: InstrumentId, name: str | None, zones: dict[str, Any] | None,
              now: datetime) -> dict[str, Any]:
    """What outside sources say: analysts' ratings and broker calls found in headlines."""
    calls = []
    if news_file(data_dir).exists():
        with NewsStore(data_dir) as news:
            calls = broker_calls(news, str(iid), now, name=name)
    return {
        "consensus": fetch_consensus(yahoo_ticker(iid), Path(data_dir) / CONSENSUS_CACHE),
        "calls": calls, "call_summary": summarise_calls(calls, zones["price"] if zones else None),
        "note": "Opinions from outside sources, shown for context only. Analyst targets tend to be "
                "optimistic, and LearnTrade has not checked them."}
