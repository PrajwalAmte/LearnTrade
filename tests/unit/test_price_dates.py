"""Figures say which day's prices they use, new downloads count at once, and shares listed on both
exchanges are priced on NSE. Prices are made up so every answer is known."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta

import pytest

from learntrade.core.types import InstrumentId, Observation
from learntrade.data.freshness import price_dates, weekdays_behind
from learntrade.data.providers.yahoo import YahooProvider
from learntrade.data.store.pit import PITStore
from learntrade.portfolio import book, thesis
from learntrade.portfolio import resolve as lookup
from learntrade.portfolio.analysis import analyse
from learntrade.portfolio.book import load_holdings, refresh_prices, save_holdings
from learntrade.portfolio.moves import explain_move
from learntrade.portfolio.resolve import Holding
from learntrade.portfolio.state import load_state
from learntrade.portfolio.tradecheck import check_buy

NOW = datetime.now(tz=UTC)
OPEN = NOW.replace(hour=4, minute=0, second=0, microsecond=0)


def bars(iid: str, prices: list[float], end: int = 1, known: datetime | None = None):
    """Daily bars ending ``end`` days ago; ``known`` is when they were downloaded."""
    n = len(prices)
    return [Observation(
        instrument_id=InstrumentId(iid), source_id="yahoo", kind="bar",
        event_time=(t := OPEN - timedelta(days=n - 1 - i + end)),
        available_at=known or t + timedelta(hours=7),
        payload={"open": p, "high": p, "low": p, "close": p, "adj_close": p, "volume": 1000})
        for i, p in enumerate(prices)]


def stock(symbol: str, quantity: float = 10, cost: float | None = 100, mic: str = "XNSE", **kw):
    return Holding(f"{symbol} Limited", quantity, cost, id=f"{mic}:{symbol}", kind="stock",
                   asset_class="Indian stocks", sector="Technology", **kw)


def stock_list(mic: str, symbols: list[str]) -> Observation:
    at = OPEN - timedelta(days=400)
    return Observation(instrument_id=None, source_id="typed", kind="universe", event_time=at,
                       available_at=at, payload={"mic": mic, "members": symbols})


@pytest.fixture
def data(tmp_path):
    store = PITStore(tmp_path)
    yield store, tmp_path
    store.close()


@pytest.fixture
def yahoo(monkeypatch):
    """A stand-in price source: symbol -> closes, stamped with the time they were downloaded."""
    prices: dict[str, list[float]] = {}

    def fetch(self, request):
        for iid in request.instruments:
            yield from bars(str(iid), prices.get(str(iid), []), known=datetime.now(tz=UTC))

    monkeypatch.setattr(YahooProvider, "fetch", fetch)
    monkeypatch.setattr(YahooProvider, "_fetch_splits", lambda self, iid: [])
    monkeypatch.setattr(YahooProvider, "_fetch_fundamentals", lambda self, iid: [])
    monkeypatch.setattr(lookup, "resolve", lambda raw, resolver: [
        Holding(r.name or r.symbol, 0, None, kind="stock", asset_class="Indian stocks",
                id=f"XNSE:{r.symbol}" if f"XNSE:{r.symbol}" in prices else None) for r in raw])
    monkeypatch.setattr(lookup.Resolver, "_probe", lambda self, ticker: (
        {"symbol": ticker} if f"XNSE:{ticker.removesuffix('.NS')}" in prices else None))
    return prices


# ── A download counts at once ────────────────────────────────────────────────

def test_the_first_check_of_a_new_stock_uses_the_prices_it_just_downloaded(data, yahoo):
    store, folder = data
    store.ingest(bars("XNSE:AAA", [100.0] * 420))
    save_holdings(folder, [stock("AAA")], "test")
    yahoo["XNSE:NEW"] = [50.0] * 300
    out = check_buy(store, folder, load_state(store, folder, offline=True), "NEW", 500, download=True)
    assert out["quantity"] == 10 and out["price"] == 50


def test_a_download_over_old_prices_explains_the_latest_weeks(data, yahoo):
    """The rows it replaces must not leave an older stretch behind to be explained instead."""
    store, folder = data
    store.ingest(bars("XNSE:AAA", [100.0] * 420) + bars("XNSE:OLD", [10.0] * 420, end=35))
    save_holdings(folder, [stock("AAA")], "test")
    yahoo["XNSE:OLD"] = [20.0] * 300
    out = explain_move(store, folder, load_state(store, folder, offline=True), "OLD", 30, download=True)
    assert out["to"] == (NOW - timedelta(days=1)).date().isoformat() and out["price"] == 20


def test_a_purchase_check_does_not_use_a_month_old_price(data, yahoo):
    store, folder = data
    store.ingest(bars("XNSE:AAA", [100.0] * 420) + bars("XNSE:OLD", [10.0] * 420, end=35))
    save_holdings(folder, [stock("AAA")], "test")
    yahoo["XNSE:OLD"] = [20.0] * 300
    state = load_state(store, folder, offline=True)
    assert check_buy(store, folder, state, "OLD", 100)["price"] == 10      # nothing is downloaded unasked
    assert check_buy(store, folder, load_state(store, folder, offline=True), "OLD", 100,
                     download=True)["price"] == 20


# ── Which day the prices are from ────────────────────────────────────────────

def test_weekends_do_not_make_prices_old():
    friday = date(2026, 12, 18)
    assert weekdays_behind(friday, date(2026, 12, 21)) == 0          # Monday: Friday is the latest close
    assert weekdays_behind(friday, date(2026, 12, 24)) == 3
    assert not price_dates({"A": friday}, date(2026, 12, 21))["stale"]
    old = price_dates({"A": friday, "B": friday, "C": date(2026, 11, 3)}, date(2026, 12, 24))
    assert old["stale"] and old["date"] == "2026-12-18" and "18 Dec 2026" in old["text"]
    assert [x["name"] for x in old["older"]] == ["C"]
    assert price_dates({}, friday) is None


def test_a_portfolio_is_dated_by_its_prices_not_by_the_clock(data):
    store, _ = data
    store.ingest(bars("XNSE:AAA", [100.0] * 100, end=20) + bars("XNSE:BBB", [100.0] * 100, end=20))
    a = analyse(store, [stock("AAA"), stock("BBB")])
    day = (NOW - timedelta(days=20)).date().isoformat()
    assert a["as_of"] == a["prices"]["date"] == day and a["prices"]["stale"]


def test_the_checks_and_the_ai_tools_say_when_prices_are_old(data, monkeypatch):
    from learntrade import mcp_server
    from learntrade.portfolio.advisor import checks

    store, folder = data
    store.ingest(bars("XNSE:AAA", [100.0] * 100, end=20))
    save_holdings(folder, [stock("AAA")], "test")
    state = load_state(store, folder, offline=True)
    items = [i for i in checks(store, folder, state)["items"] if i["rule"] == "stale_prices"]
    assert len(items) == 1 and "20 days ago" in items[0]["message"]
    day = (NOW - timedelta(days=20)).date().isoformat()
    monkeypatch.setattr(mcp_server, "_call", lambda fn, *a: {"ready": True, **state.analysis})
    out = mcp_server.tool_portfolio()
    assert out["as_of"] == out["holdings"][0]["price_date"] == day and out["prices"]["stale"]

    store.ingest(bars("XNSE:AAA", [100.0] * 100))
    state = load_state(store, folder, offline=True)
    assert "stale_prices" not in {i["rule"] for i in checks(store, folder, state)["items"]}


def test_the_stock_list_is_as_old_as_most_of_it(tmp_path, monkeypatch):
    """Updating the prices of a few holdings must not make the whole list look fresh."""
    from learntrade.api.routes import workspace as w
    from learntrade.quant.profile import reference
    from learntrade.quant.screener import ideas

    store = PITStore(tmp_path)
    ids = [f"XNSE:S{i}" for i in range(5)]
    store.ingest([stock_list("XNSE", [i.split(":")[1] for i in ids])])
    for i in ids:
        store.ingest(bars(i, [100.0] * 300, end=2 if i == ids[0] else 40))
    first = reference(store, "XNSE", tmp_path, NOW)
    assert ideas(store, "XNSE", tmp_path, None, now=NOW)["scanned"] == 5    # looked at, not found
    old = (NOW - timedelta(days=40)).date().isoformat()
    assert first["as_of"] == old and w._list_prices(store, "XNSE")["date"] == old
    # The rest catches up to a day that was already there: the saved comparison must be redone.
    for i in ids[1:]:
        store.ingest(bars(i, [200.0] * 300, end=2), replace=True)
    assert reference(store, "XNSE", tmp_path, NOW)["as_of"] != old
    store.close()


# ── Profit only where the cost is known ──────────────────────────────────────

def test_a_holding_without_a_cost_is_not_all_profit(data):
    store, folder = data
    holdings = [stock("AAA", 10, 100, file_price=110.0), stock("BBB", 10, None, file_price=500.0)]
    a = analyse(store, holdings)
    assert a["totals"]["value"] == 6100 and a["totals"]["invested"] == 1000
    assert a["totals"]["pnl"] == pytest.approx(100) and a["totals"]["pnl_pct"] == pytest.approx(0.10)
    assert a["totals"]["cost_unknown"] == ["BBB Limited"]
    assert any("BBB Limited" in n and "cost" in n for n in a["notes"])
    save_holdings(folder, holdings, "test")
    assert book.list_snapshots(folder)[-1]["pnl"] == pytest.approx(100)


# ── One share, two exchanges ─────────────────────────────────────────────────

def test_updating_prices_moves_a_bse_holding_to_its_nse_listing(data, yahoo):
    store, folder = data
    store.ingest(bars("XBOM:TWO", [100.0] * 25))
    save_holdings(folder, [stock("TWO", mic="XBOM")], "Kite")
    before = json.loads((folder / "portfolio" / "holdings.json").read_text())
    thesis.add(store, folder, load_state(store, folder, offline=True), "TWO", "It grows",
               in_words="the founder leaves")
    yahoo.update({"XNSE:TWO": [100.4] * 300, "XNSE:NIFTY50": [100.0] * 300, "XBOM:TWO": [100.0] * 25})
    refresh_prices(store, folder)
    (h,), meta = load_holdings(folder)
    assert h.id == "XNSE:TWO" and h.quantity == 10
    assert meta["imported_at"] == before["imported_at"]             # the holdings are no newer than before
    review = thesis.review(store, folder, load_state(store, folder, offline=True))
    assert review["theses"][0]["instrument"] == "XNSE:TWO" and not review["stocks_without_one"]


def test_a_different_company_with_the_same_symbol_is_left_alone(data, yahoo):
    store, folder = data
    store.ingest(bars("XBOM:TWO", [100.0] * 25))
    save_holdings(folder, [stock("TWO", mic="XBOM")], "Kite")
    yahoo.update({"XNSE:TWO": [740.0] * 300, "XNSE:NIFTY50": [100.0] * 300, "XBOM:TWO": [100.0] * 25})
    refresh_prices(store, folder)
    assert load_holdings(folder)[0][0].id == "XBOM:TWO"


def test_a_bse_only_portfolio_still_uses_the_nse_list(data):
    """BSE sorts before NSE, and there is no BSE list to search or compare with."""
    from learntrade.api.routes import workspace as w

    store, _ = data
    store.ingest([stock_list("XNSE", ["S1"])])
    assert w._list_market(store, "XBOM", NOW) == "XNSE"
    assert w._list_market(store, "XNYS", NOW) == "XNYS"
    assert w._ideas_market(store, ["XBOM:A", "XBOM:B", "XNSE:C", "AMFI:1"], NOW) == "XNSE"
    assert w._ideas_market(store, ["AMFI:1"], NOW) is None


def test_nothing_is_downloaded_twice_when_there_are_trades(data, monkeypatch):
    """The trade history needs the same prices as the holdings, from further back."""
    store, folder = data
    asked: list[tuple[str, str]] = []

    def answer(what):
        def fetch(self, request):
            ids = getattr(request, "instruments", None) or [request]
            asked.extend((what, str(i)) for i in ids)
            assert self is providers.setdefault(what, self)        # one downloader keeps its pauses
            return [o for i in ids for o in bars(str(i), [100.0] * 5)] if what == "prices" else []
        return fetch
    providers: dict[str, YahooProvider] = {}
    monkeypatch.setattr(YahooProvider, "fetch", answer("prices"))
    monkeypatch.setattr(YahooProvider, "_fetch_splits", answer("splits"))
    monkeypatch.setattr(YahooProvider, "_fetch_fundamentals", answer("financials"))
    save_holdings(folder, [stock("AAA"), stock("BBB")], "test")

    both = {"XNSE:AAA", "XNSE:BBB"}
    assert refresh_prices(store, folder) == {}
    assert {i for w, i in asked if w == "prices"} == both | {"XNSE:NIFTY50"}
    assert {i for w, i in asked if w == "financials"} == both
    asked.clear()
    providers.clear()

    book.merge_trades(folder, [{"symbol": "AAA", "isin": None, "date": "2026-01-05", "side": "buy",
                                "quantity": 10.0, "price": 100.0, "id": "1", "exchange": "NSE",
                                "kind": "stock"}])
    assert refresh_prices(store, folder) == {}
    assert len(asked) == len(set(asked)), "asked twice"
    assert {i for w, i in asked if w == "prices"} >= both | {"XNSE:NIFTY50"}
    assert {i for w, i in asked if w == "financials"} == both
