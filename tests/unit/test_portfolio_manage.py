"""Trade history, tax lots, returns, policy checks, rebalancing and the decision journal."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta

import pytest

from learntrade.core.types import InstrumentId, Observation
from learntrade.data.providers.yahoo import parse_dividends
from learntrade.data.store.pit import PITStore
from learntrade.portfolio import journal
from learntrade.portfolio.advisor import checks, rebalance, tax_report
from learntrade.portfolio.book import (
    import_portfolio,
    load_holdings,
    load_trades,
    merge_trades,
    save_holdings,
)
from learntrade.portfolio.kite import normalise_trades
from learntrade.portfolio.ledger import (
    Txn,
    adjust,
    assign_ids,
    is_tradebook,
    parse_tradebook,
)
from learntrade.portfolio.performance import performance, xirr
from learntrade.portfolio.policy import Policy, load_policy
from learntrade.portfolio.resolve import Holding
from learntrade.portfolio.state import load_state
from learntrade.portfolio.tax import (
    Sale,
    category,
    estimate_tax,
    financial_year,
    is_long,
    match_lots,
)

UTC = UTC
NOW = datetime.now(tz=UTC)
TODAY = NOW.date()
HEADER = ("symbol,isin,trade_date,exchange,segment,series,trade_type,auction,quantity,price,"
          "trade_id,order_id,order_execution_time")


def ago(days: int) -> date:
    return TODAY - timedelta(days=days)


def row(symbol: str, day: date, side: str, qty: float, price: float, tid: str,
        segment: str = "EQ", isin: str = "") -> str:
    return (f"{symbol},{isin},{day},NSE,{segment},EQ,{side},false,{qty},{price},{tid},1,"
            f"{day}T10:00:00")


def book(*rows: str) -> bytes:
    return "\n".join([HEADER, *rows]).encode()


# ── Ledger ───────────────────────────────────────────────────────────────────

def test_a_tradebook_is_recognised_and_holdings_files_are_not():
    assert is_tradebook(book(row("ABC", ago(10), "buy", 1, 10, "1")), "t.csv")
    assert not is_tradebook(b"Instrument,Qty.,Avg. cost,LTP\nABC,1,2,3\n", "h.csv")
    assert not is_tradebook(b"hello,world\n1,2\n", "x.csv")


def test_parse_tradebook_skips_derivatives():
    rows, notes = parse_tradebook(book(
        row("ABC-BE", ago(9), "buy", 5, 100, "11"),
        row("ABC24FUT", ago(9), "buy", 50, 100, "12", segment="FO"),
        "BAD,,not a date,NSE,EQ,EQ,buy,false,1,1,13,1,"), "tradebook.csv")
    assert [(r["symbol"], r["side"], r["quantity"]) for r in rows] == [("ABC", "BUY", 5)]
    assert "1 futures" in " ".join(notes) and "BAD" in " ".join(notes)


def test_the_same_trade_from_kite_and_a_tradebook_is_stored_once(tmp_path):
    day = ago(1)
    kite, _ = normalise_trades([{
        "trade_id": "555", "exchange": "NSE", "tradingsymbol": "ABC", "transaction_type": "BUY",
        "quantity": 2, "average_price": 10, "fill_timestamp": f"{day} 09:30:00"}])
    tradebook, _ = parse_tradebook(book(row("ABC", day, "buy", 2, 10, "555", isin="INE1")), "t.csv")
    other_day, _ = parse_tradebook(book(row("ABC", ago(30), "buy", 2, 9, "555")), "t.csv")
    assert merge_trades(tmp_path, kite) == 1
    assert merge_trades(tmp_path, tradebook) == 0
    assert load_trades(tmp_path)[0]["isin"] == "INE1"          # the richer row is kept
    assert merge_trades(tmp_path, kite) == 0 and load_trades(tmp_path)[0]["isin"] == "INE1"
    assert merge_trades(tmp_path, other_day) == 1              # ids repeat across days


def test_importing_a_tradebook_leaves_the_holdings_alone(tmp_path):
    save_holdings(tmp_path, [Holding("Kept Ltd", 3, 5, id="XNSE:KEPT", kind="stock")], "h.csv")
    res = import_portfolio(None, tmp_path, [(book(row("ABC", ago(3), "buy", 1, 10, "1")), "t.csv")],
                           offline=True)
    assert res["trades"]["new"] == 1 and res["holdings"] == []
    assert [h.id for h in load_holdings(tmp_path)[0]] == ["XNSE:KEPT"]


def test_isin_links_a_renamed_symbol_to_the_current_holding():
    held = [Holding("Eternal", 5, 1, id="XNSE:ETERNAL", kind="stock", isin="INE758T01015")]
    trades, _ = parse_tradebook(book(
        row("ZOMATO", ago(400), "buy", 5, 100, "1", isin="INE758T01015")), "t.csv")
    txns, notes = assign_ids(trades, held)
    assert [t.id for t in txns] == ["XNSE:ETERNAL"] and notes == []


def test_splits_scale_old_trades_and_a_bonus_is_a_free_lot_for_tax():
    buy = Txn("XNSE:A", ago(100), "BUY", 10, 200.0)
    splits = {"XNSE:A": [(ago(50), 2.0)]}
    plain = adjust([buy], splits)
    assert (plain[0].quantity, plain[0].price) == (20, 100)
    bonus = adjust([buy], splits, {("XNSE:A", ago(50))})
    assert [(t.day, t.quantity, t.price) for t in bonus] == [(ago(100), 10, 200.0),
                                                             (ago(50), 10, 0.0)]


def test_oldest_lots_are_sold_first_and_same_day_trades_are_intraday():
    txns = [Txn("XNSE:A", ago(30), "BUY", 10, 100), Txn("XNSE:A", ago(20), "BUY", 10, 200),
            Txn("XNSE:A", ago(10), "BUY", 4, 50), Txn("XNSE:A", ago(10), "SELL", 4, 60),
            Txn("XNSE:A", ago(5), "SELL", 15, 300), Txn("XNSE:B", ago(5), "SELL", 1, 9)]
    sales, lots, unmatched = match_lots(txns)
    assert [(s.quantity, s.buy_price, s.intraday) for s in sales] == [
        (4, 50, True), (10, 100, False), (5, 200, False)]
    assert [(lot.quantity, lot.price) for lot in lots["XNSE:A"]] == [(5, 200)]
    assert unmatched == [{"id": "XNSE:B", "day": ago(5).isoformat(), "quantity": 1, "price": 9}]


# ── Tax ──────────────────────────────────────────────────────────────────────

def test_holding_periods():
    bought = date(2025, 3, 10)
    assert not is_long("equity", bought, date(2026, 3, 10))       # exactly 12 months: short
    assert is_long("equity", bought, date(2026, 3, 11))
    assert not is_long("unlisted_other", bought, date(2026, 6, 1))
    assert is_long("unlisted_other", bought, date(2027, 3, 11))
    assert not is_long("debt", date(2023, 4, 1), date(2030, 1, 1))   # always taxed at slab
    assert category({"kind": "etf", "asset_class": "Gold"}) == "listed_other"
    assert category({"kind": "fund", "asset_class": "Gold"}) == "unlisted_other"
    assert financial_year(date(2026, 3, 31)) == "2025-26"
    assert financial_year(date(2026, 4, 1)) == "2026-27"


def test_tax_sets_off_losses_and_applies_the_exemption():
    p = Policy(cess=0.0, slab_rate=0.30)
    r = estimate_tax({"lt_equity": 200_000}, p)
    assert r["estimated_tax"] == 75_000 * 0.125 and r["exemption_left"] == 0
    # a short-term loss goes against short-term gains first, then long-term
    r = estimate_tax({"st_equity": -50_000, "lt_equity": 200_000}, p)
    assert r["estimated_tax"] == 25_000 * 0.125
    # a long-term loss cannot reduce short-term gains
    r = estimate_tax({"st_equity": 10_000, "lt_equity": -40_000}, p)
    assert r["estimated_tax"] == 2_000 and r["unused_long_term_loss"] == 40_000
    assert estimate_tax({"st_equity": 1000}, Policy())["estimated_tax"] == pytest.approx(208)
    assert Sale("x", 2, ago(1), TODAY, 10, 15).gain == 10


def test_policy_file_is_read_and_mistakes_are_reported(tmp_path):
    (tmp_path / "portfolio").mkdir()
    (tmp_path / "portfolio" / "policy.toml").write_text(
        '[limits]\nmax_stock = 0.1\nmax_stocks = 1\n[targets]\n"Gold" = 0.2\nband = 0.01\n'
        '[tax]\nslab_rate = 0.2\n[[tax.bonus]]\nsymbol = "abc"\ndate = 2025-08-26\n')
    p = load_policy(tmp_path)
    assert (p.max_stock, p.band, p.slab_rate, p.targets) == (0.1, 0.01, 0.2, {"Gold": 0.2})
    assert p.bonuses == [("XNSE:ABC", date(2025, 8, 26))]
    text = " ".join(p.problems)
    assert "max_stocks" in text and "not 100%" in text
    (tmp_path / "portfolio" / "policy.toml").write_text("this is not toml =")
    assert "could not be read" in load_policy(tmp_path).problems[0]


def test_dividends_are_read_from_the_chart_events():
    ts = int(datetime(2026, 5, 4, 3, 45, tzinfo=UTC).timestamp())
    obs = parse_dividends(InstrumentId("XNSE:A"), {"chart": {"result": [
        {"events": {"dividends": {str(ts): {"amount": 5.5, "date": ts}}}}]}})
    assert obs[0].payload == {"type": "dividend", "amount": 5.5}
    assert obs[0].source_version == "dividend"


# ── Returns, checks, rebalancing, journal ────────────────────────────────────

def _bars(store, iid: str, prices: dict[date, float]) -> None:
    store.ingest([Observation(
        instrument_id=InstrumentId(iid), source_id="t", kind="bar",
        event_time=datetime(d.year, d.month, d.day, 10, tzinfo=UTC) - timedelta(hours=1),
        available_at=NOW - timedelta(minutes=1),
        payload={"open": p, "high": p, "low": p, "close": p, "volume": 1000, "adj_close": p},
    ) for d, p in prices.items()])


def _line(start: float, end: float, days: int = 450) -> dict[date, float]:
    return {ago(days - i): start + (end - start) * i / days for i in range(days + 1)}


def _setup(tmp_path, abc_end: float = 200.0):
    """ABC bought 400 days ago at its price then and doubled; XYZ halved; the index rose 10%."""
    abc, xyz, nifty = _line(100, abc_end), _line(200, 100), _line(1000, 1100)
    with PITStore(tmp_path) as store:
        _bars(store, "XNSE:ABC", abc)
        _bars(store, "XNSE:XYZ", xyz)
        _bars(store, "XNSE:NIFTY50", nifty)
    merge_trades(tmp_path, parse_tradebook(book(
        row("ABC", ago(400), "buy", 100, round(abc[ago(400)], 2), "1"),
        row("XYZ", ago(400), "buy", 10, round(xyz[ago(400)], 2), "2")), "t.csv")[0])
    save_holdings(tmp_path, [
        Holding("ABC Ltd", 100, abc[ago(400)], id="XNSE:ABC", kind="stock",
                asset_class="Indian stocks", sector="Tech"),
        Holding("XYZ Ltd", 10, xyz[ago(400)], id="XNSE:XYZ", kind="stock",
                asset_class="Indian stocks", sector="Banks")], "h.csv")
    return abc, xyz, nifty


def test_xirr():
    assert xirr([(ago(365), -100), (TODAY, 110)]) == pytest.approx(0.10)
    assert xirr([(ago(365), -100)]) is None
    assert xirr([(TODAY, -100), (TODAY, 110)]) is None


def test_returns_are_compared_with_the_same_money_in_the_index(tmp_path):
    abc, xyz, nifty = _setup(tmp_path)
    with PITStore(tmp_path) as store:
        store.ingest([Observation(
            instrument_id=InstrumentId("XNSE:ABC"), source_id="t", kind="corporate_action",
            event_time=datetime.combine(ago(100), datetime.min.time(), UTC),
            available_at=NOW - timedelta(days=99), payload={"type": "dividend", "amount": 2.0},
            source_version="dividend")])
        state = load_state(store, tmp_path, offline=True)
    p = performance(state)
    money_in = 100 * round(abc[ago(400)], 2) + 10 * round(xyz[ago(400)], 2)
    value = 100 * 200 + 10 * 100
    assert p["money_in_net"] == pytest.approx(money_in) and p["value"] == pytest.approx(value)
    assert p["dividends_estimated"] == 200 and p["xirr_with_dividends"] > p["xirr"] > 0
    n50 = next(b for b in p["benchmarks"] if b["name"] == "Nifty 50")
    assert n50["value"] == pytest.approx(money_in / nifty[ago(400)] * 1100, rel=1e-4)
    assert n50["you_minus_index"] == pytest.approx(value - n50["value"], abs=0.02)
    assert any("Nifty 500" in n for n in p["notes"])          # no data: said, not invented
    assert p["curve"][-1]["value"] == pytest.approx(value) and p["excluded"] == []


def test_a_missing_sale_excludes_the_instrument_from_returns(tmp_path):
    _setup(tmp_path)
    save_holdings(tmp_path, [Holding("ABC Ltd", 40, 100, id="XNSE:ABC", kind="stock",
                                     asset_class="Indian stocks")], "h.csv")
    with PITStore(tmp_path) as store:
        state = load_state(store, tmp_path, offline=True)
    status = {r["id"]: r["status"] for r in state.reconciliation}
    assert status == {"XNSE:ABC": "ledger_exceeds", "XNSE:XYZ": "ledger_exceeds"}
    p = performance(state)
    assert not p["available"]
    assert {x["name"] for x in p["excluded"]} == {"ABC Ltd", "XYZ"}   # XYZ is no longer held


def test_checks_follow_the_policy_and_mark_new_items(tmp_path):
    _setup(tmp_path)
    with PITStore(tmp_path) as store:
        state = load_state(store, tmp_path, offline=True)
        first = checks(store, tmp_path, state, remember=True)
        again = checks(store, tmp_path, state)
    rules = {(i["rule"], i["name"]) for i in first["items"]}
    assert ("max_stock", "ABC Ltd") in rules and ("loss_from_cost", "XYZ Ltd") in rules
    assert ("max_sector", "Tech") in rules
    assert all(i["new"] for i in first["items"]) and not any(i["new"] for i in again["items"])
    assert first["targets_set"] is False


def test_rebalance_trims_to_the_limit_and_prices_the_tax(tmp_path):
    abc, *_ = _setup(tmp_path)
    (tmp_path / "portfolio" / "policy.toml").write_text(
        "[limits]\nmax_stock = 0.5\nmax_sector = 1.0\n[tax]\nltcg_exemption = 0\ncess = 0.0\n")
    with PITStore(tmp_path) as store:
        state = load_state(store, tmp_path, offline=True)
    res = rebalance(state)
    (sell,) = res["sells"]
    # ABC is 20,000 of 21,000; half is 10,500, so 9,500 has to go: 47.5 shares, rounded up
    assert sell["name"] == "ABC Ltd" and sell["quantity"] == 48
    gain = sell["quantity"] * (200 - round(abc[ago(400)], 2))
    assert sell["gain"] == pytest.approx(gain, abs=0.01)
    assert sell["estimated_extra_tax"] == pytest.approx(gain * 0.125, abs=0.01)   # long term
    assert sell["estimated_charges"] > 0
    # enough new money removes the need to sell
    assert rebalance(state, new_cash=25_000)["sells"] == []


def test_rebalance_sends_new_money_to_what_is_under_target(tmp_path):
    _setup(tmp_path)
    (tmp_path / "portfolio" / "policy.toml").write_text(
        '[limits]\nmax_stock = 1.0\nmax_sector = 1.0\n[targets]\n'
        '"Indian stocks" = 0.7\n"Gold" = 0.3\n')
    with PITStore(tmp_path) as store:
        state = load_state(store, tmp_path, offline=True)
    res = rebalance(state, new_cash=9_000)
    assert res["sells"] == [] and res["buys"] == [
        {"asset_class": "Gold", "amount": 9000, "gap_to_target": 9000}]


def test_tax_report_counts_this_years_sales_and_losses(tmp_path):
    abc, *_ = _setup(tmp_path)
    merge_trades(tmp_path, parse_tradebook(book(
        row("ABC", ago(1), "sell", 10, 200, "3")), "t.csv")[0])
    with PITStore(tmp_path) as store:
        state = load_state(store, tmp_path, offline=True)
    t = tax_report(state, financial_year(ago(1)))
    assert t["sales"] == 1
    assert t["gains"] == {"lt_equity": pytest.approx(10 * (200 - round(abc[ago(400)], 2)))}
    assert t["estimated_tax"] == 0 and t["exemption_left"] < 125_000
    assert [x["name"] for x in t["lots_at_a_loss"]] == ["XYZ Ltd"]


def test_journal_scores_decisions_against_the_index(tmp_path):
    _setup(tmp_path)
    with PITStore(tmp_path) as store:
        state = load_state(store, tmp_path, offline=True)
    good = journal.add(tmp_path, state, "abc", "buy", "cheap", day=ago(200))
    journal.add(tmp_path, state, "XNSE:XYZ", "sell", "broken", day=ago(200), stop=150)
    journal.add(tmp_path, state, "XYZ", "buy", "dip", day=ago(2))
    assert good["instrument"] == "XNSE:ABC" and good["price"] > 100
    res = journal.review(tmp_path, state)
    assert [d["outcome"] for d in res["decisions"]] == ["helped", "helped", "too early to say"]
    assert res["decisions"][1]["level"] == "at or below your stop"
    assert res["by_action"]["sell"]["helped"] == 1 and "too few" in res["note"]
    assert journal.unlogged(tmp_path, state) == []             # the trades are older than 30 days
    for bad in ({"action": "punt", "reason": "x"}, {"action": "buy", "reason": " "}):
        with pytest.raises(ValueError):
            journal.add(tmp_path, state, "ABC", **bad)
    with pytest.raises(ValueError, match="No stored price"):
        journal.add(tmp_path, state, "NOPE", "buy", "x")


def test_manage_tools_work_over_stdio(tmp_path):
    from tests.unit.test_mcp_server import _call_all

    _setup(tmp_path)
    extra = tmp_path / "more.csv"
    extra.write_bytes(book(row("ABC", ago(3), "buy", 0.5, 198, "9")))
    holdings = tmp_path / "h.csv"
    holdings.write_text("Instrument,Qty.\nABC,1\n")
    out = _call_all(tmp_path, [
        ("import_tradebook", {"paths": [str(holdings)], "download_prices": False}),
        ("import_tradebook", {"paths": [str(extra)], "download_prices": False}),
        ("performance", {}),
        ("tax_summary", {}),
        ("portfolio_checks", {}),
        ("rebalance_ideas", {"new_cash": 1000}),
        ("log_decision", {"symbol": "ABC", "action": "add", "reason": "testing"}),
        ("decision_review", {}),
        ("log_decision", {"symbol": "ABC", "action": "punt", "reason": "x"}),
    ])
    results = out["results"]
    assert results[0].is_error and "not a tradebook" in results[0].content[0].text
    assert [r.is_error for r in results[1:8]] == [False] * 7, [r.content[0].text for r in results]
    assert json.loads(results[1].content[0].text)["new"] == 1
    assert json.loads(results[2].content[0].text)["available"] is True
    assert len(json.loads(results[7].content[0].text)["decisions"]) == 1
    assert results[8].is_error and "action must be one of" in results[8].content[0].text


def test_web_route_returns_everything_and_writes_nothing(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from learntrade.api.app import create_app
    from learntrade.core import config as cfgmod

    _setup(tmp_path)
    monkeypatch.setenv("LEARNTRADE_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(cfgmod, "_config", None)
    res = TestClient(create_app()).get("/api/app/portfolio/manage")
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["ready"] and body["performance"]["available"] and body["checks"]["items"]
    assert not (tmp_path / "portfolio" / "alerts_seen.json").exists()
