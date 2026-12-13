"""Kite sync: Kite-shaped data -> holdings, snapshots, trade ledger, and the MCP tool."""

from __future__ import annotations

import json

import pytest

from learntrade.portfolio.book import (
    holding_changes,
    list_snapshots,
    load_holdings,
    load_trades,
    merge_trades,
    save_holdings,
    sync_kite,
)
from learntrade.portfolio.kite import (
    holdings_to_raw,
    kite_rows,
    normalise_trades,
    positions_summary,
)
from learntrade.portfolio.resolve import Holding

KITE_HOLDINGS = [
    {"tradingsymbol": "HDFCBANK", "exchange": "NSE", "isin": "INE040A01034", "quantity": 15,
     "t1_quantity": 5, "used_quantity": 0, "average_price": 1500.5, "last_price": 1700.0,
     "close_price": 1690.0, "discrepancy": False},
    {"tradingsymbol": "GOLDBEES", "exchange": "NSE", "isin": "INF204KB17I5", "quantity": 300,
     "t1_quantity": 0, "average_price": 62.0, "last_price": 75.1},
    {"tradingsymbol": "NEWCO", "exchange": "BSE", "isin": "INE999Z01011", "quantity": 10,
     "t1_quantity": 0, "used_quantity": 4, "average_price": 100, "last_price": 0,
     "close_price": 110, "discrepancy": True},
    {"tradingsymbol": "SOLDOUT", "exchange": "NSE", "isin": "INE111A01011", "quantity": 0,
     "t1_quantity": 0, "average_price": 10, "last_price": 12},
]
KITE_MF = [
    {"folio": "123", "fund": "PARAG PARIKH FLEXI CAP FUND - DIRECT PLAN",
     "tradingsymbol": "INF879O01027",
     "quantity": 100.5, "average_price": 60.0, "last_price": 95.4, "last_price_date": "2026-12-12"},
]
KITE_TRADES = [
    {"trade_id": "10000001", "order_id": "2501", "exchange": "NSE", "tradingsymbol": "HDFCBANK",
     "transaction_type": "BUY", "quantity": 5, "average_price": 1695.0, "product": "CNC",
     "fill_timestamp": "2026-12-12 10:01:02"},
    {"trade_id": "10000002", "order_id": "2502", "exchange": "NSE", "tradingsymbol": "ITC",
     "transaction_type": "SELL", "quantity": 22, "average_price": 410.0, "product": "CNC",
     "fill_timestamp": "2026-12-12 11:00:00"},
    {"trade_id": "", "transaction_type": "BUY", "quantity": 1, "average_price": 1},
]
KITE_POSITIONS = {"net": [
    {"tradingsymbol": "TCS", "exchange": "NSE", "product": "MIS", "quantity": 2,
     "average_price": 4000,
     "last_price": 4010, "pnl": 20},
    {"tradingsymbol": "INFY", "exchange": "NSE", "product": "MIS", "quantity": 0, "pnl": -5},
], "day": []}

AMFI_TEXT = """Scheme Code;ISIN Div Payout/ ISIN Growth;ISIN Div Reinvestment;Scheme Name;Plan;Option;Net Asset Value;Date

Open Ended Schemes(Equity Scheme - Flexi Cap Fund)

122639;INF879O01027;-;Parag Parikh Flexi Cap Fund;Direct Plan;Growth;95.4585;20-Nov-2026

Open Ended Schemes(Equity Scheme - Small Cap Fund)

120828;INF966L01689;-;Quant Small Cap Fund;Direct Plan;Growth;250.0;20-Nov-2026

Open Ended Schemes(Other Scheme - Gold ETF)

140088;INF204KB17I5;-;Nippon India ETF Gold BeES;-;-;75.10;20-Nov-2026
"""
LOOKUPS = {
    "INE040A01034": [{"symbol": "HDFCBANK.NS", "exchange": "NSI", "quoteType": "EQUITY",
                      "sector": "Financial Services", "longname": "HDFC Bank Limited"}],
    "INF204KB17I5": [{"symbol": "GOLDBEES.NS", "exchange": "NSI", "quoteType": "EQUITY",
                      "longname": "Nippon India ETF Gold BeES"}],
    # NEWCO is unknown to the lookup (cached as "nothing found", so no test touches the network).
    "INE999Z01011": [], "PROBE:NEWCO.NS": [], "PROBE:NEWCO.BO": [],
}


def _cache(data_dir):
    c = data_dir / "portfolio" / "cache"
    c.mkdir(parents=True, exist_ok=True)
    (c / "amfi_navall.txt").write_text(AMFI_TEXT)
    (c / "symbol_lookup.json").write_text(json.dumps(LOOKUPS))


def test_kite_rows_accepts_lists_wrappers_and_json_text():
    assert len(kite_rows(KITE_HOLDINGS)) == 4
    assert len(kite_rows({"status": "success", "data": KITE_HOLDINGS})) == 4
    assert len(kite_rows(json.dumps(KITE_HOLDINGS))) == 4
    assert kite_rows(None) == [] and kite_rows("") == []


def test_holdings_quantity_includes_t1_and_odd_rows_are_noted():
    raw, notes = holdings_to_raw(KITE_HOLDINGS, KITE_MF)
    by = {r.symbol or r.isin: r for r in raw}
    assert by["HDFCBANK"].quantity == 20                     # 15 settled + 5 bought yesterday
    assert by["HDFCBANK"].exchange == "NSE" and by["HDFCBANK"].price == 1700.0
    assert by["NEWCO"].price == 110                          # last_price 0 -> close price
    assert "SOLDOUT" not in by
    fund = by["INF879O01027"]
    assert fund.quantity == pytest.approx(100.5) and fund.name.startswith("PARAG")
    assert fund.exchange is None
    text = " ".join(notes)
    assert "NEWCO: Kite shows 4 shares used" in text and "discrepancy" in text and "SOLDOUT" in text


def test_trades_are_keyed_and_merging_twice_adds_nothing(tmp_path):
    rows, notes = normalise_trades({"data": KITE_TRADES})
    assert [t["trade_id"] for t in rows] == ["NSE:10000001", "NSE:10000002"] and len(notes) == 1
    assert rows[1]["side"] == "SELL" and rows[1]["quantity"] == 22
    assert merge_trades(tmp_path, rows) == 2
    assert merge_trades(tmp_path, rows) == 0
    assert [t["symbol"] for t in load_trades(tmp_path)] == ["HDFCBANK", "ITC"]


def test_positions_keep_open_ones_only():
    pos = positions_summary(KITE_POSITIONS)
    assert [p["tradingsymbol"] for p in pos] == ["TCS"]
    assert positions_summary({"data": KITE_POSITIONS}) == pos
    assert positions_summary(None) == []


def test_sync_resolves_keeps_file_funds_and_writes_a_snapshot(tmp_path):
    _cache(tmp_path)
    # An earlier file import: a Groww fund Kite cannot see, a stock since sold, one still held.
    save_holdings(tmp_path, [
        Holding(name="Quant Small Cap Fund Direct Plan Growth", quantity=131.1, avg_price=200,
                id="AMFI:120828", kind="fund", asset_class="Equity funds", isin="INF966L01689",
                file_price=250.0, source="groww.xlsx"),
        Holding(name="ITC Limited", quantity=22, avg_price=400, id="XNSE:ITC", kind="stock",
                asset_class="Indian stocks", file_price=410, source="holdings.csv"),
        Holding(name="HDFC Bank Limited", quantity=15, avg_price=1500.5, id="XNSE:HDFCBANK",
                kind="stock", asset_class="Indian stocks", file_price=1650, source="holdings.csv"),
    ], "groww.xlsx, holdings.csv")

    res = sync_kite(None, tmp_path, KITE_HOLDINGS, KITE_MF, KITE_POSITIONS, KITE_TRADES,
                    offline=True)

    hs, meta = load_holdings(tmp_path)
    by = {h.id: h for h in hs}
    assert set(by) == {"XNSE:HDFCBANK", "XNSE:GOLDBEES", "XBOM:NEWCO", "AMFI:122639", "AMFI:120828"}
    assert by["XNSE:HDFCBANK"].sector == "Financial Services"
    assert by["XNSE:HDFCBANK"].source == "kite"
    assert by["XNSE:GOLDBEES"].kind == "etf" and by["XNSE:GOLDBEES"].asset_class == "Gold"
    # Not found by the lookup, but the broker's exchange and symbol are enough to price it.
    assert by["XBOM:NEWCO"].kind == "stock" and "Sector unknown" in by["XBOM:NEWCO"].note
    assert by["AMFI:122639"].kind == "fund"
    assert by["AMFI:120828"].source == "groww.xlsx"           # kept: Kite cannot see Groww funds
    assert "XNSE:ITC" not in by                               # stocks come from Kite alone
    assert meta["source"] == "Kite + funds from earlier files"

    ch = res["changes"]
    assert {h["id"] for h in ch["closed"]} == {"XNSE:ITC"}
    assert {h["id"] for h in ch["new"]} == {"XNSE:GOLDBEES", "XBOM:NEWCO", "AMFI:122639"}
    assert ch["quantity_changed"] == [{"name": "HDFC Bank Limited", "id": "XNSE:HDFCBANK",
                                       "before": 15, "after": 20}]
    assert res["trades_new"] == 2 and res["open_positions"] == 1 and res["not_found"] == []
    assert [k["id"] for k in res["kept_from_files"]] == ["AMFI:120828"]

    snaps = list_snapshots(tmp_path)
    assert len(snaps) == 1                                    # same day: the later save wins
    assert snaps[0]["source"] == meta["source"] and snaps[0]["holdings"] == 5
    assert snaps[0]["value"] == pytest.approx(20 * 1700 + 300 * 75.1 + 10 * 110 + 100.5 * 95.4
                                              + 131.1 * 250)
    snap = json.loads(next((tmp_path / "portfolio" / "snapshots").glob("*.json")).read_text())
    assert snap["positions"][0]["tradingsymbol"] == "TCS" and snap["notes"]


def test_a_bse_holding_is_priced_on_nse_when_listed_there(tmp_path):
    _cache(tmp_path)
    lookups = {**LOOKUPS, "PROBE:BEL.NS": [{"symbol": "BEL.NS", "exchange": "NSI",
                                            "quoteType": "EQUITY", "longname": "Bharat Elec"}]}
    (tmp_path / "portfolio" / "cache" / "symbol_lookup.json").write_text(json.dumps(lookups))
    bel = {"tradingsymbol": "BEL", "exchange": "BSE", "isin": "INE263A01024", "quantity": 30,
           "average_price": 100, "last_price": 400}
    sync_kite(None, tmp_path, [bel], offline=True)
    assert [h.id for h in load_holdings(tmp_path)[0]] == ["XNSE:BEL"]


def test_isin_search_finding_only_bse_still_checks_nse(tmp_path):
    # Live case: Yahoo's ISIN search returned only BEL.BO although Kite said NSE.
    _cache(tmp_path)
    lookups = {**LOOKUPS,
               "INE263A01024": [{"symbol": "BEL.BO", "exchange": "BSE", "quoteType": "EQUITY",
                                 "sector": "Industrials", "longname": "Bharat Electronics Limited"}],
               "PROBE:BEL.NS": [{"symbol": "BEL.NS", "exchange": "NSI", "quoteType": "EQUITY",
                                 "sector": None, "longname": "Bharat Electronics Limited"}]}
    (tmp_path / "portfolio" / "cache" / "symbol_lookup.json").write_text(json.dumps(lookups))
    bel = {"tradingsymbol": "BEL", "exchange": "NSE", "isin": "INE263A01024", "quantity": 30,
           "average_price": 427, "last_price": 421}
    sync_kite(None, tmp_path, [bel], offline=True)
    h = load_holdings(tmp_path)[0][0]
    assert h.id == "XNSE:BEL" and h.sector == "Industrials"     # NSE id, BSE result's sector kept


def test_same_isin_under_a_new_id_is_not_new_and_closed():
    before = [Holding(name="BEL", quantity=30, avg_price=None, id="XBOM:BEL", isin="INE263A01024"),
              Holding(name="ITC", quantity=22, avg_price=None, id="XNSE:ITC", isin="INE154A01025")]
    after = [Holding(name="BEL", quantity=35, avg_price=None, id="XNSE:BEL", isin="INE263A01024"),
             Holding(name="SBI", quantity=15, avg_price=None, id="XNSE:SBIN", isin="INE062A01020")]
    ch = holding_changes(before, after)
    assert [x["id"] for x in ch["new"]] == ["XNSE:SBIN"]
    assert [x["id"] for x in ch["closed"]] == ["XNSE:ITC"]
    assert ch["quantity_changed"] == [{"name": "BEL", "id": "XNSE:BEL", "before": 30, "after": 35}]


def test_positions_from_kite_mcp_keep_the_net_view_only():
    # The hosted Kite MCP returns one paginated list with a view field on each row.
    rows = [{"tradingsymbol": "TCS", "exchange": "NSE", "product": "CNC", "quantity": 2, "view": "net"},
            {"tradingsymbol": "TCS", "exchange": "NSE", "product": "CNC", "quantity": 2, "view": "day"}]
    pos = positions_summary({"data": rows, "pagination": {"total": 2}})
    assert [p["tradingsymbol"] for p in pos] == ["TCS"]


def test_sync_can_drop_file_funds_and_rejects_empty_data(tmp_path):
    _cache(tmp_path)
    save_holdings(tmp_path, [Holding(name="Quant Small Cap", quantity=1, avg_price=1,
                                     id="AMFI:120828", kind="fund")], "old.csv")
    sync_kite(None, tmp_path, KITE_HOLDINGS[:1], keep_funds_from_files=False, offline=True)
    assert [h.id for h in load_holdings(tmp_path)[0]] == ["XNSE:HDFCBANK"]
    with pytest.raises(ValueError, match="no holdings"):
        sync_kite(None, tmp_path, [], offline=True)


def test_sync_tool_over_stdio(tmp_path):
    from tests.unit.test_mcp_server import _call_all

    _cache(tmp_path)
    out = _call_all(tmp_path, [
        ("portfolio_history", {}),
        ("sync_portfolio", {"holdings": {"data": KITE_HOLDINGS}, "mf_holdings": KITE_MF,
                            "trades": KITE_TRADES, "download_prices": False}),
        ("portfolio_history", {"recent_trades": 1}),
    ])
    empty, sync, hist = out["results"]
    assert empty.is_error and "No saved portfolio history" in empty.content[0].text
    s = json.loads(sync.content[0].text)
    assert s["from_kite"] == 4 and s["trades_new"] == 2 and "portfolio" in s["next"]
    h = json.loads(hist.content[0].text)
    assert len(h["snapshots"]) == 1 and h["trades_recorded"] == 2 and len(h["recent_trades"]) == 1
