"""Before and after a trade: size and overlap, the price of waiting, past habits, reasons for
owning, and what is behind a price move. Prices are made up so every answer is known."""

from __future__ import annotations

import random
from datetime import UTC, datetime, timedelta

import pytest

from learntrade.core.types import InstrumentId, Observation
from learntrade.data.store.pit import PITStore
from learntrade.portfolio import moves, thesis
from learntrade.portfolio.advisor import checks
from learntrade.portfolio.book import merge_trades, save_holdings
from learntrade.portfolio.ghost import ghost
from learntrade.portfolio.resolve import Holding
from learntrade.portfolio.state import attach, load_state, rupees
from learntrade.portfolio.tradecheck import check_buy, check_sell, price_of_waiting, room_to_add

NOW = datetime.now(tz=UTC)
TODAY = NOW.date()
OPEN = NOW.replace(hour=4, minute=0, second=0, microsecond=0)


def bars(iid: str, prices: list[float], volume: int = 1000, end: int = 1) -> list[Observation]:
    """Daily bars ending ``end`` days ago (every calendar day, so day counts are exact)."""
    n = len(prices)
    return [Observation(
        instrument_id=InstrumentId(iid), source_id="test", kind="bar",
        event_time=(t := OPEN - timedelta(days=n - 1 - i + end)), available_at=t + timedelta(hours=7),
        payload={"open": p, "high": p, "low": p, "close": p, "adj_close": p, "volume": volume})
        for i, p in enumerate(prices)]


def quarter(iid: str, days_ago: int, revenue: float, income: float) -> Observation:
    end = NOW - timedelta(days=days_ago)
    return Observation(instrument_id=InstrumentId(iid), source_id="test", kind="fundamental",
                       event_time=end, available_at=end + timedelta(days=20),
                       payload={"revenue": revenue, "net_income": income},
                       source_version="quarterly")


def trade(symbol: str, days_ago: int, side: str, quantity: float, price: float) -> dict:
    day = (TODAY - timedelta(days=days_ago)).isoformat()
    return {"trade_id": f"{symbol}{days_ago}{side}", "order_id": "", "date": day, "time": day,
            "exchange": "NSE", "symbol": symbol, "isin": "", "segment": "EQ", "side": side,
            "quantity": quantity, "price": price, "source": "tradebook"}


def stock(symbol: str, quantity: float, cost: float, sector: str = "Technology", **kw) -> Holding:
    return Holding(f"{symbol} Limited", quantity, cost, id=f"XNSE:{symbol}",
                   kind=kw.pop("kind", "stock"),
                   asset_class=kw.pop("asset_class", "Indian stocks"), sector=sector, **kw)


@pytest.fixture
def world(tmp_path):
    """``world(series, holdings, trades, extra)`` -> (store, data_dir, state)."""
    opened = []

    def make(series, holdings, trades=(), extra=()):
        store = PITStore(tmp_path)
        opened.append(store)
        store.ingest([o for iid, prices in series.items() for o in bars(iid, prices)] + list(extra))
        save_holdings(tmp_path, holdings, "test")
        if trades:
            merge_trades(tmp_path, list(trades))
        return store, tmp_path, load_state(store, tmp_path, offline=True)

    yield make
    for store in opened:
        store.close()


FLAT = [100.0] * 420


# ── The price of waiting ─────────────────────────────────────────────────────

def test_waiting_saves_the_short_term_tax_and_the_break_even_is_exact(world):
    _, _, state = world({"XNSE:NIFTY50": FLAT, "XNSE:AAA": [100.0] * 100 + [200.0] * 320},
                        [stock("AAA", 10, 100)], [trade("AAA", 350, "BUY", 10, 100)])
    (lot,) = price_of_waiting(state)["lots"]
    assert lot["tax_now"] == pytest.approx(1000 * 0.20 * 1.04)      # 20% plus 4% cess
    assert lot["tax_after_waiting"] == 0                            # inside the yearly exemption
    assert 14 <= lot["days_to_wait"] <= 17
    # Selling later at the break-even price leaves the same money as selling today.
    assert 10 * lot["break_even_price"] == pytest.approx(10 * 200 - lot["tax_now"], abs=0.1)


def test_nothing_is_saved_on_a_loss_or_on_shares_already_long_term(world):
    _, _, state = world({"XNSE:NIFTY50": FLAT, "XNSE:AAA": FLAT, "XNSE:BBB": FLAT},
                        [stock("AAA", 5, 150), stock("BBB", 5, 50)],
                        [trade("AAA", 300, "BUY", 5, 150), trade("BBB", 400, "BUY", 5, 50)])
    assert price_of_waiting(state)["lots"] == []


def test_without_trades_waiting_asks_for_the_tradebook(world):
    _, _, state = world({"XNSE:AAA": FLAT}, [stock("AAA", 5, 50)])
    out = price_of_waiting(state)
    assert not out["available"] and "tradebook" in out["notes"][0]


# ── Selling ──────────────────────────────────────────────────────────────────

def test_a_sale_only_mentions_waiting_for_shares_it_would_use(world):
    """Oldest shares go first, so newer ones have no bearing on a small sale."""
    store, data, state = world(
        {"XNSE:NIFTY50": FLAT, "XNSE:AAA": [100.0] * 100 + [200.0] * 320}, [stock("AAA", 15, 100)],
        [trade("AAA", 400, "BUY", 5, 100), trade("AAA", 350, "BUY", 10, 100)])
    small, bigger = (check_sell(store, data, state, "AAA", n) for n in (5, 8))
    assert small["waiting"] == [] and small["estimated_tax"] == 0
    assert "long term" not in " ".join(small["facts"])
    assert bigger["waiting"][0]["quantity"] == 3
    assert bigger["estimated_tax"] == pytest.approx(3 * 100 * 0.20 * 1.04)


def test_a_sale_without_purchase_dates_gives_both_possible_taxes(world):
    store, data, state = world({"XNSE:AAA": [200.0] * 420}, [stock("AAA", 10, 100)])
    out = check_sell(store, data, state, "AAA")
    assert out["estimated_tax"] is None
    assert out["tax_range_without_dates"] == {"gain": 1000, "if_held_under_a_year": 208.0,
                                              "if_held_longer": 0.0}
    assert out["proceeds"] == 2000 and out["weight_after"] == 0


def test_you_cannot_check_a_sale_of_something_you_do_not_have(world):
    store, data, state = world({"XNSE:AAA": FLAT}, [stock("AAA", 10, 100)])
    with pytest.raises(ValueError, match="do not hold"):
        check_sell(store, data, state, "ZZZ")
    with pytest.raises(ValueError, match="You hold 10"):
        check_sell(store, data, state, "AAA", 11)


# ── Buying ───────────────────────────────────────────────────────────────────

def test_a_purchase_is_sized_against_the_whole_portfolio(world):
    store, data, state = world({"XNSE:AAA": FLAT, "XNSE:BBB": FLAT},
                               [stock("AAA", 90, 100), stock("BBB", 10, 100, "Energy")])
    out = check_buy(store, data, state, "BBB", 1050)
    assert out["quantity"] == 10 and out["amount"] == 1000              # whole shares only
    assert out["weight_after"] == pytest.approx(2000 / 11000, abs=1e-4)
    assert out["if_it_moves_20_percent"]["rupees"] == 400
    limits = {x["limit"]: x for x in out["limits"]}
    assert limits["one stock"]["over"] and not limits["Energy among your stocks"]["over"]


def test_limits_are_called_yours_only_when_you_set_them(world):
    store, data, state = world({"XNSE:AAA": FLAT, "XNSE:BBB": FLAT},
                               [stock("AAA", 50, 100), stock("BBB", 50, 100, "Energy")])
    said = " ".join(check_buy(store, data, state, "AAA", 1000)["facts"]
                    + [i["message"] for i in checks(store, data, state)["items"]]
                    + [x["held_back_by"] for x in room_to_add(state)["stocks"]])
    assert "built-in" in said and "your own limit" not in said and "your limit" not in said
    (data / "portfolio" / "policy.toml").write_text("[limits]\nmax_stock = 0.2\n")
    state = load_state(store, data, offline=True)
    out = check_buy(store, data, state, "AAA", 1000)
    assert out["limits_set_by_user"] and "your own limit" in " ".join(out["facts"])


def test_overlap_tells_a_copy_of_the_fund_from_something_independent(world):
    rng = random.Random(1)

    def walk(steps):
        p, out = 100.0, []
        for s in steps:
            p *= 1 + s
            out.append(p)
        return out

    market = [rng.gauss(0, 0.01) for _ in range(420)]
    series = {"XNSE:FUND": walk(market), "XNSE:COPY": walk([m + rng.gauss(0, 0.001) for m in market]),
              "XNSE:OTHER": walk([rng.gauss(0, 0.01) for _ in market])}
    store, data, state = world(series, [
        Holding("Index Fund", 100, 100, id="XNSE:FUND", kind="fund", asset_class="Equity funds")])
    shared = {s: check_buy(store, data, state, s, 5000)["overlap"]["with_your_equity_funds"]
              ["shared_movement"] for s in ("COPY", "OTHER")}
    assert shared["COPY"] > 0.95 and shared["OTHER"] < 0.1


def test_a_stock_without_prices_is_not_downloaded_unasked(world):
    store, data, state = world({"XNSE:AAA": FLAT}, [stock("AAA", 10, 100)])
    with pytest.raises(ValueError, match="No prices are stored"):
        attach(store, data, state, "ZZZ")


def test_room_to_add_is_exact(world):
    _, _, state = world({"XNSE:AAA": FLAT, "XNSE:GOLD": FLAT}, [
        stock("AAA", 10, 100, None), stock("GOLD", 90, 100, None, kind="etf", asset_class="Gold")])
    (row,) = room_to_add(state)["stocks"]
    # 10% now, limit 15%: (1000 + x) / (10000 + x) = 0.15
    assert row["room"] == round(500 / 0.85)


# ── The you who did nothing ──────────────────────────────────────────────────

def test_ghost_prices_each_habit(world):
    n = 420
    win, lose = [100.0] * n, [100.0] * n
    for i in range(n):
        ago = n - i                         # bars end yesterday
        win[i] = 100 if ago > 200 else 150 if ago > 100 else 300
        lose[i] = 100 if ago > 200 else 50 if ago > 100 else 25
    _, _, state = world({"XNSE:NIFTY50": FLAT, "XNSE:WIN": win, "XNSE:LOSE": lose},
                        [stock("WIN", 5, 100), stock("LOSE", 5, 100)],
                        [trade("WIN", 300, "BUY", 10, 100), trade("LOSE", 300, "BUY", 10, 100),
                         trade("WIN", 150, "SELL", 5, 150), trade("LOSE", 150, "SELL", 5, 50)])
    habits = {h["habit"]: h for h in ghost(state)["habits"]}
    # Sold 5 at 150, worth 300 now; the index was flat, so selling cost 750.
    assert habits["winners"]["effect"] == pytest.approx(-750)
    assert habits["losers"]["effect"] == pytest.approx(5 * 50 - 5 * 25)
    assert habits["winners"]["few"] and "cost you ₹750" in habits["winners"]["sentence"]


def test_ghost_without_trades_says_what_it_needs(world):
    _, _, state = world({"XNSE:AAA": FLAT}, [stock("AAA", 10, 100)])
    out = ghost(state)
    assert not out["available"] and "tradebook" in out["reason"]


# ── Why you own it ───────────────────────────────────────────────────────────

def test_a_reason_breaks_on_the_company_not_the_price(world):
    results = [quarter("XNSE:AAA", 430, 100, 10), quarter("XNSE:AAA", 65, 106, 12)]
    store, data, state = world({"XNSE:NIFTY50": FLAT, "XNSE:AAA": [100.0] * 400 + [150.0] * 20},
                               [stock("AAA", 10, 100)], extra=results)
    saved = thesis.add(store, data, state, "AAA", "Growing fast",
                       [{"metric": "sales_growth", "op": "below", "value": 8},
                        {"metric": "profit_growth", "op": "below", "value": 15}], "Founder leaves")
    assert [c["state"] for c in saved["conditions"]] == ["broken", "ok"]
    found = [i for i in checks(store, data, state)["items"] if i["rule"] == "thesis_sales_growth"]
    assert len(found) == 1 and found[0]["level"] == "act" and "6%" in found[0]["message"]
    assert "That reason has broken" in " ".join(check_sell(store, data, state, "AAA")["facts"])
    thesis.close(data, state, saved["id"], "No longer growing")
    assert thesis.review(store, data, state)["theses"] == [] and len(thesis.load(data)) == 1


def test_a_reason_without_figures_is_not_called_broken(world):
    store, data, state = world({"XNSE:AAA": FLAT}, [stock("AAA", 10, 100)])
    saved = thesis.add(store, data, state, "AAA", "Cheap", [{"metric": "pe", "op": "above", "value": 30}])
    assert saved["status"] == "not measurable yet"
    with pytest.raises(ValueError, match="cannot be measured"):
        thesis.add(store, data, state, "AAA", "x", [{"metric": "vibes", "op": "above", "value": 1}])


# ── Why it moved ─────────────────────────────────────────────────────────────

def test_a_move_is_split_into_the_market_and_the_stock(world):
    rng = random.Random(3)
    index, twin, odd = [100.0], [100.0], [100.0]
    for i in range(419):
        m = rng.gauss(0.0003, 0.01)
        index.append(index[-1] * (1 + m))
        twin.append(twin[-1] * (1 + m + rng.gauss(0, 0.002)))
        odd.append(odd[-1] * (1 + m + rng.gauss(0, 0.002) - (0.15 if i == 409 else 0)))
    store, data, state = world({"XNSE:NIFTY50": index, "XNSE:TWIN": twin, "XNSE:ODD": odd},
                               [stock("TWIN", 10, 100), stock("ODD", 10, 100)])
    same, fell = (moves.explain_move(store, data, state, s) for s in ("TWIN", "ODD"))
    assert same["market"]["size"] == "within its normal wobble"
    assert fell["market"]["size"] == "unusual for it"
    assert fell["market"]["its_own_part"] == pytest.approx(-0.15, abs=0.04)
    assert fell["biggest_days"][0]["its_own_part"] == pytest.approx(-0.15, abs=0.01)
    assert any("No headlines" in n for n in fell["notes"])


def test_an_old_index_is_not_used_to_explain_recent_weeks(world):
    store, data, state = world({"XNSE:AAA": FLAT}, [stock("AAA", 10, 100)],
                               extra=bars("XNSE:NIFTY50", FLAT, end=40))
    out = moves.explain_move(store, data, state, "AAA")
    assert out["market"] is None and any("Nifty prices are missing or old" in n for n in out["notes"])


def test_headlines_about_a_namesake_or_a_quote_page_are_dropped():
    name = "Titan Company Limited"
    assert moves._other_company("TITAN MINERALS LTD (TTTNF) raises cash", name)
    assert not moves._other_company("Titan Company Limited wins order", name)
    assert not moves._other_company("Titan jumps 5% as sales grow", name)
    assert moves._NOT_NEWS.search("Titan Share Price Today - Live")


def test_rupees_use_indian_grouping():
    assert [rupees(v) for v in (0, 999, 1000, 123456, -12345678)] == [
        "₹0", "₹999", "₹1,000", "₹1,23,456", "-₹1,23,45,678"]
