"""Buy/sell zones, their historical test, the calls built on them, and outside opinions."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import numpy as np
import polars as pl
import pytest

from learntrade.data.analyst import (
    parse_broker_call, parse_consensus, summarise_calls,
)
from learntrade.quant.signals import build_signals, group_by_call
from learntrade.quant.zone_backtest import _rule_stats, track_record
from learntrade.quant.zones import clean_bars, state_arrays, zone_arrays, zones_now

UTC = timezone.utc


def _bars(closes, spread=0.01):
    start = datetime(2023, 1, 2, tzinfo=UTC)
    c = np.asarray(closes, dtype=float)
    return pl.DataFrame({
        "event_time": [start + timedelta(days=i) for i in range(len(c))],
        "close": c, "high": c * (1 + spread), "low": c * (1 - spread),
    })


def _uptrend(n=400, seed=0):
    rng = np.random.default_rng(seed)
    return 100 * np.exp(np.cumsum(0.0008 + rng.normal(0, 0.01, n)))


# ── zones ──────────────────────────────────────────────────────────────────────────────

def test_zones_have_a_sensible_order_and_use_only_past_data():
    px = _uptrend()
    z = zones_now(_bars(px))
    assert z and set(z["horizons"]) == {"short", "swing", "long"}
    for h in z["horizons"].values():
        assert h["stop"] < h["buy"][0] <= h["buy"][1] < h["sell"][1]
        assert h["buy"][1] <= h["sell"][0] + 1e-9 or h["state"] != "none"
    assert z["trend"] == "up" and z["atr_pct"] > 0
    # Levels at an earlier date must not change when later bars are added (no look-ahead).
    short = zone_arrays(_bars(px[:300]))
    longer = zone_arrays(_bars(px))
    for k in ("short_buy_lo", "swing_sell_hi", "atr", "long_buy_hi"):
        assert short[k][299] == pytest.approx(longer[k][299], nan_ok=True)


def test_zone_states_follow_the_price():
    px = _uptrend()
    z = zone_arrays(_bars(px))
    st = state_arrays(z, "short")
    assert st[-1] in ("in_buy_zone", "between", "in_sell_zone")
    crash = px.copy()
    crash[-1] = crash[-2] * 0.80                                   # a one-day collapse
    after = state_arrays(zone_arrays(_bars(crash)), "swing")[-1]
    assert after in ("buy_zone_downtrend", "below_buy_zone", "below_stop")   # never a plain "buy" after a crash


def test_unfinished_last_bar_and_short_history_are_handled():
    df = _bars(_uptrend(300))
    df = pl.concat([df, pl.DataFrame({"event_time": [datetime(2030, 1, 1, tzinfo=UTC)],
                                      "close": [None], "high": [None], "low": [None]},
                                     schema=df.schema)])
    assert clean_bars(df).height == 300 and zones_now(df)["price"] > 0
    assert zones_now(_bars(_uptrend(40))) is None                    # too little history


def test_fund_nav_series_without_a_daily_range_still_get_zones():
    z = zones_now(_bars(_uptrend(300), spread=0.0))                  # high == low == close
    assert z and z["atr_pct"] > 0


# ── the historical test of the rules ───────────────────────────────────────────────────────

def _cases(edge: float, n_dates=300, n_stocks=20, seed=1):
    rng = np.random.default_rng(seed)
    rows = []
    start = datetime(2022, 1, 3, tzinfo=UTC)
    for d in range(n_dates):
        day = start + timedelta(days=d)
        common = rng.normal(0, 0.01)
        for s in range(n_stocks):
            in_zone = (s % 4 == 0)
            rows.append({"date": day, "instrument_id": f"X:{s}",
                         "short_state": "in_buy_zone" if in_zone else "between",
                         "short_ret": common + rng.normal(0, 0.03) + (edge if in_zone else 0.0)})
    return pl.DataFrame(rows)


def test_a_rule_with_a_real_edge_is_marked_supported_and_noise_is_not():
    good = _rule_stats(_cases(0.02), "short", "in_buy_zone", "buy")
    assert good["evidence"] == "supported" and good["edge"] > 0.01 and good["hit_rate"] > good["baseline"]
    noise = _rule_stats(_cases(0.0), "short", "in_buy_zone", "buy")
    assert noise["evidence"] == "none"
    # Selling rules are judged the other way round: a stock that FELL after the sell signal is a hit.
    sell = _cases(0.0).with_columns(
        pl.when(pl.col("short_state") == "in_buy_zone").then(pl.col("short_ret") - 0.02)
        .otherwise(pl.col("short_ret")).alias("short_ret"))
    assert _rule_stats(sell, "short", "in_buy_zone", "sell")["evidence"] == "supported"
    assert _rule_stats(_cases(0.0).head(30), "short", "in_buy_zone", "buy")["evidence"] == "none"


def test_track_record_summary_is_plain_english():
    stats = {"data_from": "2023-01-01", "data_through": "2026-11-01", "rules": {"swing": {"in_buy_zone": {
        "cases": 1200, "hit_rate": 0.54, "baseline": 0.5, "edge": 0.01, "t": 2.5, "evidence": "supported",
        "side": "buy", "text": "Price in the buy zone"}}}}
    r = track_record(stats, "swing", "in_buy_zone")
    assert "54% beat the market over 30 trading days, against 50%" in r["summary"]
    assert r["verdict"] == "Held up in testing" and track_record(stats, "long", "in_buy_zone") is None


# ── the calls ───────────────────────────────────────────────────────────────────────────────

def _zones(state="in_buy_zone", trend="up", price=100.0):
    hz = {"label": "Swing (about 6 weeks)", "days": 30, "buy": [95.0, 101.0], "sell": [120.0, 125.0],
          "stop": 90.0, "state": state, "state_text": state.replace("_", " ").capitalize(), "basis": []}
    return {"price": price, "trend": trend, "horizons": {"short": dict(hz, label="Short term (about 2 weeks)"),
            "swing": dict(hz), "long": dict(hz, label="Long term (about 6 months)")}}


def _stats(evidence="none"):
    rule = {"cases": 900, "hit_rate": 0.5, "baseline": 0.5, "edge": 0.0, "t": 0.1, "evidence": evidence,
            "halves_agree": False, "side": "buy", "text": "x"}
    return {"data_from": "2023-01-01", "data_through": "2026-11-01", "rules": {
        h: {s: dict(rule, side="sell" if "sell" in s or "stop" in s else "buy")
            for s in ("in_buy_zone", "in_sell_zone", "above_sell_zone", "below_stop")}
        for h in ("short", "swing", "long")}}


CALLS = {"Buy", "Add", "Trim", "Sell"}


@pytest.mark.parametrize("evidence", ["none", "weak", None])
@pytest.mark.parametrize("held", [None, {"weight": 0.05, "pnl_pct": -0.3}])
def test_an_unproven_rule_never_gives_a_call(evidence, held):
    stats = _stats(evidence) if evidence else None                 # None: the rules were never tested
    seen = set()
    for state in ("in_buy_zone", "buy_zone_downtrend", "between", "in_sell_zone", "above_sell_zone",
                  "below_buy_zone", "below_stop"):
        s = build_signals(_zones(state), None, stats, held)
        for c in [s["overall"], *s["horizons"].values()]:
            assert c["action"] is None
            assert c["position"] and not set(c["position"].split()) & (CALLS | {"Hold", "Review", "Avoid"})
        seen.add(s["overall"]["position"])
    assert {"Near the top of its range", "Near the bottom of its range", "Mid-range"} <= seen
    s = build_signals(_zones("in_buy_zone"), None, stats, held)
    assert s["overall"]["action_withheld"] and s["horizons"]["swing"]["action_withheld"]
    assert not build_signals(_zones("between"), None, stats, held)["overall"]["action_withheld"]


def test_one_proven_rule_gives_a_call_only_for_its_own_time_frame():
    stats = _stats("none")
    stats["rules"]["swing"]["in_sell_zone"]["evidence"] = "supported"
    s = build_signals(_zones("in_sell_zone"), None, stats, {"weight": 0.05, "pnl_pct": 0.3})
    assert [s["horizons"][h]["action"] for h in ("short", "swing", "long")] == [None, "Trim", None]
    assert s["overall"]["action"] == "Trim" and s["overall"]["reason"].startswith("Swing: ")
    assert s["overall"]["position"] == "Near the top of its range"


def test_holdings_are_grouped_with_calls_first_then_top_to_bottom():
    pos = lambda p, a=None: {"action": a, "position": p}
    g = group_by_call([("A", pos("Near the bottom of its range")), ("B", pos("Mid-range")),
                       ("C", pos("Mid-range", "Trim")), ("D", pos("Above its usual range")),
                       ("E", pos("Mid-range"))])
    assert list(g.items()) == [("Trim", ["C"]), ("Above its usual range", ["D"]),
                               ("Mid-range", ["B", "E"]), ("Near the bottom of its range", ["A"])]


def test_proven_actions_follow_zone_and_ownership():
    proven = _stats("supported")
    buy = build_signals(_zones("in_buy_zone"), None, proven)
    assert buy["overall"]["action"] == "Buy" and not buy["held"]
    add = build_signals(_zones("in_buy_zone"), None, proven, {"weight": 0.05, "pnl_pct": 0.1})
    assert add["horizons"]["swing"]["action"] == "Add"
    trim = build_signals(_zones("in_sell_zone"), None, proven, {"weight": 0.05, "pnl_pct": 0.3})
    assert trim["overall"]["action"] == "Trim"
    sell = build_signals(_zones("below_stop"), None, proven, {"weight": 0.05, "pnl_pct": -0.3})
    assert sell["overall"]["action"] == "Sell"
    wait = build_signals(_zones("between"), None, proven)
    assert wait["overall"]["action"] is None and wait["overall"]["position"] == "Mid-range"
    hold = build_signals(_zones("between"), None, proven, {"weight": 0.05, "pnl_pct": 0.0})
    assert hold["overall"]["action"] is None and hold["overall"]["position"] == "Mid-range"


def test_trend_quality_and_overweight_block_even_a_proven_buy():
    proven = _stats("supported")
    down = build_signals(_zones("in_buy_zone", trend="down"), None, proven)
    assert down["horizons"]["swing"]["action"] is None
    assert any("trend is down" in r for r in down["horizons"]["swing"]["reasons"])
    assert down["horizons"]["long"]["action"] == "Buy"               # trend filter is for short/swing
    junk = build_signals(_zones("in_buy_zone"), {"factors": {"quality": {"percentile": 10},
                         "value": {"percentile": 90}}}, proven)
    assert junk["horizons"]["long"]["action"] is None
    big = build_signals(_zones("in_buy_zone"), None, proven, {"weight": 0.30, "pnl_pct": 0.0})
    assert big["horizons"]["swing"]["action"] is None
    assert any("30% of your portfolio" in r for r in big["horizons"]["swing"]["reasons"])


def test_confidence_comes_from_the_rules_track_record_and_analysts_never_change_the_call():
    none = build_signals(_zones("in_buy_zone"), None, _stats("none"))
    c = none["horizons"]["swing"]["confidence"]
    assert c["level"] == "none" and "ordinary day" in c["summary"]
    ok = build_signals(_zones("in_buy_zone"), None, _stats("supported"))
    assert ok["horizons"]["swing"]["confidence"]["level"] == "supported"
    cons = {"analysts": 20, "buy": 3, "hold": 10, "sell": 7, "target_mean": 90.0, "upside": -0.1}
    withc = build_signals(_zones("in_buy_zone"), None, _stats("supported"), consensus=cons)
    assert withc["horizons"]["swing"]["action"] == "Buy"            # unchanged
    text = " ".join(withc["horizons"]["swing"]["reasons"])
    assert "3 of 20 rate it buy" in text and "Most analysts are not positive" in text
    assert build_signals(None, None, None) is None


# ── outside opinions ────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("title,broker,rating,target", [
    ("Motilal Oswal maintains Buy on Kaynes, target price Rs 7,000", "Motilal Oswal", "buy", 7000.0),
    ("Jefferies downgrades TCS to Hold, cuts target to ₹3,900", "Jefferies", "hold", 3900.0),
    ("CLSA initiates coverage on Waaree with outperform rating, TP Rs 3,200", "CLSA", "buy", 3200.0),
    ("Goldman Sachs reiterates Sell on Paytm; PT $12.50", "Goldman Sachs", "sell", 12.5),
    ("Nomura raises target for Infosys to Rs 1,950", "Nomura", None, 1950.0),
])
def test_broker_calls_are_pulled_from_headlines(title, broker, rating, target):
    c = parse_broker_call(title)
    assert c and c["broker"] == broker and c["rating"] == rating and c["target"] == target


@pytest.mark.parametrize("title", [
    "TCS shares rise 2% as markets rally", "Sensex ends higher; address the budget gap",
    "Brokerages bullish on IT stocks", "",
])
def test_ordinary_headlines_are_not_calls(title):
    assert parse_broker_call(title) is None


def test_call_summary_uses_each_brokers_latest_call():
    calls = [{"broker": "Jefferies", "rating": "hold", "target": 3900.0},
             {"broker": "Jefferies", "rating": "buy", "target": 3000.0},
             {"broker": "CLSA", "rating": "buy", "target": 4100.0}]
    s = summarise_calls(calls, 3500.0)
    assert (s["brokers"], s["buy"], s["hold"]) == (2, 1, 1)
    assert s["mean_target"] == pytest.approx(4000.0) and s["upside"] == pytest.approx(4000 / 3500 - 1, abs=1e-3)


def test_consensus_is_read_from_the_page_and_a_changed_page_gives_nothing():
    body = {"quoteSummary": {"result": [{
        "financialData": {"currentPrice": {"raw": 100.0}, "targetMeanPrice": {"raw": 112.0},
                          "targetLowPrice": {"raw": 80.0}, "targetHighPrice": {"raw": 140.0},
                          "numberOfAnalystOpinions": {"raw": 30}, "recommendationKey": "buy"},
        "recommendationTrend": {"trend": [{"strongBuy": 8, "buy": 10, "hold": 9, "sell": 2, "strongSell": 1}]}}]}}
    page = '<html><script type="application/json" data-x>' + json.dumps({"body": json.dumps(body)}) + "</script></html>"
    c = parse_consensus(page)
    assert (c["analysts"], c["buy"], c["hold"], c["sell"]) == (30, 18, 9, 3)
    assert c["upside"] == pytest.approx(0.12) and c["target_high"] == 140.0
    assert parse_consensus("<html>nothing here</html>") is None


# ── through the web API ───────────────────────────────────────────────────────────────────────

def test_stock_and_portfolio_routes_carry_zones_and_calls(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from learntrade.api.app import create_app
    from learntrade.api.routes import workspace as w
    from learntrade.core import config as cfgmod
    from learntrade.data.store.pit import PITStore
    from learntrade.portfolio.book import save_holdings
    from learntrade.portfolio.resolve import Holding
    from learntrade.setup.demo import generate_demo_data

    monkeypatch.setenv("LEARNTRADE_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(cfgmod, "_config", None)
    monkeypatch.setattr("learntrade.data.analyst.fetch_consensus", lambda *a, **k: None)
    with PITStore(tmp_path) as store:
        generate_demo_data(store, mic="XNYS", n_days=700, seed=5)
        save_holdings(tmp_path, [
            Holding(name="Demo A", quantity=10, avg_price=100, id="XNYS:SYM00", kind="stock",
                    asset_class="Indian stocks"),
            Holding(name="Demo B", quantity=10, avg_price=100, id="XNYS:SYM01", kind="stock",
                    asset_class="Indian stocks"),
            Holding(name="Not found Ltd", quantity=5, avg_price=10, file_price=12,    # unresolved
                    note="not found")], "test")
    c = TestClient(create_app())
    d = c.get("/api/app/stock/XNYS:SYM02").json()
    assert d["zones"]["horizons"]["swing"]["buy"][0] < d["zones"]["price"] * 1.5
    assert d["signals"]["overall"]["action"] is None                              # rules not tested here
    assert d["signals"]["overall"]["position"]
    assert d["analysts"]["consensus"] is None and d["analysts"]["calls"] == []
    held = c.get("/api/app/stock/XNYS:SYM00").json()
    assert held["signals"]["held"] is True
    assert held["signals"]["overall"]["action"] is None and held["signals"]["overall"]["position"]
    p = c.get("/api/app/portfolio").json()
    priced = [r for r in p["holdings"] if r["id"]]
    assert p["ready"] and len(p["holdings"]) == 3 and all(r["signals"] for r in priced)
    assert [r for r in p["holdings"] if not r["id"]][0]["signals"] is None       # no price history, no call
    assert sum(len(v) for v in p["trade"]["summary"].values()) == 2
    assert p["trade"].get("error") is None, p["trade"].get("error")
    monkeypatch.setattr(cfgmod, "_config", None)


def test_only_headlines_about_the_company_count_and_repeats_merge():
    from learntrade.data.analyst import is_about
    name = "Larsen & Toubro Limited"
    assert is_about("Buy Larsen and Toubro; target of Rs 4700: Motilal Oswal", "LT", name)
    assert is_about("LT shares: Motilal Oswal buy, target Rs 4,700", "LT", name)
    assert not is_about("3 'Buy' stock recommendations by Motilal Oswal with 14% to 43% upside", "LT", name)
    assert not is_about("Petrobras (NYSE:PBR) Stock Rating Cut to Neutral at JPMorgan", "TCS", "Tata Consultancy Services Limited")
    assert is_about("Kaynes Technology gets Buy from Jefferies", "KAYNES", "Kaynes Technology India Limited")


def test_broker_calls_come_from_stored_headlines_with_dates_and_links(tmp_path):
    from learntrade.data.analyst import broker_calls
    from learntrade.data.corpus.store import CorpusStore
    corpus = CorpusStore(tmp_path / "corpus.duckdb")
    base = datetime.now(tz=UTC) - timedelta(days=3)
    for i, (title, url) in enumerate([
        ("Buy Kaynes Technology; target of Rs 7000: Motilal Oswal - Moneycontrol", "https://x/1"),
        ("Buy Kaynes Technology; target of Rs 7000: Motilal Oswal - Moneycontrol", "https://x/2"),   # repeat
        ("Jefferies cuts Kaynes Technology target to Rs 6,200", "https://x/3"),
        ("Markets rally as banks lead", "https://x/4"),
        ("Motilal Oswal picks 3 stocks to buy this week", "https://x/5"),
    ]):
        corpus.ingest_document(text=f"{title}\n{url}", instrument_ids=["XNSE:KAYNES"],
                               available_at=(base + timedelta(hours=i)).replace(tzinfo=None),
                               source_id="gnews", doc_type="news", title=title,
                               metadata={"url": url}, pit_level="partial")
    calls = broker_calls(corpus, "XNSE:KAYNES", datetime.now(tz=UTC), name="Kaynes Technology India Limited")
    corpus.close()
    assert [c["broker"] for c in calls] == ["Jefferies", "Motilal Oswal"]       # newest first, merged, on-topic
    assert calls[0]["target"] == 6200.0 and calls[1]["rating"] == "buy" and calls[1]["url"].startswith("https://x/")
