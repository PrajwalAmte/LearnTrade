"""Market-wide model: list vs model universe, market-relative scoring, factor profiles."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np

from learntrade.data.store import PITStore
from learntrade.data.universe import save_list, save_snapshots
from learntrade.quant.profile import profile_from_metrics, profiles
from learntrade.setup.demo import generate_demo_data


def test_list_and_model_universe_are_separate_and_pull_covers_both(tmp_path):
    now = datetime.now(tz=UTC)
    with PITStore(tmp_path) as store:
        save_list(store, "XNSE", ["TCS", "KRN"], now - timedelta(days=2))
        assert [str(i) for i in store.get_model_union("XNSE", now)] == ["XNSE:TCS", "XNSE:KRN"]  # falls back
        save_snapshots(store, "XNSE", [(now - timedelta(days=1), ["TCS", "INFY", "HDFCBANK"])], "index:TEST",
                       for_model=True)
        assert [str(i) for i in store.get_universe("XNSE", now)] == ["XNSE:TCS", "XNSE:KRN"]     # list untouched
        assert {str(i) for i in store.get_model_current("XNSE", now)} == {"XNSE:TCS", "XNSE:INFY", "XNSE:HDFCBANK"}
        assert {str(i) for i in store.get_pull_union("XNSE", now)} == {
            "XNSE:TCS", "XNSE:KRN", "XNSE:INFY", "XNSE:HDFCBANK"}
        # Typing a new list replaces the old list but never the model universe.
        save_list(store, "XNSE", ["ITC", "SBIN"], now)
        assert [str(i) for i in store.get_universe("XNSE", now)] == ["XNSE:ITC", "XNSE:SBIN"]
        assert len(store.get_model_current("XNSE", now)) == 3


def test_factor_profile_percentiles_against_the_market(tmp_path):
    now = datetime.now(tz=UTC)
    with PITStore(tmp_path) as store:
        generate_demo_data(store, mic="XNYS", n_days=400, seed=2)
        ids = [str(i) for i in store.get_universe("XNYS", now)]
        out = profiles(store, ids, "XNYS", tmp_path, now)
        assert (tmp_path / "profile_ref_XNYS.json").exists()          # reference cached
        assert set(out) == set(ids)
        risk = {i: out[i]["factors"]["risk"]["percentile"] for i in ids}
        assert 0 <= min(risk.values()) < max(risk.values()) <= 100
        mom = [v["factors"]["momentum"]["percentile"] for v in out.values()]
        assert 40 <= np.mean(mom) <= 60                               # percentiles centre on 50
        assert out[ids[0]]["factors"]["value"]["percentile"] is None  # no financials in demo data
        assert out[ids[0]]["reference"]["stocks"] == 50
        etf = profiles(store, ids[:2], "XNYS", tmp_path, now, company={ids[0]: False})
        assert set(etf[ids[0]]["factors"]) == {"momentum", "risk"}    # funds: trend and risk only
        assert "no earnings" in etf[ids[0]]["note"]


def test_profile_direction_and_labels():
    ref = {"market": "XNSE", "n": 100, "as_of": "x", "values": {
        "mom_12_1": [i / 100 for i in range(100)], "volatility": [0.1 + i / 200 for i in range(100)],
        "neg_drawdown": [i / 200 for i in range(100)], "earnings_yield": [i / 1000 for i in range(100)],
        "book_to_price": [i / 100 for i in range(100)], "roe": [i / 200 for i in range(100)],
        "gross_margin": [i / 200 for i in range(100)], "cfo_to_assets": [i / 300 for i in range(100)],
        "debt_to_assets": [i / 100 for i in range(100)], "rev_growth": [i / 100 for i in range(100)],
        "earn_growth": [i / 100 for i in range(100)], "log_market_value": [20 + i / 10 for i in range(100)]}}
    cheap_quality = profile_from_metrics(
        {"earnings_yield": 0.099, "book_to_price": 0.99, "roe": 0.49, "gross_margin": 0.49,
         "cfo_to_assets": 0.33, "debt_to_assets": 0.0, "volatility": 0.1, "neg_drawdown": 0.0,
         "mom_12_1": 0.05}, ref)["factors"]
    assert cheap_quality["value"]["percentile"] >= 95 and cheap_quality["value"]["label"] == "Cheap"
    assert cheap_quality["quality"]["percentile"] >= 85       # low debt counts in its favour
    assert cheap_quality["risk"]["percentile"] <= 5 and cheap_quality["risk"]["label"] == "Calm"
    assert cheap_quality["momentum"]["percentile"] <= 10
    assert cheap_quality["growth"]["percentile"] is None      # no growth inputs given
