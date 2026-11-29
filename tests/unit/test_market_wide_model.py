"""Market-wide model: list vs model universe, market-relative scoring, factor profiles."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from learntrade.core.config import AppConfig
from learntrade.core.types import Observation
from learntrade.data.store.pit import PITStore
from learntrade.data.universe import UniverseManager
from learntrade.quant.profile import profile_from_metrics, profiles
from learntrade.setup.demo import generate_demo_data

UTC = timezone.utc


def _model_universe(mic, members, at):
    return Observation(instrument_id=None, source_id="index:TEST", kind="universe", event_time=at,
                       available_at=at, payload={"mic": mic, "members": members, "role": "model"})


def test_list_and_model_universe_are_separate_and_pull_covers_both(tmp_path):
    now = datetime.now(tz=UTC)
    with PITStore(tmp_path) as store:
        UniverseManager(store).import_explicit_list("XNSE", ["TCS", "KRN"], now - timedelta(days=2))
        assert not store.has_model_universe("XNSE")
        assert [str(i) for i in store.get_model_union("XNSE", now)] == ["XNSE:TCS", "XNSE:KRN"]  # falls back
        store.ingest([_model_universe("XNSE", ["TCS", "INFY", "HDFCBANK"], now - timedelta(days=1))])
        assert store.has_model_universe("XNSE")
        assert [str(i) for i in store.get_universe("XNSE", now)] == ["XNSE:TCS", "XNSE:KRN"]     # list untouched
        assert {str(i) for i in store.get_model_current("XNSE", now)} == {"XNSE:TCS", "XNSE:INFY", "XNSE:HDFCBANK"}
        assert {str(i) for i in store.get_pull_union("XNSE", now)} == {
            "XNSE:TCS", "XNSE:KRN", "XNSE:INFY", "XNSE:HDFCBANK"}
        # Typing a new list replaces the old list but never the model universe.
        UniverseManager(store).import_explicit_list("XNSE", ["ITC", "SBIN"], now)
        assert [str(i) for i in store.get_universe("XNSE", now)] == ["XNSE:ITC", "XNSE:SBIN"]
        assert len(store.get_model_current("XNSE", now)) == 3


def test_small_list_is_scored_against_the_whole_market(tmp_path):
    """A 10-stock list is ranked by a model that learned from all 50 stocks."""
    from learntrade.cli.main import _generate_current_forecasts
    from learntrade.quant.trainer import QuantTrainer

    now = datetime.now(tz=UTC)
    cfg = AppConfig()
    cfg.workspace.data_dir = tmp_path
    with PITStore(tmp_path) as store:
        generate_demo_data(store, mic="XNYS", n_days=700, seed=7)
        everyone = sorted({str(i).split(":")[1] for i in store.get_universe("XNYS", now)})
        UniverseManager(store).import_explicit_list("XNYS", everyone[:10], now)
        store.ingest([_model_universe("XNYS", everyone, now - timedelta(minutes=5))])
        tr = QuantTrainer(store, "swing_20d", artifacts_dir=tmp_path / "models")
        res = tr.train("XNYS", now - timedelta(days=1000), now)
        assert res.report["n_instruments"] == 50                  # learned from the whole market
        forecasts, source = _generate_current_forecasts(cfg, store, "XNYS", "swing_20d", "ridge")
    assert source.startswith("trained model")
    assert {f.instrument_id.symbol for f in forecasts} == set(everyone[:10])   # only the list is scored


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


def test_setup_with_a_model_index_needs_only_a_short_list_and_adds_the_index_step(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from learntrade.api import jobs
    from learntrade.api.app import create_app
    from learntrade.core import config as cfgmod

    monkeypatch.setenv("LEARNTRADE_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(cfgmod, "_config", None)
    started = {}
    monkeypatch.setattr(jobs, "start", lambda title, steps: started.update(steps=steps)
                        or type("J", (), {"public": lambda self: {"id": "x"}})())
    c = TestClient(create_app())
    ok = c.post("/api/app/start", json={"mode": "real", "mic": "XNSE", "symbols": "KRN, KAYNES"})
    assert ok.status_code == 200, ok.text
    cmds = [s.args for s in started["steps"]]
    assert ["universe", "fetch-index", "NIFTY500", "--role", "model", "--since"] == cmds[1][:6]
    short_elsewhere = c.post("/api/app/start", json={"mode": "real", "mic": "XLON", "symbols": "VOD, BP"})
    assert short_elsewhere.status_code == 400                  # no broad index: the list is the model
    monkeypatch.setattr(cfgmod, "_config", None)
