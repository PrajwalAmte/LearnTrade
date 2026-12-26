"""Setting up: settings, the steps behind "Set up" and "Update data", the demo, and finding problems."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from learntrade.api import jobs
from learntrade.api.app import create_app
from learntrade.api.routes import setup
from learntrade.core import config
from learntrade.core.activity import clear_job, mark_job, running_job
from learntrade.data.analyst import broker_calls
from learntrade.data.news import NewsStore
from learntrade.data.providers.registry import make_provider
from learntrade.data.store import PITStore
from learntrade.data.universe import save_list
from learntrade.portfolio.book import load_holdings
from learntrade.quant.horizons import HORIZONS
from learntrade.setup.demo import NAMES, generate_demo_data, generate_demo_extras
from learntrade.setup.doctor import run_doctor

ROOT = Path(__file__).parents[2]


@pytest.fixture
def folder(tmp_path, monkeypatch):
    """An empty data folder, away from any settings file."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LEARNTRADE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.delenv("LEARNTRADE_CONFIG_FILE", raising=False)
    monkeypatch.delenv("LEARNTRADE_SEC_USER_AGENT", raising=False)
    monkeypatch.setattr(config, "_config", None)
    return tmp_path / "data"


# ── Settings ─────────────────────────────────────────────────────────────────

def test_settings_come_from_the_file_and_the_data_folder_from_the_environment(folder, monkeypatch):
    assert config.load_config().workspace.data_dir == folder
    assert config.load_config().markets_enabled == ["XNYS"]
    file = folder.parent / "config" / "learntrade.toml"
    file.parent.mkdir()
    file.write_text('[workspace]\ndata_dir = "elsewhere"\n[markets]\nenabled = ["XNSE"]\n'
                    '[llm]\nenabled = true\n[risk]\nkill_switch = true\n')      # settings of old versions
    assert config.load_config().markets_enabled == ["XNSE"]
    monkeypatch.delenv("LEARNTRADE_DATA_DIR")
    assert str(config.load_config().workspace.data_dir) == "elsewhere"


def test_the_example_settings_file_is_valid_and_shows_the_defaults(folder):
    example = config.load_config(ROOT / "config" / "learntrade.example.toml")
    assert example == config.load_config()


def test_every_source_in_the_default_settings_exists(folder, monkeypatch):
    sources = config.AppConfig().data.providers
    assert make_provider("sec_edgar", config.AppConfig()) is None           # needs a contact address first
    monkeypatch.setenv("LEARNTRADE_SEC_USER_AGENT", "Test test@example.com")
    for wanted, names in sources.model_dump().items():
        kind = "bars_daily" if wanted == "prices" else wanted
        for name in names:
            provider = make_provider(name, config.AppConfig())
            assert provider.id == name and kind in provider.capabilities and provider.markets
    assert make_provider("nothing", config.AppConfig()) is None


# ── The steps behind the buttons ─────────────────────────────────────────────

@pytest.fixture
def started(folder, monkeypatch):
    """The steps of the job the page asked for, without running them."""
    steps: list[jobs.Step] = []

    class Job:
        def public(self) -> dict:
            return {"id": "x"}

    monkeypatch.setattr(jobs, "start", lambda title, todo: steps.extend(todo) or Job())
    return steps


def test_setting_up_downloads_the_index_the_model_learns_from(started):
    page = TestClient(create_app())
    assert page.post("/api/app/start", json={"mode": "real", "mic": "XNSE", "symbols": "KRN, KAYNES"}).is_success
    assert started[1].args[:6] == ["universe", "fetch-index", "NIFTY500", "--role", "model", "--since"]
    trained = {s.args[s.args.index("--horizon") + 1]: s.optional for s in started if s.args[0] == "train"}
    assert trained.keys() == HORIZONS.keys() and not trained["swing_20d"]
    # No broad index is known for London, so the list itself must be long enough to learn from.
    short = page.post("/api/app/start", json={"mode": "real", "mic": "XLON", "symbols": "VOD, BP"})
    assert short.status_code == 400


def test_an_update_goes_on_to_the_next_market_when_a_model_cannot_be_trained(started, monkeypatch):
    monkeypatch.setattr(setup, "state", lambda: {"markets": [
        {"mic": "XNSE", "demo": False}, {"mic": "XNYS", "demo": True}, {"mic": "XLON", "demo": False}]})
    assert TestClient(create_app()).post("/api/app/refresh").is_success
    needed = [s.args for s in started if not s.optional]
    assert [a[:2] + a[a.index("--market"):][1:2] for a in needed] == [["data", "pull", "XNSE"], ["data", "pull", "XLON"]]


def test_other_programs_can_see_that_an_update_is_running(tmp_path):
    mark_job(tmp_path, "Updating your data")
    assert running_job(tmp_path)["title"] == "Updating your data"
    clear_job(tmp_path)
    assert running_job(tmp_path) is None
    marker = tmp_path / ".learntrade_job.json"
    marker.write_text(json.dumps({"pid": 999999, "title": "crashed"}))
    assert running_job(tmp_path) is None and not marker.exists()


def test_docker_publishes_only_on_this_computer():
    assert '"127.0.0.1:8787:8787"' in (ROOT / "docker-compose.yml").read_text()


# ── The demo, and finding problems ───────────────────────────────────────────

def test_the_demo_has_something_for_every_page(tmp_path):
    with PITStore(tmp_path) as store:
        generate_demo_data(store, n_days=300, seed=2)
        generate_demo_extras(store, tmp_path)
        assert store.instrument_meta(["XNYS:SYM12"])["XNYS:SYM12"]["name"] == NAMES["SYM12"]
        assert store.count_fundamental_stocks("XNYS") == 50
    holdings, info = load_holdings(tmp_path)
    assert len(holdings) == 10 and info["source"].startswith("sample portfolio")
    assert json.loads((tmp_path / "analyst_cache.json").read_text())["SYM12"]["data"]["analysts"] > 0
    with NewsStore(tmp_path) as news:
        assert broker_calls(news, "XNYS:SYM12", datetime.now(tz=UTC), name=NAMES["SYM12"])[0]["broker"]


def test_doctor_says_what_is_missing_and_how_to_fix_it(folder):
    (nothing, sec) = run_doctor()
    assert nothing.level == "error" and "learntrade demo" in nothing.fix
    assert sec.level == "warning" and "LEARNTRADE_SEC_USER_AGENT" in sec.fix
    with PITStore(folder) as store:
        save_list(store, "XNSE", ["TCS"])
    assert any("no stock list" in f.message for f in run_doctor())          # only XNYS is enabled
    with PITStore(folder) as store:
        save_list(store, "XNYS", ["IBM"])
    assert "XNYS: 1 stocks in your list." in [f.message for f in run_doctor()]


def test_doctor_explains_a_broken_settings_file(folder):
    (folder.parent / "config").mkdir()
    (folder.parent / "config" / "learntrade.toml").write_text("[markets\n")
    (finding,) = run_doctor()
    assert finding.level == "error" and "settings file" in finding.message
