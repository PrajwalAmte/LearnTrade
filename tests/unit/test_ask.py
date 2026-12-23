"""The Ask screen: what the AI tool is allowed to do, how its answers are read, and what happens
when it fails or is stopped. The AI tools here are stand-in scripts; nothing is sent anywhere."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from learntrade import ask as asking
from learntrade.portfolio.book import save_holdings
from learntrade.portfolio.resolve import Holding

FAKE = """import json, os, sys, time
seen = {{"args": sys.argv[1:], "cwd": os.listdir("."), "env": dict(os.environ), "prompt": sys.stdin.read()}}
open({log!r}, "w").write(json.dumps(seen))
{body}
"""
CLAUDE_SAYS = [
    {"type": "system", "subtype": "init", "mcp_servers": [{"name": "learntrade", "status": "connected"}]},
    {"type": "stream_event", "event": {"type": "content_block_delta",
                                       "delta": {"type": "text_delta", "text": "Let me look."}}},
    {"type": "stream_event", "event": {"type": "content_block_start", "content_block": {
        "type": "tool_use", "name": "mcp__learntrade__check_sell"}}},
    {"type": "stream_event", "event": {"type": "content_block_delta",
                                       "delta": {"type": "text_delta", "text": "It costs"}}},
    {"type": "result", "subtype": "success", "is_error": False,
     "result": "It costs **₹208** in tax.\n\nNext: Why? | When? | How much? | A fourth?"},
]
CODEX_SAYS = [
    {"type": "thread.started", "thread_id": "1"},
    {"type": "item.started", "item": {"type": "mcp_tool_call", "server": "learntrade", "tool": "room_to_add"}},
    {"type": "item.completed", "item": {"type": "agent_message", "text": "Nothing has room."}},
    {"type": "turn.completed", "usage": {}},
]


@pytest.fixture
def fake(tmp_path, monkeypatch):
    """Install a stand-in ``claude`` or ``codex`` that prints ``lines``; returns what it was given."""
    folder, log = tmp_path / "bin", tmp_path / "seen.json"
    folder.mkdir()
    monkeypatch.setenv("PATH", f"{folder}{os.pathsep}/usr/bin{os.pathsep}/bin")
    monkeypatch.setattr(asking, "_USUAL_PLACES", ())

    def install(name, lines=(), body=""):
        body = body or f"for l in {list(lines)!r}: print(json.dumps(l), flush=True)"
        script = folder / f"{name}.py"
        script.write_text(FAKE.format(log=str(log), body=body))
        path = folder / name                        # Python's own path may contain spaces
        path.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n')
        path.chmod(0o755)
        return lambda: json.loads(log.read_text())

    return install


def run(question="Can I sell?", data_dir=".", **kw):
    async def collect():
        return [e async for e in asking.ask(question, data_dir, **kw)]
    return asyncio.run(collect())


def test_claude_gets_only_learntrades_question_tools(fake, tmp_path, monkeypatch):
    monkeypatch.setenv("CLAUDECODE", "1")
    monkeypatch.setenv("LEARNTRADE_ANTHROPIC_API_KEY", "not-for-you")
    seen = fake("claude", CLAUDE_SAYS)
    events = run(data_dir=tmp_path / "data", history=[{"role": "user", "text": "Earlier question"}])
    got = seen()
    args = got["args"]
    after = lambda flag: args[args.index(flag) + 1]                                     # noqa: E731
    assert after("--tools") == ""                         # no files, no commands, no web
    assert after("--allowedTools") == "mcp__learntrade" and after("--permission-mode") == "dontAsk"
    assert after("--setting-sources") == "" and "--strict-mcp-config" in args
    server = json.loads(after("--mcp-config"))["mcpServers"]
    assert list(server) == ["learntrade"] and server["learntrade"]["args"][-1] == "--ask-only"
    assert server["learntrade"]["env"]["LEARNTRADE_DATA_DIR"] == str((tmp_path / "data").resolve())
    assert got["cwd"] == []                               # started in an empty folder
    assert "CLAUDECODE" not in got["env"] and "LEARNTRADE_ANTHROPIC_API_KEY" not in got["env"]
    assert "Earlier question" in got["prompt"] and got["prompt"].endswith("Can I sell?")
    assert not any("Can I sell?" in a for a in args)      # not visible in the process list

    assert [e["type"] for e in events] == ["doing", "text", "doing", "text", "answer"]
    assert events[2]["text"] == "Checking tax, charges and your reasons"
    assert events[-1]["text"] == "It costs **₹208** in tax."
    assert events[-1]["follow_ups"] == ["Why?", "When?", "How much?"]


def test_codex_is_locked_down_and_its_answer_is_read(fake, tmp_path):
    seen = fake("codex", CODEX_SAYS)
    events = run("What can I add?", tmp_path, assistant="codex", level="experienced")
    args, prompt = seen()["args"], seen()["prompt"]
    assert args[0] == "exec" and args[args.index("--sandbox") + 1] == "read-only" and args[-1] == "-"
    settings = [args[i + 1] for i, a in enumerate(args) if a == "-c"]
    assert "features.shell_tool=false" in settings and 'web_search="disabled"' in settings
    assert any(s.startswith("mcp_servers.learntrade.args=") and "--ask-only" in s for s in settings)
    import tomllib
    for s in settings:
        tomllib.loads(s)                                  # every setting is valid TOML
    assert "never predict a price" in prompt and "knows investing terms" in prompt
    assert events[-1] == {"type": "answer", "text": "Nothing has room.", "follow_ups": []}
    assert {"type": "doing", "text": "Working out what your limits leave open"} in events


@pytest.mark.parametrize("lines, body, expected", [
    ([{"type": "result", "subtype": "success", "is_error": True, "result": "Not logged in · Please run /login"}],
     "", "not signed in"),
    ([{"type": "result", "subtype": "error_during_execution", "is_error": True,
       "result": "You've hit your limit"}], "", "plan's limit"),
    ((), "sys.stderr.write('unknown option --tools'); sys.exit(1)", "unknown option --tools"),
    ((), "pass", "gave no answer"),
])
def test_failures_are_explained(fake, tmp_path, lines, body, expected):
    fake("claude", lines, body)
    events = run(data_dir=tmp_path)
    assert events[-1]["type"] == "error" and expected in events[-1]["message"]


def test_a_broken_install_is_explained(fake, tmp_path):
    fake("claude", CLAUDE_SAYS)
    (tmp_path / "bin" / "claude").write_text("#!/no/such/program\n")
    assert "could not be started" in run(data_dir=tmp_path)[-1]["message"]


def test_missing_tool_and_empty_question(fake, tmp_path):
    assert "not installed" in run(data_dir=tmp_path)[-1]["message"]
    assert "Type a question" in run("  ", tmp_path)[-1]["message"]
    assert [a["installed"] for a in asking.assistants()] == [False, False]


def test_stopping_or_running_too_long_ends_the_tool(fake, tmp_path, monkeypatch):
    pid = tmp_path / "pid"
    fake("claude", body=f"open({str(pid)!r}, 'w').write(str(os.getpid())); "
                        f"print(json.dumps({CLAUDE_SAYS[2]!r}), flush=True); time.sleep(60)")

    def gone() -> bool:
        try:
            os.kill(int(pid.read_text()), 0)
        except ProcessLookupError:
            return True
        return False

    async def stop_while_it_works():
        answer = asking.ask("Hello?", tmp_path)
        assert [(await answer.__anext__())["type"] for _ in range(2)] == ["doing", "doing"]
        assert not gone()
        await answer.aclose()                             # what pressing Stop does
    asyncio.run(stop_while_it_works())
    assert gone()

    monkeypatch.setattr(asking, "TIMEOUT", 1.5)
    start = time.time()
    last = run(data_dir=tmp_path)[-1]
    assert last["type"] == "error" and "it was stopped" in last["message"]
    assert gone() and time.time() - start < 10


# ── The page's routes ────────────────────────────────────────────────────────

@pytest.fixture
def client(tmp_path, monkeypatch):
    from learntrade.api.app import create_app
    from learntrade.core import config

    monkeypatch.setenv("LEARNTRADE_DATA_DIR", str(tmp_path / "data"))
    cfg = config.load_config()
    monkeypatch.setattr(config, "get_config", lambda: cfg)
    save_holdings(cfg.workspace.data_dir, [Holding("AAA Limited", 10, 100, id="XNSE:AAA", kind="stock",
                                                   asset_class="Indian stocks")], "test")
    return TestClient(create_app())


def test_the_page_streams_an_answer(client, fake):
    fake("claude", CLAUDE_SAYS)
    info = client.get("/api/app/ask").json()
    assert info["holdings"] == 1 and info["example"] == ["AAA Limited"]
    assert [a["installed"] for a in info["assistants"]] == [True, False]
    r = client.post("/api/app/ask", json={"question": "Can I sell?"})
    events = [json.loads(line) for line in r.text.splitlines()]
    assert r.status_code == 200 and events[-1]["type"] == "answer"


def test_other_websites_cannot_ask(client, fake):
    fake("claude", CLAUDE_SAYS)
    r = client.post("/api/app/ask", content='{"question": "hi"}', headers={"content-type": "text/plain"})
    assert r.status_code in (415, 422)
    pre = client.options("/api/app/ask", headers={
        "origin": "https://elsewhere.example", "access-control-request-method": "POST",
        "access-control-request-headers": "content-type"})
    assert "access-control-allow-origin" not in pre.headers


def test_mistakes_on_the_page_get_a_plain_message(client):
    r = client.post("/api/app/portfolio/check", json={"what": "sell", "symbol": "ZZZ"})
    assert r.status_code == 422 and "do not hold" in r.json()["detail"]
    r = client.post("/api/app/portfolio/reasons", json={
        "symbol": "AAA", "why": "Cheap", "breaks_if": [{"metric": "vibes", "op": "above", "value": 1}]})
    assert r.status_code == 422 and "cannot be measured" in r.json()["detail"]


def test_a_reason_can_be_saved_and_closed_from_the_page(client):
    from datetime import UTC, datetime, timedelta

    from learntrade.core.types import InstrumentId, Observation
    from learntrade.data.store.pit import PITStore
    now = datetime.now(tz=UTC)
    with PITStore(Path(os.environ["LEARNTRADE_DATA_DIR"])) as store:
        store.ingest([Observation(
            instrument_id=InstrumentId("XNSE:AAA"), source_id="t", kind="bar",
            event_time=now - timedelta(days=d), available_at=now - timedelta(days=d) + timedelta(hours=1),
            payload={k: 120.0 for k in ("open", "high", "low", "close", "adj_close")} | {"volume": 10})
            for d in range(1, 90)])
    saved = client.post("/api/app/portfolio/reasons", json={
        "symbol": "XNSE:AAA", "why": "Cheap", "breaks_if": [{"metric": "price", "op": "above", "value": 110}]})
    assert saved.status_code == 200, saved.text
    seen = client.get("/api/app/portfolio/insights").json()
    assert [t["status"] for t in seen["reasons"]["theses"]] == ["broken"]
    assert not seen["ghost"]["available"] and not seen["waiting"]["available"]
    client.post(f"/api/app/portfolio/reasons/{saved.json()['id']}", json={"holds": False})
    assert client.get("/api/app/portfolio/insights").json()["reasons"]["theses"] == []
