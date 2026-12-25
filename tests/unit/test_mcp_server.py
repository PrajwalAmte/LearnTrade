"""MCP server: tools over a real stdio connection, read-only annotations, clean errors."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from learntrade.data.store.pit import PITStore
from learntrade.setup.demo import generate_demo_data


def _call_all(data_dir: Path, calls: list[tuple[str, dict]], *options: str):
    params = StdioServerParameters(
        command=sys.executable,
        args=["-c", "from learntrade.cli.main import app; app()", "mcp", *options],
        env={"LEARNTRADE_DATA_DIR": str(data_dir), "PATH": "/usr/bin:/bin"},
    )

    async def run():
        out = {}
        async with stdio_client(params) as (r, w):
            async with ClientSession(r, w) as s:
                await s.initialize()
                tools = (await s.list_tools()).tools
                out["tools"] = {t.name: t for t in tools}
                out["results"] = [await s.call_tool(n, a) for n, a in calls]
        return out

    return asyncio.run(asyncio.wait_for(run(), 120))


def test_tools_work_over_stdio_and_errors_are_readable(tmp_path):
    with PITStore(tmp_path) as store:
        generate_demo_data(store, mic="XNYS", n_days=300, seed=2)
    out = _call_all(tmp_path, [
        ("status", {}),
        ("rank", {"market": "XNYS", "top": 3}),
        ("stock", {"symbol": "NOPE", "market": "XNYS"}),
        ("rank", {"market": "ZZZZ"}),
    ])
    tools = out["tools"]
    assert set(tools) == {"status", "rank", "stock", "reliability", "evaluate", "portfolio",
                          "sync_portfolio", "portfolio_history", "import_tradebook",
                          "performance", "tax_summary", "portfolio_checks", "rebalance_ideas",
                          "log_decision", "decision_review", "room_to_add", "check_buy",
                          "check_sell", "price_of_waiting", "explain_move", "ghost_portfolio",
                          "theses", "save_thesis", "close_thesis"}
    for name in ("status", "rank", "reliability", "evaluate", "portfolio", "portfolio_history",
                 "performance", "tax_summary", "rebalance_ideas", "decision_review", "room_to_add",
                 "check_sell", "price_of_waiting", "ghost_portfolio", "theses"):
        assert tools[name].annotations.read_only_hint is True
    assert tools["stock"].annotations.read_only_hint is False      # may download one symbol (opt-in)
    assert tools["sync_portfolio"].annotations.read_only_hint is False      # saves the holdings
    assert tools["sync_portfolio"].annotations.destructive_hint is False    # old one kept as snapshot

    status, rank, outside, bad = out["results"]
    st = json.loads(status.content[0].text)
    assert st["markets"][0]["mic"] == "XNYS" and st["markets"][0]["demo"] is True
    rk = json.loads(rank.content[0].text)
    assert len(rk["strongest"]) == 3 and "reliability" in rk and rk["stocks"] > 3
    assert outside.is_error and "download=True" in outside.content[0].text   # nothing fetched silently
    assert bad.is_error and "No ranking for ZZZZ" in bad.content[0].text


def test_ask_only_leaves_out_everything_that_changes_the_portfolio(tmp_path):
    from learntrade.portfolio.book import save_holdings
    from learntrade.portfolio.resolve import Holding

    save_holdings(tmp_path, [Holding("AAA Limited", 10, 100, id="XNSE:AAA", kind="stock",
                                     asset_class="Indian stocks")], "test")
    out = _call_all(tmp_path, [("theses", {}), ("save_thesis", {"symbol": "AAA", "why": "x"})],
                    "--ask-only")
    assert not {"sync_portfolio", "import_tradebook", "log_decision", "save_thesis", "close_thesis",
                "evaluate"} & set(out["tools"])
    assert {"room_to_add", "check_sell", "explain_move", "portfolio_checks"} <= set(out["tools"])
    assert out["tools"]["portfolio_checks"].annotations.read_only_hint is True
    listed, refused = out["results"]
    assert json.loads(listed.content[0].text)["stocks_without_one"][0]["name"] == "AAA Limited"
    assert refused.is_error and not (tmp_path / "portfolio" / "theses.json").exists()


def test_data_dir_environment_variable_is_honoured(monkeypatch, tmp_path):
    from learntrade.core.config import load_config
    monkeypatch.setenv("LEARNTRADE_DATA_DIR", str(tmp_path / "elsewhere"))
    assert load_config().workspace.data_dir == tmp_path / "elsewhere"
    monkeypatch.delenv("LEARNTRADE_DATA_DIR")
    assert str(load_config().workspace.data_dir) in ("data", "./data")


def test_ollama_uses_the_configured_address():
    from types import SimpleNamespace
    from learntrade.llm.router import LLMRouter
    r = LLMRouter.__new__(LLMRouter)
    c = r._build_client(SimpleNamespace(provider="ollama", model="llama3.1", base_url="http://gpu-box:11434/"))
    assert c._base_url == "http://gpu-box:11434"
    c = r._build_client(SimpleNamespace(provider="ollama", model="llama3.1", base_url=None))
    assert c._base_url == "http://localhost:11434"


def test_the_portfolio_says_each_thing_once(monkeypatch):
    """An assistant reads all of it before it answers, so repeats and long decimals cost time."""
    from learntrade import mcp_server

    def call(position, state_text, *more, action=None, withheld=False):
        return {"action": action, "position": position, "action_withheld": withheld, "levels": "Buy zone 90–95",
                "confidence": "proven" if action else "na",
                "reasons": [f"{state_text}: price 100, buy zone 90 to 95, sell zone 110 to 115.",
                            "It is 30% of your portfolio, so a fall here would hurt more than most.", *more]}
    analysts = "Analysts: 9 of 12 rate it buy."
    signals = {"overall": {"action": None, "position": "Mid-range", "reason": "Long term: usual.",
                           "action_withheld": True},
               "price": 100.123456, "trend": "up",
               "horizons": {"short": call("Mid-range", "Between the zones", analysts),
                            "swing": call("Low", "In the buy zone", analysts, action="Add"),
                            "long": call("High", "In the sell zone", analysts, withheld=True)}}
    row = {"name": "AAA", "weight": 0.123456789, "value": 123456.789, "pnl": -0.0, "note": None,
           "signals": signals}
    monkeypatch.setattr(mcp_server, "_call", lambda fn, *a: {"ready": True, "holdings": [row], "facts": []})
    h = mcp_server.tool_portfolio()["holdings"][0]
    assert h["weight"] == 0.1235 and h["value"] == 123457 and "note" not in h
    s = h["signals"]
    assert s["price"] == 100.12 and s["overall"]["action_withheld"] and "action" not in s["overall"]
    assert s["horizons"]["short"] == {"position": "Mid-range", "levels": "Buy zone 90–95"}
    assert s["horizons"]["swing"]["action"] == "Add" and s["horizons"]["swing"]["confidence"] == "proven"
    assert s["horizons"]["long"]["action_withheld"] and "action" not in s["horizons"]["long"]
    assert s["notes"] == [analysts]
