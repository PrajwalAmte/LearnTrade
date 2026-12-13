"""
LearnTrade as an MCP server (Model Context Protocol), for Claude Code, Codex and any other
MCP client.

These tools look at the data and models already on this computer. They never place orders
(LearnTrade cannot) and never change your stock lists or retrain models. A few tools write
locally: ``stock(..., download=True)`` fetches prices for a symbol that is not in your list,
``sync_portfolio`` saves holdings that the assistant fetched from Zerodha's Kite MCP server
(the previous portfolio stays in the dated snapshots), ``import_tradebook`` adds trades,
``log_decision`` adds a journal entry and ``portfolio_checks`` remembers what it showed.

Transport is stdio, so nothing may be printed to stdout except protocol messages; all logging
goes to stderr.
"""

from __future__ import annotations

import logging
import sys
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any

from fastapi import HTTPException

from learntrade import __version__ as _version

INSTRUCTIONS = """\
LearnTrade ranks stocks in the user's own list by expected performance versus the market and
reports how well that ranking has worked in testing. When testing found no edge, outlook and
probability fields are null and `forecast_withheld` is true: report the order only as a sort of
the list, never as a prediction, and do not estimate the missing numbers yourself. ETFs, funds
and indices are never scored; for those, report the measured `price_summary` only.
Stocks also carry buy/sell zones for short term, swing and long term with a hold/buy/sell call
for each. Each call has a `confidence` from testing the rule on past data: "none" means the rule
has not beaten an ordinary day, so say so when you quote the call; never present a zone as a
forecast or as personal advice.
Every stock also has a `profile` of percentiles against the market (momentum, value, quality,
growth, risk, size). These are measured facts, safe to report even when the forecast is withheld. Start with `status` to see which markets
have data, then `rank` for a market, and `stock` for one company. Always pass along the
`reliability` verdict with any ranking: it says how much weight the ranking deserves. This is
information, not financial advice, and LearnTrade never trades.
Syncing from Zerodha Kite: LearnTrade does not log in to Zerodha. If the Kite MCP server is
connected, call its holdings and mutual-fund holdings tools (and, if wanted, positions and
trades), then pass their results UNCHANGED to `sync_portfolio`; do not retype or summarise the
numbers. Then call `portfolio` for the analysis and `portfolio_history` for how it has changed.
Managing the portfolio: `portfolio_checks` says what needs attention under the user's own limits,
`performance` gives returns that account for money in and out, compared with the Nifty,
`tax_summary` this year's capital gains, `rebalance_ideas` what the limits imply and what it
would cost, and `log_decision` / `decision_review` keep the user's reasons and score them. Report
reconciliation gaps and excluded instruments whenever figures depend on the trade history. When
the user says they bought or sold something, offer to log why. These describe the user's own
rules and records; do not turn them into advice to trade a security.
"""


from mcp.server.mcpserver.exceptions import ToolError   # its message is shown to the model as-is


def _not_busy() -> None:
    """Fail fast with a clear message while the web page is updating the data."""
    from learntrade.core.activity import running_job
    from learntrade.core.config import get_config
    job = running_job(get_config().workspace.data_dir)
    if job:
        raise ToolError(f"LearnTrade is busy: '{job.get('title')}' has been running since "
                        f"{job.get('started')}. Try again when it finishes (usually a few minutes).")


def _call(fn, *args, **kwargs) -> Any:
    """Run a web-route function and turn its HTTP errors into plain tool errors."""
    _not_busy()
    try:
        return fn(*args, **kwargs)
    except HTTPException as exc:
        raise ToolError(str(exc.detail)) from None


_HORIZONS = {"swing_5d": "about 1 week", "swing_20d": "about 1 month", "positional_60d": "about 3 months"}


def _check_horizon(horizon: str) -> str:
    if horizon not in _HORIZONS:
        raise ToolError(f"Unknown horizon {horizon!r}. Use one of: "
                        + ", ".join(f"{k} ({v})" for k, v in _HORIZONS.items()) + ".")
    return horizon


def _market_of(symbol: str, market: str | None) -> str:
    if ":" in symbol:
        return symbol.split(":")[0].upper()
    if market:
        return market.upper()
    raise ToolError("Give the market, e.g. market='XNSE', or write the symbol as 'XNSE:TCS'.")


# ── Tool implementations (plain functions, easy to test) ─────────────────────

def tool_status() -> dict[str, Any]:
    from learntrade.api.routes import workspace as w
    st = _call(w.state)
    return {
        "markets": st["markets"],
        "trained_models": st["models"],
        "news_articles": st["news_articles"],
        "ai_research_enabled": st["llm_enabled"],
        "note": "last_bar is the date of the newest stored price. 'demo' markets use made-up data.",
    }


def tool_rank(market: str, horizon: str = "swing_20d", model: str = "ridge", top: int = 15) -> dict[str, Any]:
    from learntrade.api.routes import workspace as w
    res = _call(w.rank, market.upper(), _check_horizon(horizon), model)
    if not res.get("ready"):
        raise ToolError(f"No ranking for {market}: {res.get('reason')}. "
                        "Set up the market first (the web page or `learntrade data pull`).")
    rows = res["rows"]
    top = max(1, min(int(top), len(rows)))
    keep = lambda r: {k: r.get(k) for k in ("rank", "instrument", "expected_return", "p_up", "risk",
                                              "label", "profile")}
    return {
        "market": res["market"], "horizon": res["horizon_label"], "model_source": res["source"],
        "stocks": res["count"],
        "strongest": [keep(r) for r in rows[:top]],
        "weakest": [keep(r) for r in rows[-top:]] if len(rows) > top else [],
        "reliability": res["reliability"],
        # When there is no proven edge, outlook and probabilities are withheld (null) on purpose.
        # Do not invent them or present the order as a forecast.
        "forecast_withheld": res.get("gated", False),
        "why_withheld": res.get("gate_note"),
        "not_ranked_funds_or_indices": res.get("not_ranked", []),
        "units": "expected_return is expected excess return over the benchmark for the horizon "
                 "(0.02 = +2%); p_up is the chance it beats the benchmark over the horizon (not the chance its price rises); risk is the volatility estimate. "
                 "`profile` gives each stock's percentile (0-100) against the market on momentum, value, quality, growth, risk and size: measured facts that are always available, unlike the forecast.",
    }


def tool_stock(symbol: str, market: str | None = None, horizon: str = "swing_20d",
               model: str = "ridge", download: bool = False) -> dict[str, Any]:
    from learntrade.api.routes import workspace as w
    mic = _market_of(symbol, market)
    _check_horizon(horizon)
    iid = symbol.upper() if ":" in symbol else f"{mic}:{symbol.upper()}"
    if not download:
        # Only answer for stocks already in the list; a download changes local data.
        forecasts, _ = _call(w._forecasts, mic, horizon, model)
        if not any(str(f.instrument_id) == iid for f in forecasts):
            raise ToolError(f"{iid} is not in your {mic} list. Call again with download=True to "
                            "fetch its prices and score it against your list.")
    d = _call(w.stock, iid, horizon, model)
    d.pop("closes", None)
    d["news"] = d.get("news", [])[:8]
    d["how_to_read_signals"] = ("signals.horizons.<short|swing|long> hold the buy/sell zone, stop level, a "
                                "buy/hold/sell call and its past track record (confidence.level: supported, "
                                "weak, none). Always report the confidence next to the call. 'analysts' is "
                                "outside opinion and may be missing.")
    return d


def tool_reliability(market: str, horizon: str = "swing_20d", model: str = "ridge") -> dict[str, Any]:
    from learntrade.api.routes import workspace as w
    market = market.upper()
    forecasts, source = _call(w._forecasts, market, _check_horizon(horizon), model)
    if not forecasts:
        raise ToolError(f"Nothing to assess for {market} ({source}).")
    return w._reliability(market, horizon, model, source.startswith("raw momentum"))


def tool_evaluate(market: str, horizon: str = "swing_20d", holdout_days: int = 120,
                  since: str = "2015-01-01", top_n: int = 10) -> dict[str, Any]:
    from learntrade.backtest.evaluation import run_evaluation, to_markdown
    from learntrade.cli.main import _require_model_class
    from learntrade.core.config import get_config
    from learntrade.data.store.pit import PITStore

    _not_busy()
    _check_horizon(horizon)
    cfg = get_config()
    since_dt = datetime.strptime(since, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    models = {n: _require_model_class(n) for n in ("ridge", "lgbm", "lgbm_rank")}
    try:
        store = PITStore(cfg.workspace.data_dir)
    except Exception as exc:
        raise ToolError("The LearnTrade data is in use by another process (for example the web "
                        "page while it updates). Try again in a minute.") from exc
    try:
        res = run_evaluation(store, market.upper(), horizon, since_dt, holdout_days, models, top_n=top_n)
    finally:
        store.close()
    if not res.candidates:
        raise ToolError("Nothing could be evaluated: " + "; ".join(res.notes))
    return {"report_markdown": to_markdown(res),
            "note": "Models are fit on the earlier data and scored on the untouched final days."}


def tool_portfolio() -> dict[str, Any]:
    from learntrade.api.routes import workspace as w
    d = _call(w.portfolio)
    if not d.get("ready"):
        raise ToolError("No portfolio imported yet. Import a broker holdings file first: the web "
                        "page's 'My portfolio', or `learntrade portfolio import <file>`.")
    keep = ("name", "id", "kind", "asset_class", "sector", "size", "weight", "value", "invested",
            "pnl", "pnl_pct", "return_1y", "volatility", "from_1y_high", "price_source", "note",
            "signals")
    d["holdings"] = [{k: h.get(k) for k in keep} for h in d["holdings"]]
    d["about"] = ("Measured facts about the saved holdings (values in INR). 'worth_knowing' lists "
                  "concentrations and losses; it is description, not advice. 'signals' on each holding "
                  "and 'trade' give hold/add/trim/sell calls from price-zone rules with each rule's "
                  "past track record (confidence level); report the confidence with the call. "
                  "'trade.ideas' lists stocks currently in a buy zone, as places to look, not advice.")
    return d


def tool_sync_portfolio(holdings: list[dict[str, Any]] | dict[str, Any],
                        mf_holdings: list[dict[str, Any]] | dict[str, Any] | None = None,
                        positions: list[dict[str, Any]] | dict[str, Any] | None = None,
                        trades: list[dict[str, Any]] | dict[str, Any] | None = None,
                        keep_funds_from_files: bool = True,
                        download_prices: bool = True) -> dict[str, Any]:
    from learntrade.core.config import get_config
    from learntrade.data.store.pit import PITStore
    from learntrade.portfolio.book import sync_kite

    _not_busy()
    data_dir = get_config().workspace.data_dir
    store = None
    if download_prices:
        try:
            store = PITStore(data_dir, lock_wait=5)
        except Exception as exc:
            raise ToolError("The LearnTrade data is in use by another process (for example the web "
                            "page while it updates). Try again in a minute, or call with "
                            "download_prices=False to save the holdings without prices.") from exc
    try:
        res = sync_kite(store, data_dir, holdings, mf_holdings, positions, trades,
                        keep_funds_from_files=keep_funds_from_files)
    except ValueError as exc:
        raise ToolError(str(exc)) from None
    finally:
        if store is not None:
            store.close()
    res["next"] = ("Call `portfolio` for value, P&L, allocation, risk and per-holding calls, and "
                   "`portfolio_history` for how the portfolio has changed between syncs.")
    return res


def tool_portfolio_history(recent_trades: int = 30) -> dict[str, Any]:
    from learntrade.core.config import get_config
    from learntrade.portfolio.book import list_snapshots, load_trades

    data_dir = get_config().workspace.data_dir
    snaps = list_snapshots(data_dir)
    trades = load_trades(data_dir)
    if not snaps and not trades:
        raise ToolError("No saved portfolio history yet. Sync from Kite (`sync_portfolio`) or "
                        "import a holdings file first; each later save adds a dated snapshot.")
    n = max(0, min(int(recent_trades), len(trades)))
    return {
        "snapshots": snaps,
        "trades_recorded": len(trades),
        "recent_trades": trades[-n:] if n else [],
        "about": ("One snapshot per day a portfolio was saved; value is at the broker's price at "
                  "that moment, so differences mix market moves with buys and sells. The trade "
                  "ledger holds only trades seen in syncs (Kite reports the current day's trades), "
                  "so it is not a full history."),
    }


def _with_state(fn) -> Any:
    from learntrade.core.config import get_config
    from learntrade.portfolio.state import open_state

    _not_busy()
    data_dir = get_config().workspace.data_dir
    try:
        ctx = open_state(data_dir, lock_wait=5)
        with ctx as (store, state):
            return fn(store, data_dir, state)
    except ValueError as exc:
        raise ToolError(str(exc)) from None
    except OSError as exc:
        raise ToolError(f"Could not read the LearnTrade data: {exc}") from None


def tool_import_tradebook(paths: list[str], download_prices: bool = True) -> dict[str, Any]:
    from pathlib import Path

    from learntrade.core.config import get_config
    from learntrade.data.store.pit import PITStore
    from learntrade.portfolio.book import import_trades
    from learntrade.portfolio.ledger import is_tradebook
    from learntrade.portfolio.performance import fetch_history

    _not_busy()
    data_dir = get_config().workspace.data_dir
    files = []
    for p in paths:
        path = Path(p).expanduser()
        if path.suffix.lower() not in (".csv", ".xlsx", ".xlsm") or not path.is_file():
            raise ToolError(f"{p} is not a CSV or Excel file on this computer.")
        data = path.read_bytes()
        if not is_tradebook(data, path.name):
            raise ToolError(f"{path.name} is not a tradebook (it needs trade_date, trade_type, "
                            "quantity and price columns). Holdings files go to the web page or "
                            "`learntrade portfolio import`.")
        files.append((data, path.name))
    try:
        res = import_trades(data_dir, files)
    except ValueError as exc:
        raise ToolError(str(exc)) from None
    if download_prices:
        try:
            with PITStore(data_dir, lock_wait=5) as store:
                res["price_problems"] = fetch_history(store, data_dir)
        except Exception as exc:
            res["price_problems"] = {"all": f"trades saved, but prices were not updated: {exc}"}
    res["next"] = "Call `performance` and `tax_summary`."
    return res


def tool_performance() -> dict[str, Any]:
    from learntrade.portfolio.performance import performance

    def run(_store, _data_dir, state):
        out = performance(state)
        out["curve"] = out.get("curve", [])[-52:]
        out["reconciliation"] = [r for r in state.reconciliation if r["status"] != "matched"]
        out["notes"] = out.get("notes", []) + state.notes
        return out

    return _with_state(run)


def tool_tax_summary(financial_year: str | None = None) -> dict[str, Any]:
    from learntrade.portfolio.advisor import tax_report

    return _with_state(lambda _s, _d, state: tax_report(state, financial_year))


def tool_portfolio_checks(remember: bool = True) -> dict[str, Any]:
    from learntrade.portfolio.advisor import checks

    return _with_state(lambda store, data_dir, state: checks(store, data_dir, state, remember))


def tool_rebalance_ideas(new_cash: float = 0.0) -> dict[str, Any]:
    from learntrade.portfolio.advisor import rebalance

    return _with_state(lambda _s, _d, state: rebalance(state, max(0.0, float(new_cash))))


def tool_log_decision(symbol: str, action: str, reason: str, price: float | None = None,
                      target: float | None = None, stop: float | None = None,
                      horizon_days: int = 90, date: str | None = None) -> dict[str, Any]:
    from datetime import date as _date

    from learntrade.portfolio import journal

    def run(_store, data_dir, state):
        day = _date.fromisoformat(date) if date else None
        return journal.add(data_dir, state, symbol, action, reason, price, target, stop,
                           horizon_days, day)

    return _with_state(run)


def tool_decision_review() -> dict[str, Any]:
    from learntrade.portfolio import journal

    def run(_store, data_dir, state):
        out = journal.review(data_dir, state)
        out["trades_without_a_note"] = journal.unlogged(data_dir, state)
        return out

    return _with_state(run)


# ── Server ────────────────────────────────────────────────────────────────────

def build_server():
    from mcp.server.mcpserver import MCPServer
    from mcp.types import ToolAnnotations

    @asynccontextmanager
    async def lifespan(_server):
        # The transport already holds the real stdout. From here on, a stray print() inside
        # any library goes to stderr instead of corrupting the protocol stream.
        sys.stdout = sys.stderr
        yield {}

    server = MCPServer("learntrade", instructions=INSTRUCTIONS, lifespan=lifespan, version=_version)
    ro = ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False)

    server.tool(name="status", description="Which markets have data (with the newest price date), "
                "which models are trained, and whether AI research is enabled.", annotations=ro)(tool_status)
    server.tool(name="rank", description="Ranked list of the stocks in one market, strongest first: "
                "expected excess return, chance of beating the market, risk, plus the reliability verdict that "
                "says how well this ranking has worked in testing. market is a MIC like XNSE or XNYS; "
                "horizon is swing_5d (about 1 week), swing_20d (about 1 month) or positional_60d (about 3 months).", annotations=ro)(tool_rank)
    server.tool(name="stock", description="One company: forecast, rank context, key financials "
                "(P/E, ROE, growth), recent headlines and the reliability verdict. symbol may be "
                "'XNSE:TCS' or 'TCS' with market. Stocks outside the list need download=True, which "
                "fetches and caches that stock's prices locally.", annotations=ToolAnnotations(
                    readOnlyHint=False, destructiveHint=False, openWorldHint=True))(tool_stock)
    server.tool(name="reliability", description="How well the model behind a market's ranking did in "
                "testing: verdict, reasons and the numbers (rank IC, untouched final test, stock-list "
                "basis).", annotations=ro)(tool_reliability)
    server.tool(name="portfolio", description="The user's imported holdings: value, profit/loss, "
                "allocation by asset class, sector and company size, concentration, last-year risk of "
                "the current mix, and plain facts worth knowing (e.g. a sector over 30%). Measured, "
                "not predicted.", annotations=ro)(tool_portfolio)
    sync_ann = ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=True,
                               openWorldHint=True)
    server.tool(name="sync_portfolio", description="Save the user's Zerodha holdings, fetched by "
                "the assistant from the Kite MCP server, as LearnTrade's portfolio. Pass the Kite "
                "holdings result as `holdings` and the mutual-fund holdings result as "
                "`mf_holdings` unchanged (optionally `positions` and `trades`). Funds saved "
                "earlier from files are kept unless keep_funds_from_files=False. Downloads prices "
                "for the holdings unless download_prices=False. Returns what changed since the "
                "last save.", annotations=sync_ann)(tool_sync_portfolio)
    server.tool(name="portfolio_history", description="The dated snapshots of the saved portfolio "
                "(value, money invested, number of holdings per day) and the trades recorded from "
                "Kite syncs.", annotations=ro)(tool_portfolio_history)
    writes = ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=False)
    server.tool(name="import_tradebook", description="Add Zerodha Console tradebook files (CSV or "
                "Excel, equity and mutual funds) on this computer to the trade ledger, or a "
                "correction file with the same columns (IPO allotment, transfer). Takes a list of "
                "file paths. Downloads price history back to the first trade unless "
                "download_prices=False.", annotations=ToolAnnotations(
                    readOnlyHint=False, destructiveHint=False, idempotentHint=True,
                    openWorldHint=True))(tool_import_tradebook)
    server.tool(name="performance", description="Returns that account for when money went in and "
                "out (XIRR), the same cash flows into the Nifty 50 and Nifty 500, dividends, and a "
                "weekly value curve. Needs trade history.", annotations=ro)(tool_performance)
    server.tool(name="tax_summary", description="Indian capital gains for a financial year (e.g. "
                "'2026-27', default the current one): realised gains by type, estimated tax, "
                "exemption left, lots about to turn long term and lots at a loss. An estimate.",
                annotations=ro)(tool_tax_summary)
    server.tool(name="portfolio_checks", description="What needs attention today under the user's "
                "own limits, targets and stops, with new items marked.",
                annotations=writes)(tool_portfolio_checks)
    server.tool(name="rebalance_ideas", description="Trims the user's limits and targets imply, "
                "with tax and charges for each sale, and where new_cash (rupees) would go. A "
                "calculation, not a recommendation.", annotations=ro)(tool_rebalance_ideas)
    server.tool(name="log_decision", description="Record why the user bought, added, held, "
                "trimmed, sold or avoided something (action), so it can be scored later. Price "
                "defaults to the stored close on the date.",
                annotations=writes)(tool_log_decision)
    server.tool(name="decision_review", description="Past decisions scored against the Nifty 50 "
                "over the same days, and recent trades with no note.",
                annotations=ro)(tool_decision_review)
    server.tool(name="evaluate", description="Fair out-of-sample comparison of a momentum baseline, ridge, "
                "LightGBM and the ranker on the same stocks, dates and costs. Can take from seconds "
                "to several minutes depending on the number of stocks.", annotations=ro)(tool_evaluate)
    return server


def serve() -> None:
    """Run the MCP server on stdio."""
    logging.basicConfig(level=logging.WARNING, stream=sys.stderr, format="%(message)s")
    try:   # keep the CLI's pretty console silent: stdout belongs to the protocol
        from learntrade.cli import main as cli
        cli.console.quiet = True
    except Exception:
        pass
    build_server().run("stdio")
