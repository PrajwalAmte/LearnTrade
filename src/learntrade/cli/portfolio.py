"""Your portfolio in the terminal: the same answers as the Portfolio and Ask pages."""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

import typer

from learntrade.cli.common import console, data_dir, fail, money, open_store, plain_errors, say, show_log
from learntrade.data.store import PITStore
from learntrade.portfolio import advisor, book, journal, thesis, tradecheck
from learntrade.portfolio.analysis import analyse
from learntrade.portfolio.ghost import ghost
from learntrade.portfolio.moves import explain_move
from learntrade.portfolio.performance import performance
from learntrade.portfolio.state import load_state

app = typer.Typer(help="Your holdings: import, returns, tax, checks and questions.", no_args_is_help=True)


def _with_state(work: Callable[[Any, Path, Any], Any]) -> Any:
    """Run ``work(store, data_dir, state)`` on the saved portfolio."""
    show_log()
    with plain_errors(), open_store() as store:
        return work(store, data_dir(), load_state(store, data_dir()))


def _price_problems(problems: dict[str, str]) -> None:
    for iid, why in problems.items():
        console.print(f"  [yellow]no prices for {iid}:[/] {why}")


# ── Getting your holdings in ──────────────────────────────────────────────────

@app.command("import")
def import_files(
    files: list[Path] = typer.Argument(help="Holdings or tradebook files from your broker (CSV or Excel). "
                                            "Several are combined, e.g. stocks and funds."),
) -> None:
    """Import holdings or trades (Zerodha, Groww and similar) and download their prices."""
    show_log()
    with plain_errors(), open_store() as store:
        d = book.import_portfolio(store, data_dir(), [(f.read_bytes(), f.name) for f in files])
    trades = d.get("trades")
    if trades:
        console.print(f"[green]Trade history: {trades['new']} new trades[/] of {trades['received']} "
                      f"({trades['from']} to {trades['to']}).")
        say([], trades["notes"])
        if not d["holdings"]:
            console.print("Holdings unchanged. `learntrade portfolio performance` shows your returns.")
            return
    for name, columns in d["columns"].items():
        say([], [f"{name}: " + ", ".join(f"{k}={v!r}" for k, v in columns.items())])
    missing = [h["name"] for h in d["holdings"] if not h["id"]]
    console.print(f"[green]Imported {len(d['holdings'])} holdings[/] "
                  f"({len(d['holdings']) - len(missing)} found on NSE/BSE or AMFI).")
    for name in missing:
        console.print(f"  [yellow]not found:[/] {name}")
    say([], [f"skipped: {s}" for s in d["skipped"]])
    _price_problems(d["price_problems"])
    console.print("`learntrade portfolio show` shows the analysis.")


@app.command("sync-kite")
def sync_kite(
    file: Path = typer.Argument(help='JSON with Kite data: {"holdings": [...], "mf_holdings": [...], '
                                     '"positions": {...}, "trades": [...]} (only holdings is required).'),
    drop_file_funds: bool = typer.Option(False, help="Do not keep funds saved earlier from files."),
    offline: bool = typer.Option(False, help="Use saved lookups only and download no prices."),
) -> None:
    """Save holdings from Zerodha Kite (for example saved Kite MCP results) as the portfolio."""
    show_log()
    data = json.loads(file.read_text())
    if isinstance(data, list):
        data = {"holdings": data}

    def save(store: PITStore | None) -> dict[str, Any]:
        return book.sync_kite(store, data_dir(), data.get("holdings"), data.get("mf_holdings"),
                              data.get("positions"), data.get("trades"),
                              keep_funds_from_files=not drop_file_funds, offline=offline)

    with plain_errors():
        if offline:
            d = save(None)
        else:
            with open_store() as store:
                d = save(store)
    console.print(f"[green]Saved {d['holdings']} holdings[/] ({d['from_kite']} from Kite, "
                  f"{len(d['kept_from_files'])} funds kept from earlier files).")
    changes = d["changes"]
    for change in ("new", "closed"):
        for h in changes[change]:
            console.print(f"  {change}: {h['name']}")
    for h in changes["quantity_changed"]:
        console.print(f"  quantity: {h['name']} {h['before']:g} -> {h['after']:g}")
    if d["trades_received"]:
        console.print(f"  trades: {d['trades_new']} new of {d['trades_received']} received")
    say([], d["notes"])
    for name in d["not_found"]:
        console.print(f"  [yellow]not found:[/] {name}")
    _price_problems(d["price_problems"])


@app.command("refresh")
def refresh() -> None:
    """Download the latest prices and NAVs for your saved holdings."""
    show_log()
    with open_store() as store:
        problems = book.refresh_prices(store, data_dir())
    console.print("[green]Prices updated.[/]")
    _price_problems(problems)


# ── What you have ─────────────────────────────────────────────────────────────

@app.command("show")
def show() -> None:
    """Value, spread, profit and risk of your saved holdings."""
    holdings, meta = book.load_holdings(data_dir())
    if not holdings:
        console.print("[yellow]No holdings yet. Run `learntrade portfolio import <file>`.[/]")
        raise typer.Exit(1)
    with open_store() as store:
        d = analyse(store, holdings)
    console.print(f"[bold]Portfolio[/] (imported {meta.get('imported_at', '')[:10]} from "
                  f"{meta.get('source')})")
    if d["prices"]:
        console.print(f"  {d['prices']['text']}" + (" Run `learntrade portfolio refresh`."
                                                   if d["prices"]["stale"] else ""))
    total = d["totals"]
    console.print(f"  Value {money(total['value'])}" + (
        f"   invested {money(total['invested'])}   profit/loss {money(total['pnl'])} "
        f"({total['pnl_pct']:+.1%})" if total["pnl"] is not None else ""))
    for title, key in (("By asset class", "asset_class"), ("Stocks by sector", "sector"),
                       ("Stocks by company size", "size")):
        if d["allocation"][key]:
            console.print(f"\n[bold]{title}[/]")
            for x in d["allocation"][key]:
                console.print(f"  {x['label']:28s} {x['weight']:6.1%}  {money(x['value'])}")
    spread, risk = d["concentration"], d["risk"]
    if spread["largest"]:
        console.print(f"\n[bold]Concentration[/]  largest: {spread['largest']['name']} "
                      f"{spread['largest']['weight']:.0%}   top 5: {spread['top5_weight']:.0%}   "
                      f"behaves like ~{spread['effective_holdings']:.0f} equal holdings")
    if risk:
        console.print(f"[bold]Last year, current mix[/]  return {risk['return_period']:+.1%}   "
                      f"volatility {risk['volatility']:.0%}   worst fall {risk['max_drawdown']:.0%}")
    console.print("\n[bold]Holdings[/]")
    for h in d["holdings"]:
        weight = "   n/a" if h["weight"] is None else f"{h['weight']:6.1%}"
        gain = "       " if h["pnl_pct"] is None else f"{h['pnl_pct']:+7.1%}"
        console.print(f"  {weight}  {gain}  {h['name'][:44]:44s} [dim]{h['asset_class']}[/]")
    if d["worth_knowing"]:
        console.print("\n[bold]Worth knowing[/]")
        say(d["worth_knowing"])
    say([], d["notes"])


@app.command("performance")
def show_performance() -> None:
    """Returns that account for money in and out, compared with the Nifty."""
    d, notes = _with_state(lambda _s, _f, state: (performance(state), state.notes))
    if not d["available"]:
        console.print(f"[yellow]{d['reason']}[/]")
        raise typer.Exit(1)

    def rate(value: float | None) -> str:
        return "n/a" if value is None else f"{value:+.1%} a year"

    console.print(f"[bold]Since {d['since']}[/]  money in {money(d['money_in_net'])}   "
                  f"worth {money(d['value'])}   gain {money(d['gain'])}")
    console.print(f"  Your return {rate(d['xirr'])} "
                  f"({rate(d['xirr_with_dividends'])} with estimated dividends)")
    for b in d["benchmarks"]:
        console.print(f"  Same money in {b['name']}: {money(b['value'])}, {rate(b['xirr'])}. "
                      f"You are {money(b['you_minus_index'])} against it.")
    for x in d["excluded"]:
        console.print(f"  [yellow]left out:[/] {x['name']} ({x['why']})")
    say([], d["notes"] + notes)


@app.command("tax")
def tax(fy: str | None = typer.Option(None, help="Financial year, e.g. 2026-27 (default: this one)")) -> None:
    """A year's capital gains, estimated tax and lots worth knowing about."""
    d = _with_state(lambda _s, _f, state: advisor.tax_report(state, fy))
    console.print(f"[bold]FY {d['financial_year']}[/]  {d['sales']} sales   estimated tax "
                  f"{money(d['estimated_tax'])}   exemption left {money(d['exemption_left'])}")
    names = {"st_equity": "Short-term equity", "lt_equity": "Long-term equity",
             "st_slab": "Short-term, at slab", "lt_other": "Long-term, other",
             "intraday": "Intraday", "unknown": "Unclassified"}
    for kind, gain in d["gains"].items():
        console.print(f"  {names.get(kind, kind):24s} {money(gain)}")
    say([], [f"{x['name']}: {x['quantity']:g} units turn long term on {x['long_term_on']} "
             f"(gain {money(x['gain'])})" for x in d["turning_long_term_soon"]])
    say([], [f"{x['name']}: unrealised loss {money(-x['unrealised_loss'])}" for x in d["lots_at_a_loss"]])
    say([], d["notes"])


@app.command("check")
def check() -> None:
    """What needs attention under your own limits, targets and stops."""
    d = _with_state(lambda store, folder, state: advisor.checks(store, folder, state, remember=True))
    if not d["items"]:
        console.print("[green]Nothing needs attention.[/]")
    colour = {"act": "red", "watch": "yellow", "info": "dim"}
    for i in d["items"]:
        console.print(f"  {'[bold]NEW[/] ' if i['new'] else ''}[{colour[i['level']]}]{i['level']:5s}[/] "
                      f"{i['message']}")
    say([], d["notes"])


@app.command("rebalance")
def rebalance(new_cash: float = typer.Option(0.0, help="Money you plan to add, in rupees")) -> None:
    """What your limits and targets imply, with the tax and charges of each sale."""
    d = _with_state(lambda _s, _f, state: advisor.rebalance(state, max(0.0, new_cash)))
    for s in d["sells"]:
        console.print(f"  sell {s['quantity']:g} {s['name']} (~{money(s['value'])}): {'; '.join(s['why'])}. "
                      f"Extra tax {money(s['estimated_extra_tax'])}, "
                      f"charges {money(s['estimated_charges'])}.")
    for b in d["buys"]:
        console.print(f"  add {money(b['amount'])} to {b['asset_class']}")
    say([], d["notes"])


# ── Before you trade ──────────────────────────────────────────────────────────

@app.command("before-buying")
def before_buying(
    symbol: str = typer.Argument(help="Stock or ETF, for example TCS"),
    amount: float = typer.Argument(help="Rupees you would put in"),
) -> None:
    """What a purchase would do to your whole portfolio: size, overlap and limits."""
    d = _with_state(lambda store, folder, state: tradecheck.check_buy(
        store, folder, state, symbol, amount, download=True))
    console.print(d["name"], style="bold", markup=False)
    say(d["facts"], d["notes"])


@app.command("before-selling")
def before_selling(
    symbol: str = typer.Argument(help="Something you hold"),
    quantity: float | None = typer.Argument(None, help="How many (default: all)"),
) -> None:
    """Tax, charges, the price of waiting and your own reason for owning it."""
    d = _with_state(lambda store, folder, state: tradecheck.check_sell(
        store, folder, state, symbol, quantity))
    console.print(d["name"], style="bold", markup=False)
    say(d["facts"], d["notes"])


@app.command("why")
def why(
    symbol: str = typer.Argument(help="Stock, for example TCS"),
    days: int = typer.Option(30, help="How far back to look"),
) -> None:
    """Why a price moved: the market's part, the stock's own part, events and headlines."""
    d = _with_state(lambda store, folder, state:
                    explain_move(store, folder, state, symbol, days, download=True))
    say(d["facts"] + [f"{e['date']}  {e['event']}" for e in d["events"]])
    if d["headlines"]:
        console.print("Headlines (possible causes, not proof)", style="bold")
    say([f"{h['date']}  {h['title']}" for h in d["headlines"]], d["notes"])


@app.command("room")
def room() -> None:
    """How much more each stock could take before one of your limits is hit."""
    d = _with_state(lambda _s, _f, state: tradecheck.room_to_add(state))
    say([f"{x['name']}: " + ("no limit applies" if x["room"] is None else
                             f"{money(x['room'])} before {x['held_back_by']}" if x["room"] else
                             f"none, it is at {x['held_back_by']}") for x in d["stocks"]], d["notes"])


@app.command("waiting")
def waiting() -> None:
    """Shares close to long-term tax: what waiting saves, and the fall that would undo it."""
    d = _with_state(lambda _s, _f, state: tradecheck.price_of_waiting(state))
    say([f"{x['name']}, {x['quantity']:g} bought {x['bought']}: wait {x['days_to_wait']} days to save "
         f"{money(x['saved_by_waiting'])}, unless it falls more than {x['break_even_fall']:.1%} first"
         for x in d["lots"]], d["notes"])


@app.command("ask")
def ask_question(
    question: str = typer.Argument(help="For example: 'can I sell TCS?'"),
    using: str | None = typer.Option(None, help="claude or codex (default: the one installed)"),
    brief: bool = typer.Option(False, "--brief", help="Skip the explanations of terms"),
) -> None:
    """Ask about your portfolio in plain words, answered by your own Claude Code or Codex."""
    import asyncio

    from learntrade.ask import ASSISTANTS, ask, find

    show_log("ERROR")
    who = using or next((name for name in ASSISTANTS if find(name)), None)
    if who is None:
        fail("Install Claude Code or Codex and sign in to it first: "
             + ", ".join(a.website for a in ASSISTANTS.values()))
    if who not in ASSISTANTS:
        fail(f"Unknown AI tool '{using}'. Use claude or codex.")
    say([], [f"Your question and the figures needed to answer it go to {ASSISTANTS[who].maker}, under your "
             f"own {ASSISTANTS[who].name} account."])

    async def answered() -> bool:
        async for event in ask(question, data_dir(), who, level="experienced" if brief else "beginner"):
            if event["type"] == "doing":
                say([], [event["text"] + "..."])
            elif event["type"] == "answer":
                console.print("\n" + event["text"].replace("**", ""), markup=False, highlight=False)
                return True
            elif event["type"] == "error":
                console.print(event["message"], style="red", markup=False)
        return False

    if not asyncio.run(answered()):
        raise typer.Exit(1)


# ── Your reasons and decisions ────────────────────────────────────────────────

@app.command("because")
def because(
    symbol: str = typer.Argument(help="Something you own, for example TCS"),
    why: str = typer.Argument(help="Why you own it, in quotes"),
    wrong_if: list[str] = typer.Option(
        [], help="What would prove you wrong, for example 'sales_growth below 20'. Repeatable. "
                 "Percentages are whole numbers."),
    watch_for: str | None = typer.Option(None, help="Something no number shows"),
) -> None:
    """Write down why you own something, so you are told when the reason breaks."""
    conditions = []
    for text in wrong_if:
        parts = text.split()
        if len(parts) != 3:
            fail(f"Write a condition as 'sales_growth below 20', not '{text}'. Measures: "
                 + ", ".join(thesis.METRICS))
        conditions.append(dict(zip(("metric", "op", "value"), parts, strict=True)))
    d = _with_state(lambda store, folder, state: thesis.add(
        store, folder, state, symbol, why, conditions, watch_for))
    console.print(f"Saved for {d['name']}.", markup=False)
    say([c["text"] for c in d["conditions"]])


@app.command("reasons")
def reasons() -> None:
    """Why you own things, and which of those reasons no longer hold."""
    d = _with_state(thesis.review)
    for t in d["theses"]:
        console.print(f"{t['name']} ({t['status']}, id {t['id']}): {t['why']}", style="bold",
                      markup=False, highlight=False)
        say([c["text"] for c in t["conditions"]])
    without = [x["name"] for x in d["stocks_without_one"]]
    if without:
        say([], ["No reason written down for: " + ", ".join(without) + ". Add one with "
                 "`learntrade portfolio because`."])


@app.command("decide")
def decide(
    symbol: str = typer.Argument(help="Symbol, or part of a fund's name"),
    action: str = typer.Argument(help="buy, add, hold, trim, sell or avoid"),
    reason: str = typer.Argument(help="Why. This is what you will look back at."),
    price: float | None = typer.Option(None, help="Price (default: the stored close)"),
    target: float | None = typer.Option(None),
    stop: float | None = typer.Option(None),
    days: int = typer.Option(90, help="Judge the decision over this many days"),
    on: str | None = typer.Option(None, help="Date YYYY-MM-DD (default: today)"),
) -> None:
    """Record a decision and why you made it."""
    d = _with_state(lambda _s, folder, state: journal.add(
        folder, state, symbol, action, reason, price, target, stop, days,
        date.fromisoformat(on) if on else None))
    console.print(f"[green]Recorded[/] {d['action']} {d['name']} at {d['price']:,.2f}.")


@app.command("review")
def review() -> None:
    """How your recorded decisions have turned out, against the Nifty 50."""
    d, missing = _with_state(lambda _s, folder, state: (journal.review(folder, state),
                                                        journal.unlogged(folder, state)))
    for x in d["decisions"]:
        against = x["versus_nifty50"]
        console.print(f"  {x['date']} {x['action']:5s} {x['name'][:30]:30s} {x['outcome']}"
                      + ("" if against is None else f" ({against:+.1%} vs Nifty)")
                      + (f", {x['level']}" if x["level"] else ""))
    for action, score in d["by_action"].items():
        console.print(f"[bold]{action}[/]: {score['helped']} of {score['scored']} helped")
    say([], [d["note"]] if d["note"] else [])
    for t in missing:
        console.print(f"  [yellow]no note:[/] {t['side']} {t['name']} on {t['day']}")


@app.command("ghost")
def show_ghost() -> None:
    """You against the you who did nothing: what each trading habit cost or earned."""
    d = _with_state(lambda _s, _f, state: ghost(state))
    if not d["available"]:
        console.print(d["reason"], markup=False)
        return
    say([h["sentence"] for h in d["habits"]], d["notes"])
