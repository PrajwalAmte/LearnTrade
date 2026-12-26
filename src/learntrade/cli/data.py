"""Getting data in: prices and financials, news, stock lists, and the settings of each market."""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path

import typer

from learntrade.cli.common import (
    console,
    data_dir,
    day,
    fail,
    now,
    open_store,
    plain_errors,
    say,
    show_log,
    split,
)
from learntrade.core.config import get_config
from learntrade.core.types import InstrumentId, Observation
from learntrade.data.checks import run_all_checks
from learntrade.data.engine import DataEngine, PullSummary
from learntrade.data.index_history import fetch_index
from learntrade.data.news import NewsStore, recent_headlines
from learntrade.data.universe import Snapshot, import_csv, save_snapshots, snapshots_from_added_dates
from learntrade.markets import loader
from learntrade.portfolio.book import load_holdings

data_app = typer.Typer(help="Prices and company financials.", no_args_is_help=True)
news_app = typer.Typer(help="News headlines.", no_args_is_help=True)
universe_app = typer.Typer(help="Your stock lists.", no_args_is_help=True)
market_app = typer.Typer(help="Costs, currency and trading days of each market.", no_args_is_help=True)


def _markets(market: str | None) -> list[str]:
    return [market.upper()] if market else get_config().markets_enabled


def _print_pull(summary: PullSummary) -> None:
    for r in summary.results:
        mark = "[green]✓[/]" if r.success else "[red]✗[/]"
        console.print(f"  {mark} {r.provider_id:10} {r.capability:18} {r.market:6} "
                      f"{r.observations_added:>8} new  {r.duration_seconds:.1f}s")
        if r.error:
            console.print(f"      {r.error[:200]}", style="dim", markup=False)


# ── Prices and financials ─────────────────────────────────────────────────────

@data_app.command("pull")
def data_pull(
    since: str = typer.Option("2015-01-01", help="Start date YYYY-MM-DD"),
    until: str | None = typer.Option(None, help="End date YYYY-MM-DD (default: today)"),
    market: str | None = typer.Option(None, help="One market only, e.g. XNSE"),
    capabilities: str = typer.Option(
        "bars_daily", help="Comma-separated: bars_daily (prices), fundamentals, corporate_actions"),
) -> None:
    """Download prices, company financials, dividends and splits for your stock lists."""
    show_log("INFO")
    with open_store() as store, console.status("Downloading…"):
        summary = DataEngine(get_config(), store).pull(
            day(since), day(until) if until else now(), _markets(market), set(split(capabilities)))
    console.print(f"[bold green]Done.[/] {summary.total_added} new data points.")
    _print_pull(summary)


@data_app.command("check")
def data_check(
    market: str | None = typer.Option(None, help="One market only, e.g. XNSE"),
    since: str = typer.Option("2015-01-01", help="Start date YYYY-MM-DD"),
) -> None:
    """Look for gaps, duplicates and suspicious jumps in the stored prices."""
    show_log()
    start, today, wrong = day(since), now(), False
    with open_store() as store:
        console.print(f"{store.count():,} data points stored")
        for mic in _markets(market):
            bars = store.query_bars(store.get_universe(mic, today), as_of=today, since=start)
            issues = run_all_checks(bars, today, mic, start, today)
            console.print(f"\n[bold]{mic}[/]" + ("" if issues else "  [green]all checks passed[/]"))
            for i in issues:
                wrong |= i.severity == "error"
                console.print(f"  [{'red' if i.severity == 'error' else 'yellow'}]{i.severity}[/] "
                              f"{i.check}: {i.message}")
    if wrong:
        raise typer.Exit(1)


# ── News ──────────────────────────────────────────────────────────────────────

@news_app.command("pull")
def news_pull(
    market: str | None = typer.Option(None, help="One market only, e.g. XNSE"),
    days: int = typer.Option(7, help="How many days back to fetch"),
    portfolio: bool = typer.Option(False, "--portfolio", help="Only the stocks in your saved portfolio"),
) -> None:
    """Fetch headlines (and broker calls) for your stock list and portfolio."""
    show_log("INFO")
    today = now()
    since = today - timedelta(days=days)
    wanted = {InstrumentId(h.id) for h in load_holdings(data_dir())[0]
              if h.id and h.kind in ("stock", "etf")}
    if portfolio and not wanted:
        console.print("[yellow]No portfolio holdings saved yet.[/]")
        return
    markets = sorted({i.mic for i in wanted}) if portfolio else _markets(market)
    with open_store() as store:
        if not portfolio:
            wanted.update(i for mic in markets for i in store.get_universe_union(mic, today))
        _print_pull(DataEngine(get_config(), store).pull(since, today, markets, {"news"}, wanted))
        found = store.query_observations(as_of=today, since=since, kind="news")
    articles = [
        Observation(instrument_id=r["instrument_id"], source_id=r["source_id"], kind="news",
                    event_time=r["event_time"], available_at=r["available_at"],
                    payload=json.loads(r["payload"]))
        for r in found.iter_rows(named=True)]
    with NewsStore(data_dir()) as news:
        console.print(f"[green]✓[/] {news.add(articles)} new articles ({news.count()} stored)")


@news_app.command("show")
def news_show(
    instrument: str = typer.Argument(help="For example XNSE:RELIANCE"),
    days: int = typer.Option(14, help="How many days back to look"),
) -> None:
    """Show the stored headlines for one stock."""
    headlines = recent_headlines(data_dir(), instrument.upper(), now(), days=days, limit=30)
    say(headlines or [f"No stored news for {instrument} in the last {days} days. "
                      "`learntrade news pull` fetches headlines."])


# ── Stock lists ───────────────────────────────────────────────────────────────

@universe_app.command("import")
def universe_import(
    file: Path = typer.Argument(help="CSV file with a column of symbols"),
    mic: str = typer.Option(..., help="Market, e.g. XNSE"),
    symbol_column: str = typer.Option("symbol", help="Name of the column with the symbols"),
    date_column: str | None = typer.Option(
        None, help="Membership history: each row = 'this symbol was in the index on this date'"),
    added_column: str | None = typer.Option(
        None, help="Join dates: each row = 'this symbol joined the index on this date'"),
    since: str | None = typer.Option(
        None, help="With --added-column: merge join dates before this date (YYYY-MM-DD)"),
) -> None:
    """Save a market's stock list from a CSV file (a plain list, a history, or join dates)."""
    show_log("INFO")
    with plain_errors(), open_store() as store:
        n = import_csv(store, mic.upper(), file, symbol_column, date_column, added_column,
                       day(since) if since else None)
    console.print(f"[green]Imported the stock list for {mic.upper()}[/] ({n} snapshot(s))")


@universe_app.command("fetch-index")
def universe_fetch_index(
    index: str = typer.Argument(help="SP500 (with join dates), NIFTY500, NIFTY100, NIFTYMIDCAP150 or "
                                     "NIFTYSMALLCAP250 (today's members)"),
    since: str = typer.Option("2015-01-01", help="Start of your data YYYY-MM-DD"),
    role: str = typer.Option(
        "list", help="list = this index IS your stock list; model = the market's model learns from it "
                     "while your own list stays separate"),
) -> None:
    """Download an index's members as a stock list, with their join dates where they are published."""
    show_log("INFO")
    if role not in ("list", "model"):
        fail("--role must be list or model.")
    start = day(since)
    try:
        mic, rows = fetch_index(index)
    except Exception as exc:
        fail(exc)
    dated = any(joined for _symbol, joined in rows)
    # Without join dates: today's members, stamped now, so that a later download replaces them.
    snapshots: list[Snapshot] = (snapshots_from_added_dates(dict(rows), start) if dated
                                 else [(now(), sorted({symbol for symbol, _joined in rows}))])
    with open_store() as store:
        save_snapshots(store, mic, snapshots, f"index:{index.upper()}", for_model=role == "model")
    console.print(f"[green]Imported {index.upper()} for {mic}[/]: {len(rows)} members" + (
        f", {sum(1 for _s, joined in rows if joined and joined > start)} joined after {since}."
        if dated else " (today's list)."))
    console.print(
        "Tests on the past use each company from the day it joined. Companies that have left the index "
        "are missing; a membership history CSV with --date-column can add them." if dated else
        "Only today's members are published, so tests on the past use today's list. Companies that left "
        "the index are missing.", style="dim")


@universe_app.command("list")
def universe_list(mic: str = typer.Option(..., help="Market, e.g. XNSE")) -> None:
    """Show a market's stock list."""
    mic = mic.upper()
    with open_store() as store:
        ids = sorted(store.get_universe(mic, now()))
    if not ids:
        console.print(f"[yellow]No stock list for {mic}.[/] Add one with `learntrade universe import`.")
        return
    console.print(f"[bold]{len(ids)} stocks in the {mic} list[/]")
    for iid in ids[:50]:
        console.print(f"  {iid}")
    if len(ids) > 50:
        console.print(f"  … and {len(ids) - 50} more")


# ── Markets ───────────────────────────────────────────────────────────────────

@market_app.command("list")
def market_list() -> None:
    """List the markets LearnTrade knows."""
    for mic in loader.list_packs():
        console.print(f"  {mic}  {loader.get_pack(mic).name}")


@market_app.command("validate")
def market_validate(
    mic: str | None = typer.Argument(None, help="One market (default: all)"),
) -> None:
    """Check that the market files can be read."""
    problems = {m: loader.check_pack(m) for m in ([mic.upper()] if mic else loader.list_packs())}
    for m, problem in problems.items():
        console.print(f"[red]✗[/] {m}" if problem else f"[green]✓[/] {m}")
        if problem:
            console.print(f"    {problem}", markup=False)
    if any(problems.values()):
        raise typer.Exit(1)


@market_app.command("new")
def market_new(mic: str = typer.Option(..., help="The exchange's four-letter MIC code")) -> None:
    """Create the file for a new market, to fill in with its costs and trading days."""
    mic = mic.upper()
    target = loader.MARKETS_DIR / f"{mic}.yaml"
    if target.exists():
        fail(f"{target} already exists.")
    generic = (loader.MARKETS_DIR / "generic.yaml").read_text(encoding="utf-8")
    settings = [line for line in generic.splitlines() if not line.startswith("# Used for any exchange")]
    target.write_text("\n".join(settings).replace("mic: GENERIC", f"mic: {mic}") + "\n", encoding="utf-8")
    console.print(f"[green]Created {target}[/]. Fill in its name, costs and calendar, then run "
                  f"`learntrade market validate {mic}`.")
