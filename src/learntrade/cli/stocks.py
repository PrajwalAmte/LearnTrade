"""The stock commands: train a model, rank a market, look at one stock, and test how well it all works."""

from __future__ import annotations

import json
from pathlib import Path

import typer

from learntrade import stocks
from learntrade.cli.common import (
    console,
    data_dir,
    day,
    fail,
    now,
    one_market,
    open_store,
    plain_errors,
    say,
    show_log,
    split,
)
from learntrade.core.config import get_config
from learntrade.core.errors import friendly_error
from learntrade.core.types import InstrumentId
from learntrade.quant.models import get_model
from learntrade.quant.reliability import assess_reliability

app = typer.Typer()
zones_app = typer.Typer(help="Buy and sell zones.", no_args_is_help=True)
REPORTS = Path("research/reports")

MARKET = typer.Option(None, help="Market, e.g. XNSE (default: the first one enabled in your settings)")
HORIZON = typer.Option("swing_20d",
                       help="swing_5d (1 week), swing_20d (1 month) or positional_60d (3 months)")
MODEL = typer.Option("ridge", help="ridge, lgbm or lgbm_rank")
SINCE = typer.Option("2015-01-01", help="Use data from this date (YYYY-MM-DD)")
HOLDOUT = typer.Option(120, help="Most recent trading days kept apart as the final test")


@app.command()
def train(
    horizon: str = HORIZON, market: str | None = typer.Option(None, help="One market only, e.g. XNSE"),
    since: str = SINCE, model: str = MODEL,
    n_splits: int = typer.Option(5, help="How many periods to test on, each after its training data"),
    holdout_days: int = HOLDOUT,
) -> None:
    """Train a model on the stored prices and say how far it can be trusted."""
    from learntrade.quant.trainer import QuantTrainer

    show_log("INFO")
    start, failed = day(since), False
    with plain_errors():
        kind = get_model(model)
    with open_store() as store:
        for mic in [market.upper()] if market else get_config().markets_enabled:
            console.print(f"[bold]Training {model} for {mic} {horizon}…[/]")
            try:
                result = QuantTrainer(store, horizon, kind, n_splits, holdout_days=holdout_days,
                                      artifacts_dir=data_dir() / "models").train(mic, start, now())
            except Exception as exc:
                failed = True
                console.print(f"✗ {mic}: {friendly_error(exc)}", style="red", markup=False)
                continue
            console.print(f"[green]✓[/] {result.summary()}")
            final = result.report.get("holdout")
            if final:
                low, high = final["rank_ic_ci"]
                console.print(f"  Final test ({final['start']} to {final['end']}, {final['n_days']} days): "
                              f"rank IC {final['rank_ic_mean']:+.3f}, 95% range {low:+.3f} to {high:+.3f}")
            verdict = assess_reliability(result.report)
            console.print(f"  [bold]Verdict:[/] {verdict['headline']}")
            say(verdict["reasons"])
    if failed:
        raise typer.Exit(1)


@app.command()
def rank(
    market: str | None = MARKET, top: int = typer.Option(20, help="How many stocks to show"),
    horizon: str = HORIZON, model: str = MODEL,
) -> None:
    """Rank a market's stock list, strongest first."""
    show_log()
    with plain_errors(), open_store() as store:
        d = stocks.ranked(store, data_dir(), one_market(market), horizon, model)
    if not d["ready"]:
        fail(d["reason"])
    console.print(f"[bold]Top {min(top, d['count'])} of {d['count']}, {d['market']}, "
                  f"{d['horizon_label']}[/] [dim]({d['source']})[/]")
    for r in d["rows"][:top]:
        forecast = ("" if d["gated"] else
                    f"expected {r['expected_return']:+.2%}  chance to beat the market {r['p_up']:.0%}  ")
        console.print(f"  {r['rank']:3d}. {r['instrument']:20s} {forecast}volatility {r['risk']:.0%}")
    if d["gated"]:
        console.print(d["gate_note"], style="yellow")


@app.command()
def analyze(
    instrument: str = typer.Argument(help="For example XNSE:TCS"), horizon: str = HORIZON, model: str = MODEL,
) -> None:
    """Show the forecast, usual swing and news for one stock."""
    show_log()
    with plain_errors():
        d = stocks.one_stock(open_store, data_dir(), InstrumentId(instrument), horizon, model)
    console.print(f"[bold]{d['instrument']}[/] {d['name'] or ''}, {d['horizon_label']} "
                  f"[dim]({d['source']})[/]")
    if d["gated"]:
        console.print(f"  {d['gate_note']}", style="yellow", markup=False)
    else:
        console.print(f"  Expected against the market: [bold]{d['expected_return']:+.2%}[/], "
                      f"chance to beat it {d['p_up']:.0%}")
        if d["outside"]:
            console.print(f"  Would rank {d['outside']['would_rank']} of {d['outside']['of']} in your list")
    if d["low"] is not None:
        console.print(f"  Usual range against the market: {d['low']:+.1%} to {d['high']:+.1%}   "
                      f"volatility {d['risk']:.0%}")
    for period, call in ((d["signals"] or {}).get("horizons") or {}).items():
        console.print(f"  {period.capitalize()}: {call['position']}. {call['levels'] or ''}")
    console.print("\n[bold]Recent news[/]")
    say(d["news"] or ["None stored. `learntrade news pull` fetches headlines."])


# ── Testing ───────────────────────────────────────────────────────────────────

@zones_app.command("test")
def zones_test(
    market: str | None = MARKET,
    years: int = typer.Option(8, help="How many years of the stored prices to test on"),
) -> None:
    """Test the buy and sell zone rules on past prices and save their record."""
    from learntrade.quant import zone_backtest
    from learntrade.quant.zones import HORIZON_LABELS

    show_log()
    today = now()
    with plain_errors(), open_store() as store:
        d = zone_backtest.run(store, one_market(market), data_dir(), today,
                              today.replace(year=today.year - years))
    console.print(f"[bold]Zone rules, {d['market']}[/]: {d['stocks']} stocks, "
                  f"{d['data_from']} to {d['data_through']}")
    for horizon, rules in d["rules"].items():
        console.print(f"\n[bold]{HORIZON_LABELS[horizon]}[/]")
        for r in rules.values():
            console.print(f"  {r['text']:46s} {r['cases']:>6} cases  " + (
                "(too few)" if r.get("hit_rate") is None else
                f"hit {r['hit_rate']:.0%} vs {r['baseline']:.0%}  edge {r['edge']:+.2%}  t {r['t']}  "
                f"({r['evidence']})"))
    console.print("\nHit = beat the index (sell rules: lagged it) over the horizon, against an ordinary "
                  "day for the same stocks.", style="dim")


@app.command()
def evaluate(
    market: str | None = MARKET, horizon: str = HORIZON, since: str = SINCE, holdout_days: int = HOLDOUT,
    top_n: int = typer.Option(10, help="How many stocks the simulated portfolio holds"),
) -> None:
    """Compare every model with plain momentum on days none of them has seen."""
    from learntrade.backtest.evaluation import run_evaluation, to_markdown

    show_log()
    with plain_errors(), open_store() as store, console.status("Training and testing…"):
        result = run_evaluation(store, one_market(market), horizon, day(since), holdout_days, top_n=top_n)
    if not result.candidates:
        fail("Nothing could be evaluated. " + " ".join(result.notes))
    _save_report(f"{result.market}_{horizon}_evaluation", to_markdown(result))


@app.command()
def sweep(
    market: str | None = MARKET,
    since: str = typer.Option("2019-01-01", help="Use data from this date (YYYY-MM-DD)"),
    horizons: str = typer.Option("swing_20d,positional_60d", help="Comma-separated horizons"),
    features: str = typer.Option("price,price+fund", help="Comma-separated: price, price+fund"),
    models: str = typer.Option("ridge", help="Comma-separated: ridge, lgbm, lgbm_rank"),
    groups: str = typer.Option(
        "all", help="Comma-separated: all (the whole list), or members of your list that are in "
                    "NIFTY100, NIFTYMIDCAP150 or NIFTYSMALLCAP250"),
    holdout_days: int = HOLDOUT,
) -> None:
    """Test many set-ups against one fixed rule, and say how many would pass by luck."""
    from learntrade.backtest.sweep import run_sweep, to_markdown
    from learntrade.data.index_history import SUPPORTED, fetch_index

    show_log()
    with plain_errors():
        kinds = {name: get_model(name) for name in split(models)}
        members: dict[str, set[str] | None] = {}
        for group in split(groups.upper()):
            if group == "ALL":
                members["Whole list"] = None
            elif group in SUPPORTED:
                members[SUPPORTED[group][1]] = {symbol for symbol, _joined in fetch_index(group)[1]}
            else:
                fail(f"Unknown group {group!r}. Use all or one of {', '.join(SUPPORTED)}.")
        with open_store() as store, console.status("Training and testing every set-up…"):
            result = run_sweep(store, one_market(market), day(since), now(), members, split(horizons),
                               split(features), kinds, holdout_days)
    path = _save_report(f"{result.market}_sweep", to_markdown(result))
    path.with_suffix(".json").write_text(json.dumps(result.to_dict(), indent=2, default=str))


def _save_report(name: str, text: str) -> Path:
    REPORTS.mkdir(parents=True, exist_ok=True)
    path = REPORTS / f"{now():%Y%m%d_%H%M%S}_{name}.md"
    path.write_text(text)
    console.print(text, markup=False)
    console.print(f"Saved to {path}", style="cyan", markup=False)
    return path
