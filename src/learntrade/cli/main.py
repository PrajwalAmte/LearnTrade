"""
The ``learntrade`` command. Each group of commands has its own file next to this one.

The web page runs these same commands in the background (see ``learntrade.api.jobs``).
"""

from __future__ import annotations

import os
from pathlib import Path

import typer

from learntrade.cli import data, portfolio, stocks
from learntrade.cli.common import console, data_dir, open_store, show_log

app = typer.Typer(name="learntrade", no_args_is_help=True, pretty_exceptions_enable=False,
                  help="Your stock portfolio, on your own computer. LearnTrade never trades.")
app.add_typer(stocks.app)
app.add_typer(portfolio.app, name="portfolio")
app.add_typer(data.data_app, name="data")
app.add_typer(data.news_app, name="news")
app.add_typer(data.universe_app, name="universe")
app.add_typer(data.market_app, name="market")
app.add_typer(stocks.zones_app, name="zones")


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", help="Address to listen on"),
    port: int = typer.Option(8787, help="Port"),
    open_browser: bool = typer.Option(False, "--open", help="Open the page in your browser"),
    log_level: str = typer.Option("info", help="How much the server writes to the terminal"),
) -> None:
    """Start the web page."""
    import threading
    import webbrowser

    import uvicorn

    show_log(log_level.upper())
    address = f"http://{host}:{port}"
    console.print(f"[bold green]LearnTrade[/] starting at {address}")
    if open_browser:
        threading.Timer(1.5, lambda: webbrowser.open(address)).start()
    uvicorn.run("learntrade.api.app:app", host=host, port=port, log_level=log_level)


@app.command()
def mcp(
    folder: Path | None = typer.Option(
        None, "--data-dir", help="Your LearnTrade data folder (default: ./data or LEARNTRADE_DATA_DIR)"),
    ask_only: bool = typer.Option(
        False, "--ask-only", help="Leave out every tool that changes your portfolio or notes"),
) -> None:
    """Let Claude Code, Codex and other AI tools use LearnTrade (an MCP server over stdio)."""
    if folder:
        os.environ["LEARNTRADE_DATA_DIR"] = str(folder.expanduser().resolve())
    from learntrade.mcp_server import serve as serve_tools

    serve_tools(ask_only)


@app.command()
def demo(days: int = typer.Option(600, help="Trading days of made-up history")) -> None:
    """Create made-up data (50 invented stocks and a sample portfolio) to try LearnTrade offline."""
    from learntrade.setup.demo import generate_demo_data, generate_demo_extras

    show_log("INFO")
    with open_store() as store:
        n = generate_demo_data(store, "XNYS", n_days=days)
        generate_demo_extras(store, data_dir())
    console.print(f"[green]✓[/] Created {n} fake price points for 50 made-up stocks (market XNYS), "
                  "with sample financials, headlines, analyst numbers and a sample portfolio.")


@app.command()
def doctor() -> None:
    """Find common setup problems and how to fix them."""
    from learntrade.setup.doctor import run_doctor

    marks = {"error": "[red]✗[/]", "warning": "[yellow]![/]", "ok": "[green]✓[/]"}
    findings = run_doctor()
    for f in findings:
        console.print(f"{marks[f.level]} {f.message}")
        if f.fix:
            console.print(f"    Fix: {f.fix}", style="dim", markup=False)
    if any(f.level == "error" for f in findings):
        raise typer.Exit(1)


if __name__ == "__main__":
    app()
