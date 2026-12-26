"""What every command uses: the console, the data folder and file, dates, and errors in one plain line."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import NoReturn

import typer
from rich.console import Console
from rich.logging import RichHandler

from learntrade.core.config import get_config
from learntrade.data.store import PITStore
from learntrade.portfolio.state import rupees

console = Console()


def show_log(level: str = "WARNING") -> None:
    logging.basicConfig(level=level, format="%(message)s", force=True,
                        handlers=[RichHandler(console=console, markup=True, rich_tracebacks=True)])


def fail(message: object) -> NoReturn:
    console.print(str(message), style="red", markup=False)
    raise typer.Exit(1)


@contextmanager
def plain_errors() -> Iterator[None]:
    """A mistake in what was typed is shown as one line, not as a traceback."""
    try:
        yield
    except ValueError as exc:
        fail(exc)


def data_dir() -> Path:
    return get_config().workspace.data_dir


def open_store() -> PITStore:
    return PITStore(data_dir())


def one_market(market: str | None) -> str:
    """The market asked for, else the first one enabled in the settings."""
    return (market or get_config().markets_enabled[0]).upper()


def now() -> datetime:
    return datetime.now(tz=UTC)


def day(text: str) -> datetime:
    try:
        return datetime.strptime(text, "%Y-%m-%d").replace(tzinfo=UTC)
    except ValueError:
        fail(f"Write the date as YYYY-MM-DD, not {text!r}.")


def split(text: str) -> list[str]:
    """The parts of a comma-separated option."""
    return [part.strip() for part in text.split(",") if part.strip()]


def money(value: float | None) -> str:
    return "n/a" if value is None else rupees(value)


def say(lines: list[str], notes: list[str] | None = None) -> None:
    """Sentences as bullets, notes dimmed. Printed as they are: names may contain square brackets."""
    for line in lines:
        console.print(f"  • {line}", markup=False, highlight=False)
    for note in notes or []:
        console.print(f"  {note}", style="dim", markup=False, highlight=False)
