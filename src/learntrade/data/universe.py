"""
Stock lists: which stocks belong to a market's list, and since when.

A plain list says who is in it today. A dated history (an index's members over time) says who was in it
on each past date, so tests on the past use the stocks of that time, not today's survivors.
"""

from __future__ import annotations

import csv
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import polars as pl

from learntrade.core.types import Observation

if TYPE_CHECKING:
    from learntrade.data.store import PITStore

Snapshot = tuple[datetime, list[str]]             # who was in the list from this date on


def save_snapshots(store: PITStore, mic: str, snapshots: list[Snapshot], source: str,
                   for_model: bool = False) -> int:
    """Store a list (one snapshot) or a dated history. It replaces the market's earlier list.
    ``for_model``: the stocks the market's model learns from, kept apart from the user's own list."""
    role = {"role": "model"} if for_model else {}
    return store.ingest([
        Observation(instrument_id=None, source_id=source, kind="universe", event_time=at, available_at=at,
                    payload={"mic": mic, "members": members, **role})
        for at, members in snapshots])


def save_list(store: PITStore, mic: str, symbols: list[str], at: datetime | None = None) -> None:
    """Store a plain list of symbols as the market's stock list."""
    save_snapshots(store, mic, [(at or datetime.now(tz=UTC), [s.upper() for s in symbols])], "explicit")


def import_csv(store: PITStore, mic: str, path: Path, symbol_column: str = "symbol",
               date_column: str | None = None, added_column: str | None = None,
               collapse_before: datetime | None = None) -> int:
    """
    Read a stock list from a CSV file. Returns the number of snapshots saved.

    ``date_column``: each row says "this symbol was in the list on this date" (a membership history).
    ``added_column``: each row says "this symbol joined on this date".
    """
    with path.open(newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        for column in filter(None, (symbol_column, date_column, added_column)):
            if column not in (reader.fieldnames or []):
                raise ValueError(f"{path.name} has no column called {column!r}. "
                                 f"Its columns are: {', '.join(reader.fieldnames or [])}.")
        rows = [(r[symbol_column].strip().upper(), r) for r in reader if (r[symbol_column] or "").strip()]
    if added_column:
        snapshots = snapshots_from_added_dates(
            {sym: _parse_date(r.get(added_column)) for sym, r in rows}, collapse_before)
    else:
        now, by_date = datetime.now(tz=UTC), {}
        for sym, r in rows:
            day = _parse_date(r.get(date_column)) if date_column else None
            by_date.setdefault(day or now, []).append(sym)
        snapshots = list(by_date.items())
    return save_snapshots(store, mic, snapshots, f"csv:{path.name}")


def _parse_date(text: str | None) -> datetime | None:
    for fmt in ("%Y-%m-%d", "%d-%m-%Y", "%m/%d/%Y", "%Y/%m/%d"):
        try:
            return datetime.strptime((text or "").strip(), fmt).replace(tzinfo=UTC)
        except ValueError:
            continue
    return None


def snapshots_from_added_dates(
    added: dict[str, datetime | None], collapse_before: datetime | None = None
) -> list[Snapshot]:
    """
    Turn "symbol -> date it joined the index" into cumulative membership snapshots.

    A stock is a member from its join date onward. Join dates on or before
    ``collapse_before`` (normally the start of the data window) are merged into one
    starting snapshot, so a 30-year-old join date does not create thirty years of snapshots.
    """
    floor = collapse_before or datetime(1900, 1, 1, tzinfo=UTC)
    since = {sym: max(d, floor) if d else floor for sym, d in added.items()}
    return [(d, sorted(sym for sym, s in since.items() if s <= d)) for d in sorted(set(since.values()))]


def membership_filter(df: pl.DataFrame, history: list[Snapshot]) -> tuple[pl.DataFrame, dict[str, Any]]:
    """
    Keep only rows whose stock was a member of the list ON THAT ROW'S DATE.

    One snapshot (a plain list) means "today's list" and nothing is filtered; the info dict
    then says ``mode="current_list"``. Two or more snapshots filter row by row. Dates before the
    first snapshot use the first snapshot.
    """
    if len(history) < 2:
        return df, {"mode": "current_list", "snapshots": len(history)}

    def _utc(d: datetime) -> datetime:
        return d.replace(tzinfo=UTC) if d.tzinfo is None else d.astimezone(UTC)

    snaps = sorted(((_utc(at), {m.split(":")[-1].upper() for m in members}) for at, members in history),
                   key=lambda t: t[0])
    symbol = pl.col("instrument_id").cast(pl.Utf8).str.split(":").list.last().str.to_uppercase()
    work = df.with_columns(symbol.alias("_sym"))
    parts = []
    for i, (start, members) in enumerate(snaps):
        cond = pl.col("_sym").is_in(sorted(members))
        if i > 0:
            cond = cond & (pl.col("event_time") >= start)
        if i + 1 < len(snaps):
            cond = cond & (pl.col("event_time") < snaps[i + 1][0])
        parts.append(work.filter(cond))
    out = pl.concat(parts).drop("_sym").sort(["event_time", "instrument_id"])
    return out, {"mode": "point_in_time", "snapshots": len(snaps),
                 "rows_before": df.height, "rows_after": out.height}
