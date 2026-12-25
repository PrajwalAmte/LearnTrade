"""
Universe manager — survivorship-aware instrument membership.

Records which instruments were in a given market's universe at each point in time.
Stored as ``kind="universe"`` observations in the PIT store so the golden rule
(``available_at ≤ as_of``) is automatically enforced.

Usage:
    mgr = UniverseManager(store)
    mgr.import_explicit_list("XNYS", ["IBM", "AAPL", "MSFT"], available_at=now())
    ids = mgr.get_universe("XNYS", as_of=datetime(2025, 1, 1, tzinfo=utc))
"""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

from learntrade.core.types import InstrumentId, Observation

if TYPE_CHECKING:
    from learntrade.data.store.pit import PITStore


UTC = timezone.utc


def _parse_date(text: str) -> datetime | None:
    text = (text or "").strip()
    for fmt in ("%Y-%m-%d", "%d-%m-%Y", "%m/%d/%Y", "%Y/%m/%d"):
        try:
            return datetime.strptime(text, fmt).replace(tzinfo=UTC)
        except ValueError:
            continue
    return None


def snapshots_from_added_dates(
    added: dict[str, datetime | None], collapse_before: datetime | None = None
) -> list[tuple[datetime, list[str]]]:
    """
    Turn "symbol -> date it joined the index" into cumulative membership snapshots.

    A stock is a member from its join date onward. Join dates on or before
    ``collapse_before`` (normally the start of the data window) are merged into one
    starting snapshot, so a 30-year-old join date does not create thirty years of snapshots.
    """
    floor = collapse_before or datetime(1900, 1, 1, tzinfo=UTC)
    eff = {sym: max(d, floor) if d else floor for sym, d in added.items()}
    snaps: list[tuple[datetime, list[str]]] = []
    for d in sorted(set(eff.values())):
        snaps.append((d, sorted(sym for sym, e in eff.items() if e <= d)))
    return snaps


def membership_filter(
    df: "pl.DataFrame",
    history: list[tuple[datetime, list[str]]],
    mic: str,
    date_col: str = "event_time",
    id_col: str = "instrument_id",
) -> tuple["pl.DataFrame", dict]:
    """
    Keep only rows whose instrument was a member of the universe ON THAT ROW'S DATE.

    One snapshot (a plain list) means "today's list" and nothing is filtered; the info dict
    then says ``mode="current_list"``. Two or more snapshots filter row by row. Dates before the
    first snapshot use the first snapshot.
    """
    import polars as pl

    if len(history) < 2:
        return df, {"mode": "current_list", "snapshots": len(history)}

    def _utc(d: datetime) -> datetime:
        return d.replace(tzinfo=UTC) if d.tzinfo is None else d.astimezone(UTC)

    snaps = [(_utc(a), {m.split(":")[-1].upper() for m in mem}) for a, mem in history]
    snaps.sort(key=lambda t: t[0])
    sym = pl.col(id_col).cast(pl.Utf8).str.split(":").list.last().str.to_uppercase()
    work = df.with_columns(sym.alias("_sym"))
    parts = []
    for i, (start, members) in enumerate(snaps):
        cond = pl.col("_sym").is_in(sorted(members))
        if i > 0:
            cond = cond & (pl.col(date_col) >= start)
        if i + 1 < len(snaps):
            cond = cond & (pl.col(date_col) < snaps[i + 1][0])
        parts.append(work.filter(cond))
    out = pl.concat(parts).drop("_sym").sort([date_col, id_col]) if parts else df.clear()
    return out, {"mode": "point_in_time", "snapshots": len(snaps),
                 "rows_before": df.height, "rows_after": out.height}


class UniverseManager:
    """Manages point-in-time instrument universe membership."""

    def __init__(self, store: "PITStore") -> None:
        self._store = store

    def get_universe(self, mic: str, as_of: datetime) -> list[InstrumentId]:
        """Return instruments that were in ``mic``'s universe at ``as_of``."""
        return self._store.get_universe(mic, as_of)

    def import_explicit_list(
        self,
        mic: str,
        symbols: list[str],
        available_at: datetime | None = None,
    ) -> None:
        """Register a static list of symbols as the universe for mic."""
        ts = available_at or datetime.now(tz=UTC)
        obs = Observation(
            instrument_id=None,
            source_id="explicit",
            kind="universe",
            event_time=ts,
            available_at=ts,
            payload={"mic": mic, "members": [s.upper() for s in symbols]},
            pit_level="none",
        )
        self._store.ingest([obs])

    def _import_added_dates(
        self, mic: str, csv_path: Path, symbol_column: str, added_column: str,
        collapse_before: datetime | None,
    ) -> int:
        added: dict[str, datetime | None] = {}
        with open(csv_path, newline="") as fh:
            for row in csv.DictReader(fh):
                sym = (row.get(symbol_column) or "").strip().upper()
                if sym:
                    added[sym] = _parse_date(row.get(added_column, ""))
        snaps = snapshots_from_added_dates(added, collapse_before)
        observations = [
            Observation(
                instrument_id=None, source_id=f"csv:{csv_path.name}", kind="universe",
                event_time=d, available_at=d,
                payload={"mic": mic, "members": members}, pit_level="partial",
            )
            for d, members in snaps
        ]
        return self._store.ingest(observations)

    def import_csv(
        self,
        mic: str,
        csv_path: Path,
        symbol_column: str = "symbol",
        date_column: str | None = None,
        available_at: datetime | None = None,
        added_column: str | None = None,
        collapse_before: datetime | None = None,
    ) -> int:
        """
        Import universe membership from a CSV file.

        If ``date_column`` is provided, each row is treated as a point-in-time
        snapshot (e.g. index constituent history files).
        Returns number of observations ingested.
        """
        if added_column:
            return self._import_added_dates(
                mic, csv_path, symbol_column, added_column, collapse_before)

        rows_by_date: dict[datetime, list[str]] = {}
        default_ts = available_at or datetime.now(tz=UTC)

        with open(csv_path, newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                sym = row[symbol_column].strip().upper()
                if date_column and date_column in row:
                    dt_str = row[date_column].strip()
                    try:
                        dt = datetime.strptime(dt_str, "%Y-%m-%d").replace(tzinfo=UTC)
                    except ValueError:
                        dt = default_ts
                else:
                    dt = default_ts
                rows_by_date.setdefault(dt, []).append(sym)

        observations = [
            Observation(
                instrument_id=None,
                source_id=f"csv:{csv_path.name}",
                kind="universe",
                event_time=dt,
                available_at=dt,
                payload={"mic": mic, "members": symbols},
                pit_level="partial",
            )
            for dt, symbols in rows_by_date.items()
        ]
        return self._store.ingest(observations)
