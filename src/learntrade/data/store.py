"""
Everything LearnTrade has downloaded, in one DuckDB file (``data/learntrade.duckdb``).

Each data point carries the moment it became public (``available_at``). Every query takes ``as_of``
and leaves out what was not public by then, so a test on past data can never see the future.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from collections.abc import Iterable
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import duckdb
import polars as pl

from learntrade.core.types import InstrumentId, Observation


def _row_key(obs: Observation) -> str:
    """The same data point always gets the same key, so it is stored once."""
    raw = "|".join([
        obs.source_id,
        obs.kind,
        str(obs.instrument_id) if obs.instrument_id else "",
        obs.event_time.isoformat(),
        obs.source_version,
    ])
    if obs.kind == "news":
        # Several articles can share a timestamp; without this they'd collide.
        raw += "|" + str(obs.payload.get("url") or obs.payload.get("title", ""))
    if obs.kind == "universe":
        # An import is kept whole, even when an earlier one had the same source and dates.
        raw += f"|{obs.payload.get('mic')}|{obs.payload.get('batch')}"
    return hashlib.md5(raw.encode()).hexdigest()


def _connect_waiting(path: Path, lock_wait: float | None) -> duckdb.DuckDBPyConnection:
    """Open the database, waiting while another process holds it (one writer at a time)."""
    wait = float(os.environ.get("LEARNTRADE_DB_LOCK_WAIT", "20")) if lock_wait is None else lock_wait
    deadline = time.monotonic() + max(wait, 0.0)
    delay = 0.2
    while True:
        try:
            return duckdb.connect(str(path))
        except duckdb.IOException as exc:
            if "lock" not in str(exc).lower() or time.monotonic() >= deadline:
                raise
            time.sleep(delay)
            delay = min(delay * 1.5, 2.0)


def _everyone(mic: str, snapshots: list[tuple[datetime, list[str]]]) -> list[InstrumentId]:
    return list(dict.fromkeys(InstrumentId(f"{mic}:{s}") for _at, members in snapshots for s in members))


def by_stock(bars: pl.DataFrame) -> dict[str, pl.DataFrame]:
    """Split a table of many stocks into one table per stock, by instrument id."""
    if bars.is_empty():
        return {}
    return {str(key[0]): rows for key, rows in bars.group_by("instrument_id", maintain_order=True)}


class PITStore:
    """The data file. Only one process can have it open at a time."""

    def __init__(self, data_dir: Path, lock_wait: float | None = None) -> None:
        """``lock_wait``: seconds to wait if another process has the data file open
        (default: LEARNTRADE_DB_LOCK_WAIT, else 20)."""
        data_dir.mkdir(parents=True, exist_ok=True)
        self._con = _connect_waiting(data_dir / "learntrade.duckdb", lock_wait)
        self._init_schema()

    def _fetch_pl(self, sql: str, params: list[Any] | None = None) -> pl.DataFrame:
        """Run a SELECT and return a Polars frame."""
        result = self._con.sql(sql, params=params or [])
        df = pl.from_arrow(result.to_arrow_table())
        # DuckDB TIMESTAMP columns come back as naive Datetime; stamp UTC
        for col_name in df.columns:
            if df[col_name].dtype == pl.Datetime("us"):
                df = df.with_columns(pl.col(col_name).dt.replace_time_zone("UTC"))
        return df

    def _init_schema(self) -> None:
        self._con.execute("""
            CREATE TABLE IF NOT EXISTS observations (
                row_key        VARCHAR PRIMARY KEY,
                instrument_id  VARCHAR,
                source_id      VARCHAR NOT NULL,
                kind           VARCHAR NOT NULL,
                event_time     TIMESTAMP NOT NULL,
                available_at   TIMESTAMP NOT NULL,
                ingested_at    TIMESTAMP NOT NULL,
                payload        JSON,
                source_version VARCHAR NOT NULL DEFAULT '1'
            )
        """)

    def ingest(self, observations: list[Observation], replace: bool = False) -> int:
        """Append observations; skip exact duplicates (or overwrite them with ``replace``).

        Returns the number of NEW rows. ``replace`` is for sources that revise history in place,
        like split/dividend-adjusted prices.
        """
        if not observations:
            return 0
        # One ingest call of universe rows = one import; stamp it so a later import replaces it
        # instead of being read as membership history (see _current_import).
        unstamped = [o for o in observations if o.kind == "universe" and "batch" not in o.payload]
        if unstamped:
            batch = uuid.uuid4().hex
            for o in unstamped:
                o.payload["batch"] = batch
        rows = [
            (
                _row_key(obs),
                str(obs.instrument_id) if obs.instrument_id else None,
                obs.source_id,
                obs.kind,
                obs.event_time.isoformat(),
                obs.available_at.isoformat(),
                obs.ingested_at.isoformat(),
                json.dumps(obs.payload),
                obs.source_version,
            )
            for obs in observations
        ]
        # One bulk insert from an in-memory frame. executemany() is ~3 ms/row in
        # DuckDB, which made a 3-year price download take minutes.
        cols = ["row_key", "instrument_id", "source_id", "kind", "event_time",
                "available_at", "ingested_at", "payload", "source_version"]
        frame = pl.DataFrame(
            {c: [r[i] for r in rows] for i, c in enumerate(cols)},
            schema={c: pl.Utf8 for c in cols},
        )
        before = self.count()
        self._con.register("_ingest_frame", frame.to_arrow())
        try:
            self._con.execute(
                f"INSERT OR {'REPLACE' if replace else 'IGNORE'} INTO observations "
                f"({', '.join(cols)}) SELECT row_key, instrument_id, source_id, kind, "
                "CAST(event_time AS TIMESTAMP), CAST(available_at AS TIMESTAMP), "
                "CAST(ingested_at AS TIMESTAMP), CAST(payload AS JSON), "
                "source_version FROM _ingest_frame"
            ).fetchall()   # drain the result so the connection is free for the next query
        finally:
            self._con.unregister("_ingest_frame")
        # Rows that already existed are skipped (INSERT OR IGNORE), so report what was
        # actually added, not what was offered.
        return self.count() - before

    def query_bars(
        self,
        instruments: list[InstrumentId],
        as_of: datetime,
        since: datetime,
    ) -> pl.DataFrame:
        """Daily prices from ``since`` that were known at ``as_of``."""
        ids = [str(i) for i in instruments]
        if not ids:
            return pl.DataFrame()
        return self._fetch_pl(
            """
            SELECT instrument_id, event_time, available_at,
                   payload->>'open'      AS open,
                   payload->>'high'      AS high,
                   payload->>'low'       AS low,
                   payload->>'close'     AS close,
                   payload->>'volume'    AS volume,
                   payload->>'adj_close' AS adj_close
            FROM observations
            WHERE kind = 'bar'
              AND instrument_id = ANY(?)
              AND event_time  >= ?
              AND available_at <= ?
            ORDER BY instrument_id, event_time
            """,
            [ids, since.isoformat(), as_of.isoformat()],
        )

    def stored_bar_closes(self, instrument_id: str, times: list[datetime]) -> dict[datetime, float]:
        """Stored adjusted closes for given bar times (any availability), keyed by naive UTC time."""
        if not times:
            return {}
        rows = self._con.execute(
            "SELECT event_time, COALESCE(TRY_CAST(payload->>'adj_close' AS DOUBLE), "
            "TRY_CAST(payload->>'close' AS DOUBLE)) FROM observations "
            "WHERE kind = 'bar' AND instrument_id = ? AND event_time = ANY(?)",
            [str(instrument_id), [t.astimezone(UTC).replace(tzinfo=None) for t in times]],
        ).fetchall()
        return {t: float(c) for t, c in rows if c is not None}

    def instrument_meta(self, ids: list[str]) -> dict[str, dict[str, str | None]]:
        """Latest {type, name} reported by the price source (type: EQUITY, ETF, INDEX, ...)."""
        if not ids:
            return {}
        rows = self._con.execute(
            "SELECT instrument_id, arg_max(payload->>'instrument_type', event_time), "
            "arg_max(payload->>'name', event_time) FROM observations "
            "WHERE kind = 'other' AND source_version = 'instrument_meta' AND instrument_id = ANY(?) "
            "GROUP BY instrument_id",
            [[str(i) for i in ids]],
        ).fetchall()
        return {r[0]: {"type": r[1], "name": r[2]} for r in rows}

    def bar_summary_by_market(self) -> list[dict[str, Any]]:
        """Per MIC: number of priced instruments, newest bar, and whether it is demo data."""
        df = self._fetch_pl(
            "SELECT split_part(instrument_id, ':', 1) AS mic, "
            "COUNT(DISTINCT instrument_id) AS n, MAX(event_time) AS last_bar, "
            "BOOL_OR(source_id = 'demo') AS demo "
            "FROM observations WHERE kind = 'bar' GROUP BY 1 ORDER BY 1"
        )
        return list(df.iter_rows(named=True))

    def last_bar_time(self, mic: str) -> datetime | None:
        """Newest price bar stored for any instrument of ``mic``."""
        rows = self._con.execute(
            "SELECT MAX(event_time) FROM observations WHERE kind = 'bar' AND instrument_id LIKE ?",
            [f"{mic}:%"],
        ).fetchall()      # fetchall drains the result; fetchone would leave the connection busy
        row = rows[0] if rows else None
        return row[0].replace(tzinfo=UTC) if row and row[0] else None

    def newest_bars(self, ids: Iterable[Any]) -> dict[str, date]:
        """The day of each instrument's newest price bar; ids without prices are left out."""
        rows = self._con.execute(
            "SELECT instrument_id, MAX(event_time) FROM observations "
            "WHERE kind = 'bar' AND instrument_id = ANY(?) GROUP BY 1",
            [[str(i) for i in ids]],
        ).fetchall()
        return {iid: when.date() for iid, when in rows}

    def first_bar_time(self, instrument_id: str) -> datetime | None:
        rows = self._con.execute(
            "SELECT MIN(event_time) FROM observations WHERE kind = 'bar' AND instrument_id = ?",
            [str(instrument_id)],
        ).fetchall()
        row = rows[0] if rows else None
        return row[0].replace(tzinfo=UTC) if row and row[0] else None

    def query_observations(
        self, as_of: datetime, since: datetime, kind: str | None = None
    ) -> pl.DataFrame:
        """Raw data points (of one kind, if given) known at ``as_of``."""
        only, params = "", [as_of.isoformat(), since.isoformat()]
        if kind:
            only, params = "AND kind = ? ", [*params, kind]
        return self._fetch_pl(
            f"SELECT * FROM observations WHERE available_at <= ? AND event_time >= ? {only}"
            "ORDER BY event_time", params)

    def query_fundamentals(
        self, as_of: datetime, instruments: list[InstrumentId] | None = None,
        period: str = "annual",
    ) -> pl.DataFrame:
        """
        Financial statements public by ``as_of`` (available_at <= as_of), one row per statement.

        Columns: instrument_id, event_time (period end), available_at, plus the metrics
        (revenue, gross_profit, net_income, eps, equity, shares, assets, debt, cfo).
        """
        df = self._fetch_pl(
            "SELECT instrument_id, source_id, event_time, available_at, payload FROM observations "
            "WHERE kind = 'fundamental' AND source_version = ? AND available_at <= ? "
            "ORDER BY instrument_id, event_time",
            [period, as_of.isoformat()],
        )
        if df.is_empty():
            return df
        if instruments is not None:
            df = df.filter(pl.col("instrument_id").is_in([str(i) for i in instruments]))
        metrics = ["revenue", "gross_profit", "net_income", "eps", "equity", "shares",
                   "assets", "debt", "cfo"]
        rows = [json.loads(p) if isinstance(p, str) else (p or {}) for p in df["payload"].to_list()]
        cols = {m: [r.get(m) for r in rows] for m in metrics}
        df = df.drop("payload").with_columns(
            [pl.Series(m, v, dtype=pl.Float64) for m, v in cols.items()]
        )
        # A company covered by SEC filings uses only those (true filing dates, long history);
        # Yahoo's period-end dates differ by a day or two, so mixing both would double count.
        has_sec = (pl.col("source_id") == "sec_edgar").any().over("instrument_id")
        return (df.filter(~has_sec | (pl.col("source_id") == "sec_edgar"))
                .sort(["instrument_id", "event_time"]))

    def query_splits(self) -> pl.DataFrame:
        """Stock splits on record: instrument_id, event_time (ex-date), ratio (4.0 = 4-for-1)."""
        df = self._fetch_pl(
            "SELECT instrument_id, event_time, payload FROM observations "
            "WHERE kind = 'corporate_action' AND source_version = 'split' ORDER BY event_time"
        )
        if df.is_empty():
            return pl.DataFrame(schema={"instrument_id": pl.Utf8, "event_time": pl.Datetime,
                                        "ratio": pl.Float64})
        ratios = [float((json.loads(p) if isinstance(p, str) else p)["ratio"]) for p in df["payload"]]
        return df.drop("payload").with_columns(pl.Series("ratio", ratios, dtype=pl.Float64))

    def query_dividends(self) -> list[tuple[str, date, float]]:
        """Dividends on record: (instrument_id, ex-date, amount per share)."""
        rows = self._con.execute(
            "SELECT instrument_id, event_time, payload FROM observations "
            "WHERE kind = 'corporate_action' AND source_version = 'dividend' ORDER BY event_time"
        ).fetchall()
        return [(str(i), t.date(), float(json.loads(p)["amount"])) for i, t, p in rows]

    def count_fundamental_stocks(self, mic: str | None = None) -> int:
        """How many instruments (of one market, if given) have at least one annual statement."""
        rows = self._con.execute(
            "SELECT COUNT(DISTINCT instrument_id) FROM observations "
            "WHERE kind = 'fundamental' AND source_version = 'annual' AND instrument_id LIKE ?",
            [f"{mic}:%" if mic else "%"],
        ).fetchall()
        return int(rows[0][0]) if rows else 0

    def _current_import(self, mic: str, as_of: datetime,
                        role: str = "list") -> list[tuple[datetime, list[str]]]:
        """
        Snapshots of the most recent universe IMPORT for ``mic`` (oldest first).

        Each import (one stock list, one index download, one history CSV) is a batch. The newest
        batch replaces earlier ones, so typing a new stock list does not get mistaken for index
        membership history. Rows from before batches were stamped are grouped by source and
        import minute.
        """
        rows = self._con.execute(
            """
            SELECT payload, available_at, ingested_at, source_id FROM observations
            WHERE kind = 'universe' AND payload->>'mic' = ? AND available_at <= ?
            ORDER BY available_at
            """,
            [mic, as_of.isoformat()],
        ).fetchall()
        groups: dict[str, list[tuple[datetime, list[str]]]] = {}
        newest: dict[str, datetime] = {}
        for payload, at, ingested, source in rows:
            if isinstance(payload, str):
                payload = json.loads(payload)
            if payload.get("role", "list") != role:
                continue
            key = payload.get("batch") or f"{source}@{ingested:%Y-%m-%d %H:%M}"
            groups.setdefault(key, []).append((at, [str(m) for m in payload.get("members", [])]))
            newest[key] = max(newest.get(key, ingested), ingested)
        if not groups:
            return []
        latest = max(groups, key=lambda k: newest[k])
        return groups[latest]

    def get_universe(self, mic: str, as_of: datetime) -> list[InstrumentId]:
        """The user's stock list for a market (latest snapshot of the latest import)."""
        return _everyone(mic, self._current_import(mic, as_of)[-1:])

    def get_universe_union(self, mic: str, as_of: datetime) -> list[InstrumentId]:
        """Everyone in any snapshot of the latest import (so past index members' prices load)."""
        return _everyone(mic, self._current_import(mic, as_of))

    # The MODEL universe: the stocks the market's model learns from (e.g. the Nifty 500), which
    # is separate from the user's own list (what gets ranked). Without one, the list is used.

    def get_model_history(self, mic: str, as_of: datetime) -> list[tuple[datetime, list[str]]]:
        """Membership over time, oldest first. One snapshot is a plain list; several say who was
        in the index on each date, so training can use the members of that date, not of today."""
        return self._current_import(mic, as_of, role="model") or self._current_import(mic, as_of)

    def get_model_union(self, mic: str, as_of: datetime) -> list[InstrumentId]:
        """Every stock the model trains on (index members, plus past members when dated)."""
        return _everyone(mic, self.get_model_history(mic, as_of))

    def get_model_current(self, mic: str, as_of: datetime) -> list[InstrumentId]:
        """The model universe as of today (latest snapshot)."""
        return _everyone(mic, self.get_model_history(mic, as_of)[-1:])

    def get_pull_union(self, mic: str, as_of: datetime) -> list[InstrumentId]:
        """Everything whose prices must be downloaded: the user's list and the model universe."""
        return list(dict.fromkeys(
            self.get_universe_union(mic, as_of) + self.get_model_union(mic, as_of)))

    def count(self) -> int:
        """How many data points are stored."""
        # fetchall (not fetchone) so the result is fully consumed and the connection is free.
        return int(self._con.execute("SELECT COUNT(*) FROM observations").fetchall()[0][0])

    def close(self) -> None:
        self._con.close()

    def __enter__(self) -> PITStore:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()
