"""
Point-in-time analytical store backed by DuckDB.

Golden rule enforced here: every public query filters ``available_at <= as_of``.
Callers must never bypass this by querying raw tables directly.

Schema
------
observations       — normalised provider data (bars, fundamentals, macro, …)
instruments        — instrument metadata cache
data_snapshots     — named checkpoints for reproducibility
"""

from __future__ import annotations

import hashlib
import json
import uuid
from collections.abc import Iterable
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import polars as pl

from learntrade.core.types import Instrument, InstrumentId, Observation


def _db_has_no_observations(path: Path) -> bool:
    """True if the DuckDB file is readable and its observations table is missing or empty."""
    try:
        con = duckdb.connect(str(path), read_only=True)
    except Exception:
        return False
    try:
        n = con.execute(
            "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = 'observations'"
        ).fetchall()[0][0]
        if not n:
            return True
        return con.execute("SELECT COUNT(*) FROM observations").fetchall()[0][0] == 0
    except Exception:
        return False
    finally:
        con.close()


def _row_key(obs: Observation) -> str:
    """Stable dedup key — used as the PRIMARY KEY in DuckDB."""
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
    return hashlib.md5(raw.encode()).hexdigest()


def _connect_waiting(path: Path, lock_wait: float | None) -> "duckdb.DuckDBPyConnection":
    """Open the database, waiting while another process holds it (one writer at a time)."""
    import os
    import time as _time
    wait = float(os.environ.get("LEARNTRADE_DB_LOCK_WAIT", "20")) if lock_wait is None else lock_wait
    deadline = _time.monotonic() + max(wait, 0.0)
    delay = 0.2
    while True:
        try:
            return duckdb.connect(str(path))
        except duckdb.IOException as exc:
            if "lock" not in str(exc).lower() or _time.monotonic() >= deadline:
                raise
            _time.sleep(delay)
            delay = min(delay * 1.5, 2.0)


class PITStore:
    """Append-only point-in-time analytical store."""

    def __init__(self, data_dir: Path, lock_wait: float | None = None) -> None:
        """``lock_wait``: seconds to wait if another process has the data file open
        (default: LEARNTRADE_DB_LOCK_WAIT, else 20)."""
        self._data_dir = data_dir
        self._raw_dir = data_dir / "raw"
        self._pit_dir = data_dir / "pit"
        self._db_path = data_dir / "learntrade.duckdb"
        self._raw_dir.mkdir(parents=True, exist_ok=True)
        self._pit_dir.mkdir(parents=True, exist_ok=True)
        # The project used to be named "leantrade". Keep existing data reachable by moving
        # the old database file to the new name the first time it is opened.
        legacy = data_dir / "leantrade.duckdb"
        if legacy.exists() and (not self._db_path.exists() or _db_has_no_observations(self._db_path)):
            if self._db_path.exists():     # an empty file created after the rename: keep a backup
                self._db_path.rename(data_dir / "learntrade.duckdb.empty.bak")
            legacy.rename(self._db_path)
            legacy_wal = data_dir / "leantrade.duckdb.wal"
            if legacy_wal.exists():
                legacy_wal.rename(data_dir / "learntrade.duckdb.wal")
        self._con = _connect_waiting(self._db_path, lock_wait)
        self._init_schema()

    # ── Schema ─────────────────────────────────────────────────────────────

    def _fetch_pl(self, sql: str, params: list[Any] | None = None) -> pl.DataFrame:
        """Execute a SELECT and return a Polars DataFrame (DuckDB version-safe)."""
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
                source_version VARCHAR NOT NULL DEFAULT '1',
                pit_level      VARCHAR NOT NULL DEFAULT 'partial'
            )
        """)
        self._con.execute("""
            CREATE TABLE IF NOT EXISTS instruments (
                instrument_id  VARCHAR PRIMARY KEY,
                mic            VARCHAR NOT NULL,
                symbol         VARCHAR NOT NULL,
                currency       VARCHAR NOT NULL,
                asset_class    VARCHAR NOT NULL DEFAULT 'equity',
                name           VARCHAR,
                isin           VARCHAR,
                figi           VARCHAR,
                listed_from    DATE,
                delisted_on    DATE,
                sector         VARCHAR,
                updated_at     TIMESTAMP NOT NULL
            )
        """)
        self._con.execute("""
            CREATE TABLE IF NOT EXISTS data_snapshots (
                snapshot_id    VARCHAR PRIMARY KEY,
                created_at     TIMESTAMP NOT NULL,
                as_of          TIMESTAMP NOT NULL,
                description    VARCHAR
            )
        """)

    # ── Ingestion ──────────────────────────────────────────────────────────

    def _count(self) -> int:
        # fetchall (not fetchone) so the result is fully consumed and the connection is free.
        return int(self._con.execute("SELECT COUNT(*) FROM observations").fetchall()[0][0])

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
                obs.pit_level,
            )
            for obs in observations
        ]
        # One bulk insert from an in-memory frame. executemany() is ~3 ms/row in
        # DuckDB, which made a 3-year price download take minutes.
        cols = ["row_key", "instrument_id", "source_id", "kind", "event_time",
                "available_at", "ingested_at", "payload", "source_version", "pit_level"]
        frame = pl.DataFrame(
            {c: [r[i] for r in rows] for i, c in enumerate(cols)},
            schema={c: pl.Utf8 for c in cols},
        )
        before = self._count()
        self._con.register("_ingest_frame", frame.to_arrow())
        try:
            self._con.execute(
                f"INSERT OR {'REPLACE' if replace else 'IGNORE'} INTO observations "
                "SELECT row_key, instrument_id, source_id, kind, "
                "CAST(event_time AS TIMESTAMP), CAST(available_at AS TIMESTAMP), "
                "CAST(ingested_at AS TIMESTAMP), CAST(payload AS JSON), "
                "source_version, pit_level FROM _ingest_frame"
            ).fetchall()   # drain the result so the connection is free for the next query
        finally:
            self._con.unregister("_ingest_frame")
        # Rows that already existed are skipped (INSERT OR IGNORE), so report what was
        # actually added, not what was offered.
        return self._count() - before

    def register_instrument(self, instrument: Instrument) -> None:
        self._con.execute(
            "INSERT OR REPLACE INTO instruments VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                str(instrument.id),
                instrument.mic,
                instrument.symbol,
                instrument.currency,
                instrument.asset_class,
                instrument.name,
                instrument.isin,
                instrument.figi,
                instrument.listed_from,
                instrument.delisted_on,
                instrument.sector,
                datetime.now(tz=timezone.utc).isoformat(),
            ],
        )

    # ── Point-in-time queries ──────────────────────────────────────────────

    def query_bars(
        self,
        instruments: list[InstrumentId],
        as_of: datetime,
        since: datetime,
        kind: str = "bar",
    ) -> pl.DataFrame:
        """Return OHLCV bars visible at ``as_of``; enforces the PIT golden rule."""
        ids = [str(i) for i in instruments]
        if not ids:
            return pl.DataFrame()
        return self._fetch_pl(
            """
            SELECT instrument_id, event_time, available_at, pit_level,
                   payload->>'open'      AS open,
                   payload->>'high'      AS high,
                   payload->>'low'       AS low,
                   payload->>'close'     AS close,
                   payload->>'volume'    AS volume,
                   payload->>'adj_close' AS adj_close
            FROM observations
            WHERE kind = ?
              AND instrument_id = ANY(?)
              AND event_time  >= ?
              AND available_at <= ?
            ORDER BY instrument_id, event_time
            """,
            [kind, ids, since.isoformat(), as_of.isoformat()],
        )

    def stored_bar_closes(self, instrument_id: str, times: list[datetime]) -> dict[datetime, float]:
        """Stored adjusted closes for given bar times (any availability), keyed by naive UTC time."""
        if not times:
            return {}
        rows = self._con.execute(
            "SELECT event_time, COALESCE(TRY_CAST(payload->>'adj_close' AS DOUBLE), "
            "TRY_CAST(payload->>'close' AS DOUBLE)) FROM observations "
            "WHERE kind = 'bar' AND instrument_id = ? AND event_time = ANY(?)",
            [str(instrument_id), [t.astimezone(timezone.utc).replace(tzinfo=None) for t in times]],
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

    def instrument_types(self, ids: list[str]) -> dict[str, str]:
        """Latest asset type reported by the price source, by id."""
        return {k: v["type"] for k, v in self.instrument_meta(ids).items() if v["type"]}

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
        return row[0].replace(tzinfo=timezone.utc) if row and row[0] else None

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
        return row[0].replace(tzinfo=timezone.utc) if row and row[0] else None

    def query_observations(
        self,
        as_of: datetime,
        since: datetime,
        kind: str | None = None,
        instrument_id: InstrumentId | None = None,
        source_id: str | None = None,
    ) -> pl.DataFrame:
        """Generic PIT-safe observation query."""
        conditions = ["available_at <= ?", "event_time >= ?"]
        params: list[Any] = [as_of.isoformat(), since.isoformat()]
        if kind:
            conditions.append("kind = ?")
            params.append(kind)
        if instrument_id:
            conditions.append("instrument_id = ?")
            params.append(str(instrument_id))
        if source_id:
            conditions.append("source_id = ?")
            params.append(source_id)
        where = " AND ".join(conditions)
        return self._fetch_pl(
            f"SELECT * FROM observations WHERE {where} ORDER BY event_time",
            params,
        )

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
        return df.filter(~has_sec | (pl.col("source_id") == "sec_edgar")).sort(["instrument_id", "event_time"])

    def query_splits(self) -> pl.DataFrame:
        """Stock splits on record: instrument_id, event_time (ex-date), ratio (4.0 = 4-for-1)."""
        df = self._fetch_pl(
            "SELECT instrument_id, event_time, payload FROM observations "
            "WHERE kind = 'corporate_action' AND source_version = 'split' ORDER BY event_time"
        )
        if df.is_empty():
            return pl.DataFrame(schema={"instrument_id": pl.Utf8, "event_time": pl.Datetime, "ratio": pl.Float64})
        ratios = [float((json.loads(p) if isinstance(p, str) else p)["ratio"]) for p in df["payload"].to_list()]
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

    def query_macro(
        self, series_ids: list[str], as_of: datetime, since: datetime
    ) -> pl.DataFrame:
        """Return macro series visible at ``as_of``."""
        return self._fetch_pl(
            """
            SELECT event_time, available_at, pit_level,
                   payload->>'series_id' AS series_id,
                   CAST(payload->>'value' AS DOUBLE) AS value
            FROM observations
            WHERE kind = 'macro'
              AND payload->>'series_id' = ANY(?)
              AND event_time  >= ?
              AND available_at <= ?
            ORDER BY series_id, event_time
            """,
            [series_ids, since.isoformat(), as_of.isoformat()],
        )

    def query_universe_raw(self, mic: str, as_of: datetime) -> list[dict[str, Any]]:
        rows = self._con.execute(
            """
            SELECT payload, available_at
            FROM observations
            WHERE kind = 'universe'
              AND payload->>'mic' = ?
              AND available_at <= ?
            ORDER BY available_at DESC
            LIMIT 1
            """,
            [mic, as_of.isoformat()],
        ).fetchall()
        return [{"payload": r[0], "available_at": r[1]} for r in rows]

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
        """Instrument IDs in ``mic``'s universe at ``as_of`` (latest snapshot of the latest import)."""
        snaps = self._current_import(mic, as_of)
        if not snaps:
            return []
        return [InstrumentId(f"{mic}:{sym}") for sym in snaps[-1][1]]

    def get_universe_history(self, mic: str, as_of: datetime) -> list[tuple[datetime, list[str]]]:
        """Membership over time from the latest import, oldest first: [(start, [symbols])].

        One snapshot = a plain stock list (what you typed in). Several snapshots = an index's
        membership over time, which lets training use "who was in the list on that date"
        instead of "who is in the list today".
        """
        return self._current_import(mic, as_of)

    def get_universe_union(self, mic: str, as_of: datetime) -> list[InstrumentId]:
        """Everyone in any snapshot of the latest import (so past index members' prices load)."""
        seen: dict[str, None] = {}
        for _at, members in self._current_import(mic, as_of):
            for m in members:
                seen[m] = None
        return [InstrumentId(f"{mic}:{sym}") for sym in seen]

    # The MODEL universe: the stocks the market's model learns from (e.g. the Nifty 500), which
    # is separate from the user's own list (what gets ranked). Without one, the list is used.

    def has_model_universe(self, mic: str, as_of: datetime | None = None) -> bool:
        return bool(self._current_import(mic, as_of or datetime.now(timezone.utc), role="model"))

    def get_model_history(self, mic: str, as_of: datetime) -> list[tuple[datetime, list[str]]]:
        return self._current_import(mic, as_of, role="model") or self._current_import(mic, as_of)

    def get_model_union(self, mic: str, as_of: datetime) -> list[InstrumentId]:
        """Every stock the model trains on (index members, plus past members when dated)."""
        seen: dict[str, None] = {}
        for _at, members in self.get_model_history(mic, as_of):
            for m in members:
                seen[m] = None
        return [InstrumentId(f"{mic}:{sym}") for sym in seen]

    def get_model_current(self, mic: str, as_of: datetime) -> list[InstrumentId]:
        """The model universe as of today (latest snapshot)."""
        hist = self.get_model_history(mic, as_of)
        return [InstrumentId(f"{mic}:{sym}") for sym in (hist[-1][1] if hist else [])]

    def get_pull_union(self, mic: str, as_of: datetime) -> list[InstrumentId]:
        """Everything whose prices must be downloaded: the user's list and the model universe."""
        seen: dict[str, None] = {}
        for i in self.get_universe_union(mic, as_of) + self.get_model_union(mic, as_of):
            seen[str(i)] = None
        return [InstrumentId(i) for i in seen]

    def get_instruments(self, mic: str) -> list[dict[str, Any]]:
        return self._con.execute(
            "SELECT * FROM instruments WHERE mic = ? ORDER BY symbol", [mic]
        ).fetchdf().to_dict(orient="records")  # type: ignore[attr-defined]

    # ── Snapshots ──────────────────────────────────────────────────────────

    def create_snapshot(self, description: str, as_of: datetime) -> str:
        snapshot_id = str(uuid.uuid4())
        self._con.execute(
            "INSERT INTO data_snapshots VALUES (?, ?, ?, ?)",
            [snapshot_id, datetime.now(tz=timezone.utc).isoformat(), as_of.isoformat(), description],
        )
        return snapshot_id

    # ── Stats ──────────────────────────────────────────────────────────────

    def stats(self) -> dict[str, Any]:
        total = self._con.execute("SELECT COUNT(*) FROM observations").fetchall()[0][0]
        by_kind = dict(self._con.execute(
            "SELECT kind, COUNT(*) FROM observations GROUP BY kind"
        ).fetchall())
        by_source = dict(self._con.execute(
            "SELECT source_id, COUNT(*) FROM observations GROUP BY source_id"
        ).fetchall())
        return {"total_observations": total, "by_kind": by_kind, "by_source": by_source}

    def _raw_query(self, sql: str, params: list | None = None) -> pl.DataFrame:
        """Internal: direct DuckDB query for tests only."""
        return self._fetch_pl(sql, params)

    # ── Lifecycle ──────────────────────────────────────────────────────────

    def close(self) -> None:
        self._con.close()

    def __enter__(self) -> "PITStore":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()
