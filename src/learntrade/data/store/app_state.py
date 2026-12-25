"""
App-state database — watchlists, portfolios, attribution records.

Kept separate from the PIT analytical store so a full data wipe
does not destroy the user's portfolio and watchlist.

Timestamps are stored as naive UTC (DuckDB TIMESTAMP), the same convention as the
point-in-time store.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb

from learntrade.core.types import Holding, InstrumentId


class AppStateDB:
    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._con = duckdb.connect(str(db_path))
        self._init_schema()

    def _init_schema(self) -> None:
        self._con.execute("""
            CREATE TABLE IF NOT EXISTS watchlist (
                instrument_id  VARCHAR PRIMARY KEY,
                added_at       TIMESTAMP NOT NULL,
                notes          VARCHAR
            )
        """)
        self._con.execute("""
            CREATE TABLE IF NOT EXISTS portfolios (
                name        VARCHAR PRIMARY KEY,
                updated_at  TIMESTAMP NOT NULL,
                base_currency VARCHAR NOT NULL
            )
        """)
        self._con.execute("""
            CREATE TABLE IF NOT EXISTS portfolio_holdings (
                portfolio_name  VARCHAR NOT NULL,
                instrument_id   VARCHAR NOT NULL,
                quantity        DOUBLE NOT NULL,
                average_cost    DOUBLE,
                currency        VARCHAR NOT NULL,
                PRIMARY KEY (portfolio_name, instrument_id)
            )
        """)
        self._con.execute("""
            CREATE TABLE IF NOT EXISTS attribution_records (
                decision_id  VARCHAR PRIMARY KEY,
                as_of        TIMESTAMP NOT NULL,
                instrument_id VARCHAR NOT NULL,
                horizon      VARCHAR NOT NULL,
                payload      JSON,
                created_at   TIMESTAMP NOT NULL
            )
        """)

    # ── Watchlist ──────────────────────────────────────────────────────────

    def add_to_watchlist(self, instrument_id: str, notes: str = "") -> None:
        self._con.execute(
            "INSERT OR REPLACE INTO watchlist VALUES (?, ?, ?)",
            [instrument_id, datetime.now(timezone.utc).replace(tzinfo=None), notes],
        )

    def remove_from_watchlist(self, instrument_id: str) -> None:
        self._con.execute(
            "DELETE FROM watchlist WHERE instrument_id = ?", [instrument_id]
        )

    def get_watchlist(self) -> list[dict[str, Any]]:
        return self._con.execute(
            "SELECT instrument_id, added_at, notes FROM watchlist ORDER BY added_at DESC"
        ).fetchdf().to_dict(orient="records")  # type: ignore[attr-defined]

    # ── Portfolios ─────────────────────────────────────────────────────────

    def save_portfolio(
        self, name: str, holdings: list[Holding], base_currency: str = "USD"
    ) -> None:
        self._con.execute(
            "INSERT OR REPLACE INTO portfolios VALUES (?, ?, ?)",
            [name, datetime.now(timezone.utc).replace(tzinfo=None), base_currency],
        )
        self._con.execute(
            "DELETE FROM portfolio_holdings WHERE portfolio_name = ?", [name]
        )
        if holdings:
            rows = [
                (name, str(h.instrument_id), h.quantity, h.average_cost, h.currency)
                for h in holdings
            ]
            self._con.executemany(
                "INSERT INTO portfolio_holdings VALUES (?, ?, ?, ?, ?)", rows
            )

    def get_portfolio(self, name: str) -> list[Holding] | None:
        rows = self._con.execute(
            "SELECT instrument_id, quantity, average_cost, currency "
            "FROM portfolio_holdings WHERE portfolio_name = ?",
            [name],
        ).fetchall()
        if not rows:
            return None
        return [
            Holding(
                instrument_id=InstrumentId(r[0]),
                quantity=r[1],
                average_cost=r[2],
                currency=r[3],
            )
            for r in rows
        ]

    # ── Attribution ────────────────────────────────────────────────────────

    def save_attribution(self, record: dict[str, Any]) -> None:
        self._con.execute(
            "INSERT OR REPLACE INTO attribution_records VALUES (?, ?, ?, ?, ?, ?)",
            [
                record["decision_id"],
                record["as_of"],
                record["instrument_id"],
                record["horizon"],
                json.dumps(record),
                datetime.now(timezone.utc).replace(tzinfo=None),
            ],
        )

    def close(self) -> None:
        self._con.close()

    def __enter__(self) -> "AppStateDB":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
