"""
Raw Parquet store — append-only, partitioned by source/year/month.

The raw store holds the original provider payloads with checksums and
licence tags. It is never mutated; observations are only appended.
The PIT analytical store (DuckDB) is built on top of these files.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from learntrade.core.types import Observation


def _obs_to_row(obs: Observation) -> dict:
    return {
        "instrument_id": str(obs.instrument_id) if obs.instrument_id else None,
        "source_id": obs.source_id,
        "kind": obs.kind,
        "event_time": obs.event_time,
        "available_at": obs.available_at,
        "ingested_at": obs.ingested_at,
        "payload": json.dumps(obs.payload),
        "source_version": obs.source_version,
        "pit_level": obs.pit_level,
        "payload_hash": hashlib.sha256(
            json.dumps(obs.payload, sort_keys=True).encode()
        ).hexdigest()[:16],
    }


class RawStore:
    """
    Partitioned Parquet store: ``data/raw/{source_id}/year={y}/month={m:02d}/``.

    Files are append-only. Each write produces a new Parquet file inside
    the partition; compaction is a separate maintenance operation.
    """

    def __init__(self, raw_dir: Path) -> None:
        self._raw_dir = raw_dir
        self._raw_dir.mkdir(parents=True, exist_ok=True)

    def _partition_path(self, source_id: str, dt: datetime) -> Path:
        return (
            self._raw_dir
            / source_id
            / f"year={dt.year}"
            / f"month={dt.month:02d}"
        )

    def append(self, observations: list[Observation]) -> int:
        """Write observations to partitioned Parquet files. Returns count written."""
        if not observations:
            return 0

        # Group by (source_id, year, month)
        groups: dict[tuple[str, int, int], list[dict]] = {}
        for obs in observations:
            key = (obs.source_id, obs.event_time.year, obs.event_time.month)
            groups.setdefault(key, []).append(_obs_to_row(obs))

        total = 0
        for (source_id, year, month), rows in groups.items():
            part_dir = self._partition_path(source_id, datetime(year, month, 1))
            part_dir.mkdir(parents=True, exist_ok=True)
            df = pl.DataFrame(rows)
            ts = int(datetime.now(timezone.utc).replace(tzinfo=None).timestamp() * 1000)
            df.write_parquet(part_dir / f"{ts}.parquet")
            total += len(rows)

        return total

    def read_partition(
        self, source_id: str, year: int, month: int
    ) -> pl.DataFrame | None:
        part_dir = self._partition_path(source_id, datetime(year, month, 1))
        if not part_dir.exists():
            return None
        files = list(part_dir.glob("*.parquet"))
        if not files:
            return None
        return pl.concat([pl.read_parquet(f) for f in files])

    def list_partitions(self, source_id: str) -> list[tuple[int, int]]:
        source_dir = self._raw_dir / source_id
        if not source_dir.exists():
            return []
        result = []
        for year_dir in source_dir.glob("year=*"):
            year = int(year_dir.name.split("=")[1])
            for month_dir in year_dir.glob("month=*"):
                month = int(month_dir.name.split("=")[1])
                result.append((year, month))
        return sorted(result)
