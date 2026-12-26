"""From saving prices to checking them: a price that was not public yet must never get through."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from learntrade.core.types import InstrumentId, Observation
from learntrade.data.checks import run_all_checks
from learntrade.data.store import PITStore

UTC = UTC


def _simulate_pull(store: PITStore, n_instruments: int = 5, n_days: int = 20) -> None:
    """Simulate a provider pull: ingest clean bars with available_at = event_time."""
    obs = []
    for i in range(n_instruments):
        symbol = f"SYM{i:02d}"
        iid = InstrumentId(f"XNYS:{symbol}")
        base_price = 100.0 + i * 10
        for d in range(n_days):
            dt = datetime(2024, 1, d + 2, tzinfo=UTC)
            obs.append(Observation(
                instrument_id=iid,
                source_id="test_provider",
                kind="bar",
                event_time=dt,
                available_at=dt,  # clean: available same day
                payload={
                    "open": base_price,
                    "high": base_price + 1,
                    "low": base_price - 1,
                    "close": base_price + (d % 3) * 0.5,
                    "volume": 100_000,
                    "adj_close": base_price,
                },
            ))
    store.ingest(obs)


@pytest.fixture()
def store(tmp_path: Path) -> PITStore:
    s = PITStore(tmp_path)
    yield s
    s.close()


def test_clean_pipeline_passes_all_checks(store: PITStore) -> None:
    _simulate_pull(store, n_instruments=3, n_days=10)
    as_of = datetime(2024, 12, 31, tzinfo=UTC)
    since = datetime(2024, 1, 1, tzinfo=UTC)

    df = store.query_observations(as_of=as_of, since=since, kind="bar")
    assert df.height == 30
    assert [i for i in run_all_checks(df, as_of, since=since, until=as_of) if i.severity == "error"] == []


def test_pipeline_catches_leakage(store: PITStore) -> None:
    """Inject future-available observations and verify the check catches them."""
    future_available = datetime(2025, 6, 1, tzinfo=UTC)
    obs = [
        Observation(
            instrument_id=InstrumentId("XNYS:LEAK"),
            source_id="leaky_provider",
            kind="bar",
            event_time=datetime(2024, 3, 1, tzinfo=UTC),
            available_at=future_available,  # leak: available_at is in the future
            payload={"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5,
                     "volume": 1000, "adj_close": 100.5},
        )
    ]
    store.ingest(obs)

    as_of = datetime(2024, 12, 31, tzinfo=UTC)
    since = datetime(2024, 1, 1, tzinfo=UTC)

    # The leaky row IS visible in a raw query but should NOT be in PIT query
    pit_df = store.query_bars([InstrumentId("XNYS:LEAK")], as_of=as_of, since=since)
    assert len(pit_df) == 0, "Leaky row leaked through PIT query!"

    # Running checks on all observations (including raw) should detect the issue
    everything = store.query_observations(as_of=datetime(2026, 1, 1, tzinfo=UTC), since=since, kind="bar")
    assert "leakage" in [i.check for i in run_all_checks(everything, as_of)]


def test_duplicate_observations_flagged(store: PITStore) -> None:
    dt = datetime(2024, 1, 2, tzinfo=UTC)
    obs = Observation(
        instrument_id=InstrumentId("XNYS:DUPE"),
        source_id="dup_provider",
        kind="bar",
        event_time=dt,
        available_at=dt,
        payload={"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0,
                 "volume": 1000, "adj_close": 100.0},
    )
    store.ingest([obs])  # ingest twice — should deduplicate
    store.ingest([obs])

    df = store.query_observations(
        as_of=datetime(2024, 12, 31, tzinfo=UTC),
        since=datetime(2024, 1, 1, tzinfo=UTC),
        kind="bar",
    )
    assert len(df) == 1  # deduplication works via row_key hash
