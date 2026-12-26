"""The data file: saving, never showing what was not public yet, and stock lists by date."""

from __future__ import annotations

import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import pytest

from learntrade.core.types import InstrumentId, Observation
from learntrade.data.store import PITStore
from learntrade.setup.demo import generate_demo_data

UTC = UTC


@pytest.fixture()
def store(tmp_path: Path) -> PITStore:
    s = PITStore(tmp_path)
    yield s
    s.close()


def _make_obs(
    instrument_id: str,
    event_time: datetime,
    available_at: datetime,
    close: float = 100.0,
    source_id: str = "test",
) -> Observation:
    return Observation(
        instrument_id=InstrumentId(instrument_id),
        source_id=source_id,
        kind="bar",
        event_time=event_time,
        available_at=available_at,
        payload={"open": close, "high": close, "low": close, "close": close, "volume": 1000, "adj_close": close},
    )


def test_ingest_and_count(store: PITStore) -> None:
    obs = [_make_obs("XNYS:IBM", datetime(2024, 1, d, tzinfo=UTC), datetime(2024, 1, d, tzinfo=UTC))
           for d in range(2, 6)]
    n = store.ingest(obs)
    assert n == 4
    assert store.count() == 4


def test_ingest_idempotent(store: PITStore) -> None:
    obs = [_make_obs("XNYS:IBM", datetime(2024, 1, 2, tzinfo=UTC), datetime(2024, 1, 2, tzinfo=UTC))]
    store.ingest(obs)
    store.ingest(obs)  # duplicate — must not double-count
    assert store.count() == 1


def test_pit_golden_rule(store: PITStore) -> None:
    """query_bars must NEVER return rows where available_at > as_of."""
    past = datetime(2024, 1, 2, tzinfo=UTC)
    future = datetime(2025, 6, 1, tzinfo=UTC)
    store.ingest([
        _make_obs("XNYS:IBM", past, past, 100.0),          # visible
        _make_obs("XNYS:IBM", past, future, 110.0),        # future available_at — must be hidden
    ])
    as_of = datetime(2024, 12, 31, tzinfo=UTC)
    since = datetime(2023, 1, 1, tzinfo=UTC)
    df = store.query_bars([InstrumentId("XNYS:IBM")], as_of, since)
    assert len(df) == 1
    assert float(df["close"][0]) == 100.0


def test_query_bars_respects_since(store: PITStore) -> None:
    for d in range(1, 10):
        dt = datetime(2024, 1, d + 1, tzinfo=UTC)
        store.ingest([_make_obs("XNYS:IBM", dt, dt)])
    as_of = datetime(2024, 12, 31, tzinfo=UTC)
    since = datetime(2024, 1, 5, tzinfo=UTC)
    df = store.query_bars([InstrumentId("XNYS:IBM")], as_of, since)
    assert all(
        datetime.fromisoformat(str(t)).replace(tzinfo=UTC) >= since
        for t in df["event_time"].to_list()
    )


def test_universe_roundtrip(store: PITStore) -> None:
    ts = datetime(2024, 1, 1, tzinfo=UTC)
    store.ingest([
        Observation(
            instrument_id=None,
            source_id="test",
            kind="universe",
            event_time=ts,
            available_at=ts,
            payload={"mic": "XNYS", "members": ["IBM", "AAPL", "MSFT"]},
        )
    ])
    universe = store.get_universe("XNYS", datetime(2024, 6, 1, tzinfo=UTC))
    symbols = {iid.symbol for iid in universe}
    assert symbols == {"IBM", "AAPL", "MSFT"}


def test_universe_pit_enforcement(store: PITStore) -> None:
    """Universe registered in the future must not be visible at an earlier as_of."""
    future_ts = datetime(2025, 1, 1, tzinfo=UTC)
    store.ingest([
        Observation(
            instrument_id=None,
            source_id="test",
            kind="universe",
            event_time=future_ts,
            available_at=future_ts,
            payload={"mic": "XNYS", "members": ["IBM"]},
        )
    ])
    past_as_of = datetime(2024, 1, 1, tzinfo=UTC)
    universe = store.get_universe("XNYS", past_as_of)
    assert universe == []


def test_opening_waits_until_another_program_lets_go_of_the_file(tmp_path: Path) -> None:
    PITStore(tmp_path).close()
    code = "import duckdb,sys,time; c = duckdb.connect(sys.argv[1]); print('ok', flush=True); time.sleep(1.5)"
    with subprocess.Popen([sys.executable, "-c", code, str(tmp_path / "learntrade.duckdb")],
                          stdout=subprocess.PIPE, text=True) as other:
        assert other.stdout.readline().strip() == "ok"
        start = time.monotonic()
        with PITStore(tmp_path, lock_wait=20):
            assert time.monotonic() - start > 0.5


def test_a_market_is_summed_up_by_its_prices(store: PITStore) -> None:
    generate_demo_data(store, n_days=100, seed=1)
    (market,) = store.bar_summary_by_market()
    assert market["mic"] == "XNYS" and market["demo"]
    assert store.last_bar_time("XNYS") is not None and store.last_bar_time("XNSE") is None
