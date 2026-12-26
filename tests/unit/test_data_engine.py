"""Downloading: which stocks are asked for, in which order sources are tried, and how prices that
were revised after a split are repaired."""

from __future__ import annotations

import threading
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from learntrade.core.config import AppConfig, DataConfig, DataProvidersConfig
from learntrade.core.types import InstrumentId, Observation
from learntrade.data.engine import DataEngine
from learntrade.data.providers.base import FetchRequest
from learntrade.data.store import PITStore
from learntrade.data.universe import save_list

START, END = datetime(2024, 1, 1, tzinfo=UTC), datetime(2024, 1, 10, tzinfo=UTC)


class FakeSource:
    markets = "*"

    def __init__(self, name: str, days: int = 5, fails: bool = False, capability: str = "bars_daily") -> None:
        self.id, self.days, self.fails, self.capabilities = name, days, fails, {capability}
        self.requests: list[FetchRequest] = []

    def fetch(self, request: FetchRequest) -> Iterable[Observation]:
        self.requests.append(request)
        if self.fails:
            raise RuntimeError("source failed")
        for iid in request.instruments:
            for i in range(self.days):
                yield Observation(
                    instrument_id=iid, source_id=self.id, kind="bar",
                    event_time=START + timedelta(days=i + 1), available_at=datetime.now(tz=UTC),
                    payload={"close": 100.0 + i, "adj_close": 100.0 + i, "volume": 1000})


@pytest.fixture
def store(tmp_path):
    with PITStore(tmp_path) as s:
        yield s


def engine(store: PITStore, *sources, kind: str = "prices", stocks: tuple[str, ...] = ()) -> DataEngine:
    """An engine for New York that can use only the given sources, with the given stock list."""
    if stocks:
        save_list(store, "XNYS", list(stocks), START)
    by_name = {s.id: s for s in sources}
    config = AppConfig(markets_enabled=["XNYS"],
                       data=DataConfig(providers=DataProvidersConfig(**{kind: list(by_name)})))
    return DataEngine(config, store, find_provider=by_name.get)


def test_the_whole_list_and_the_index_are_downloaded_but_the_index_is_not_a_stock(store):
    """The index is needed to measure returns against it. It must never be ranked itself."""
    source = FakeSource("one", days=3)
    out = engine(store, source, stocks=("IBM", "AAPL")).pull(START, END)
    assert {str(i) for i in source.requests[0].instruments} == {"XNYS:IBM", "XNYS:AAPL", "XNYS:SPY"}
    assert out.total_added == store.count() - 1 == 9            # one row is the list itself
    assert [str(i) for i in store.get_universe("XNYS", END)] == ["XNYS:IBM", "XNYS:AAPL"]


def test_the_next_source_is_used_when_one_fails(store):
    bad, good, spare = FakeSource("bad", fails=True), FakeSource("good", days=2), FakeSource("spare")
    out = engine(store, bad, good, spare, stocks=("IBM",)).pull(START, END)
    assert [(r.provider_id, r.observations_added, r.error) for r in out.results] == [
        ("bad", 0, "source failed"), ("good", 4, None)]
    assert [r.provider_id for r in out.errors] == ["bad"] and not spare.requests


def test_without_a_stock_list_nothing_is_added(store):
    assert engine(store, FakeSource("one")).pull(START, END).total_added == 0


def test_a_source_is_asked_only_for_what_it_covers(store):
    london, statements = FakeSource("london"), FakeSource("statements", capability="fundamentals")
    london.markets = {"XLON"}
    assert not engine(store, london, statements, stocks=("IBM",)).pull(START, END).results


def test_news_sources_are_asked_at_the_same_time_and_one_may_fail(store):
    together = threading.Barrier(3, timeout=5)      # breaks unless all three are running at once

    class News(FakeSource):
        def fetch(self, request: FetchRequest) -> Iterable[Observation]:
            together.wait()
            return super().fetch(request)

    sources = [News("one", 2, capability="news"), News("two", 2, True, "news"), News("three", 2, capability="news")]
    out = engine(store, *sources, kind="news").pull(START, END, ["XNYS"], {"news"}, {InstrumentId("XNYS:AAA")})
    assert [(r.provider_id, r.observations_added, r.error) for r in out.results] == [
        ("one", 2, None), ("two", 0, "source failed"), ("three", 2, None)]


# ── Prices revised after a split ─────────────────────────────────────────────

class SplitSource(FakeSource):
    """Forty days of a stock. After its 4-for-1 split, every past price is a quarter of what it was."""

    split = False

    def fetch(self, request: FetchRequest) -> Iterable[Observation]:
        self.requests.append(request)
        for iid in request.instruments:
            for i in range(40):
                day, price = START + timedelta(days=i), (400.0 + i) / (4 if self.split else 1)
                if request.since <= day <= request.until:
                    yield Observation(
                        instrument_id=iid, source_id=self.id, kind="bar", event_time=day,
                        available_at=datetime.now(tz=UTC),
                        payload={"close": price, "adj_close": price, "volume": 1000})


def test_an_update_after_a_split_reloads_the_whole_history(store):
    source = SplitSource("one")
    e = engine(store, source, stocks=("ACME",))
    e.pull(START, datetime(2024, 1, 30, tzinfo=UTC))
    source.split = True
    e.pull(datetime(2024, 1, 25, tzinfo=UTC), datetime(2024, 2, 9, tzinfo=UTC))     # the last few days only
    bars = store.query_bars([InstrumentId("XNYS:ACME")], as_of=datetime.now(tz=UTC), since=START)
    closes = bars.sort("event_time")["close"].cast(pl.Float64).to_numpy()
    assert len(closes) == 40 and closes[0] == pytest.approx(100)
    assert np.abs(closes[1:] / closes[:-1] - 1).max() < 0.05, "a false jump was left in the prices"


def test_an_ordinary_update_downloads_only_the_recent_days(store):
    source = SplitSource("one")
    e = engine(store, source, stocks=("ACME",))
    e.pull(START, datetime(2024, 1, 30, tzinfo=UTC))
    e.pull(datetime(2024, 1, 25, tzinfo=UTC), datetime(2024, 2, 9, tzinfo=UTC))
    assert len(source.requests) == 2
