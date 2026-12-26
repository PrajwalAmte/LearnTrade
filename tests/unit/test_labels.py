"""What the models learn to predict: the return that came next, less the index's."""

from __future__ import annotations

import datetime as _dt
from datetime import datetime

import polars as pl
import pytest

from learntrade.quant.labels import benchmark_returns, forward_returns

UTC = _dt.UTC


def _bars(n_days: int = 30, n_instruments: int = 2) -> pl.DataFrame:
    import numpy as np
    rng = np.random.default_rng(99)
    rows = []
    for i in range(n_instruments):
        price = 100.0 + i * 20
        for d in range(n_days):
            dt = datetime(2024, 1, 1, tzinfo=UTC) + _dt.timedelta(days=d)
            price *= 1 + rng.normal(0, 0.01)
            rows.append({
                "instrument_id": f"XNYS:SYM{i}",
                "event_time": dt,
                "close": price,
                "adj_close": price,
            })
    return pl.DataFrame(rows)


def test_forward_returns_shape():
    bars = _bars(n_days=30, n_instruments=2)
    labels = forward_returns(bars, forward_days=5)
    assert "instrument_id" in labels.columns
    assert "event_time" in labels.columns
    assert "label" in labels.columns
    assert "label_available_at" in labels.columns


def test_forward_returns_no_nan_in_middle():
    bars = _bars(n_days=50, n_instruments=1)
    labels = forward_returns(bars, forward_days=5)
    # Last 5 rows must be dropped (no forward value available)
    assert len(labels) <= 50 - 5


def test_forward_returns_values_correct():
    """The 5-day forward return at row i must equal log(close[i+5] / close[i])."""
    import numpy as np
    bars = _bars(n_days=20, n_instruments=1)
    labels = forward_returns(bars, forward_days=5)
    bars_sorted = bars.sort("event_time")
    closes = bars_sorted["adj_close"].to_list()
    # Row 0 → forward return = log(closes[5] / closes[0])
    expected = np.log(closes[5] / closes[0])
    actual = labels.sort("event_time")["label"][0]
    assert abs(float(actual) - expected) < 1e-9


def test_label_available_at_is_future():
    """label_available_at must be strictly after event_time."""
    bars = _bars(n_days=30)
    labels = forward_returns(bars, forward_days=5)
    # For every row: label_available_at > event_time
    # (bars are daily, so available_at = event_time + 5 bars)
    for row in labels.iter_rows(named=True):
        et = row["event_time"]
        lat = row["label_available_at"]
        assert lat > et, f"label_available_at {lat} <= event_time {et}"


def test_forward_returns_requires_positive_forward_days():
    bars = _bars()
    with pytest.raises(ValueError):
        forward_returns(bars, forward_days=0)


def test_the_index_move_is_taken_off():
    bars = _bars(n_days=30, n_instruments=2)
    index = bars.filter(pl.col("instrument_id") == "XNYS:SYM0")
    against = forward_returns(bars, 5, benchmark_returns(index, 5))
    plain = forward_returns(bars, 5)
    assert against.filter(pl.col("instrument_id") == "XNYS:SYM0")["label"].abs().max() < 1e-12
    joined = plain.join(against, on=["instrument_id", "event_time"], suffix="_excess")
    own = joined.pivot(on="instrument_id", index="event_time", values=["label", "label_excess"])
    gap = own["label_XNYS:SYM1"] - own["label_XNYS:SYM0"] - own["label_excess_XNYS:SYM1"]
    assert gap.abs().max() < 1e-12
