"""The checks on stored prices, one by one and together."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import polars as pl

from learntrade.data.checks import (
    check_corporate_actions,
    check_duplicates,
    check_leakage,
    check_missing_bars,
    check_outliers,
    check_stale_prices,
    check_weekends,
    run_all_checks,
)

UTC = UTC


def _bars_df(dates_closes: list[tuple[datetime, float]], available_at_offset_days: int = 0) -> pl.DataFrame:
    return pl.DataFrame({
        "instrument_id": ["XNYS:IBM"] * len(dates_closes),
        "source_id": ["test"] * len(dates_closes),
        "event_time": [d for d, _ in dates_closes],
        "available_at": [d + timedelta(days=available_at_offset_days) for d, _ in dates_closes],
        "close": [c for _, c in dates_closes],
        "open": [c for _, c in dates_closes],
        "high": [c for _, c in dates_closes],
        "low": [c for _, c in dates_closes],
        "volume": [1000] * len(dates_closes),
    })


# ── Check 1: Leakage ─────────────────────────────────────────────────────────

def test_leakage_none() -> None:
    as_of = datetime(2024, 6, 1, tzinfo=UTC)
    df = _bars_df([(datetime(2024, 1, d + 1, tzinfo=UTC), 100.0) for d in range(5)])
    assert check_leakage(df, as_of) == []


def test_leakage_detected() -> None:
    as_of = datetime(2024, 1, 1, tzinfo=UTC)
    # available_at is 1 day after event_time, putting it after as_of
    df = _bars_df([(datetime(2024, 1, 2, tzinfo=UTC), 100.0)], available_at_offset_days=1)
    issues = check_leakage(df, as_of)
    assert len(issues) == 1
    assert issues[0].severity == "error"
    assert issues[0].count == 1


def test_leakage_partial() -> None:
    as_of = datetime(2024, 1, 3, tzinfo=UTC)
    df = pl.DataFrame({
        "instrument_id": ["XNYS:IBM", "XNYS:IBM"],
        "source_id": ["t", "t"],
        "event_time": [datetime(2024, 1, 2, tzinfo=UTC), datetime(2024, 1, 2, tzinfo=UTC)],
        "available_at": [datetime(2024, 1, 2, tzinfo=UTC), datetime(2024, 1, 5, tzinfo=UTC)],
        "close": [100.0, 101.0],
    })
    issues = check_leakage(df, as_of)
    assert issues[0].count == 1


# ── Check 2: Missing bars ─────────────────────────────────────────────────────

def test_missing_bars_no_calendar_graceful() -> None:
    # A market without its own file uses a plain weekday calendar.
    df = _bars_df([(datetime(2024, 1, 2, tzinfo=UTC), 100.0)])
    issues = check_missing_bars(df, "XXXX", datetime(2024, 1, 1, tzinfo=UTC), datetime(2024, 1, 5, tzinfo=UTC))
    assert [(i.severity, i.count) for i in issues] == [("warning", 4)]


# ── Check 3: Duplicates ───────────────────────────────────────────────────────

def test_duplicates_none() -> None:
    df = _bars_df([(datetime(2024, 1, d + 1, tzinfo=UTC), 100.0) for d in range(5)])
    assert check_duplicates(df) == []


def test_duplicates_detected() -> None:
    dt = datetime(2024, 1, 2, tzinfo=UTC)
    df = pl.DataFrame({
        "instrument_id": ["XNYS:IBM", "XNYS:IBM"],
        "event_time": [dt, dt],
        "source_id": ["test", "test"],
        "close": [100.0, 100.0],
    })
    issues = check_duplicates(df)
    assert len(issues) == 1
    assert issues[0].severity == "warning"


# ── Check 4: Timezone consistency ─────────────────────────────────────────────

def test_timezone_weekdays_pass() -> None:
    # 2024-01-02=Tue, 01-03=Wed, 01-04=Thu, 01-05=Fri — all weekdays
    df = _bars_df([(datetime(2024, 1, d + 2, tzinfo=UTC), 100.0) for d in range(4)])
    issues = check_weekends(df)
    assert issues == []


def test_timezone_weekend_flagged() -> None:
    # 2024-01-06 is Saturday (weekday 5)
    df = _bars_df([(datetime(2024, 1, 6, tzinfo=UTC), 100.0)])
    issues = check_weekends(df)
    assert len(issues) == 1


# ── Check 5: Corporate actions ────────────────────────────────────────────────

def test_corp_actions_clean() -> None:
    dates = [datetime(2024, 1, d + 2, tzinfo=UTC) for d in range(5)]
    df = _bars_df(list(zip(dates, [100.0, 101.0, 100.5, 102.0, 101.5], strict=False)))
    assert check_corporate_actions(df, max_ratio=5.0) == []


def test_corp_actions_flagged() -> None:
    dates = [datetime(2024, 1, 2, tzinfo=UTC), datetime(2024, 1, 3, tzinfo=UTC)]
    # 2000% jump — clearly unadjusted split
    df = _bars_df(list(zip(dates, [100.0, 2100.0], strict=False)))
    issues = check_corporate_actions(df, max_ratio=10.0)
    assert len(issues) == 1


# ── Check 6: Outliers ────────────────────────────────────────────────────────

def test_outliers_clean() -> None:
    dates = [datetime(2024, 1, d + 2, tzinfo=UTC) for d in range(20)]
    prices = [100.0 + i * 0.5 for i in range(20)]
    df = _bars_df(list(zip(dates, prices, strict=False)))
    assert check_outliers(df) == []


def test_outliers_flagged() -> None:
    # 60 normal days then one 1000x spike — z-score well above 5
    dates = [datetime(2024, 1, 2, tzinfo=UTC) + timedelta(days=d) for d in range(61)]
    prices = [100.0] * 60 + [100000.0]
    df = _bars_df(list(zip(dates, prices, strict=False)))
    issues = check_outliers(df, z_threshold=5.0)
    assert len(issues) == 1


# ── Check 7: Stale prices ────────────────────────────────────────────────────

def test_stale_prices_clean() -> None:
    dates = [datetime(2024, 1, d + 2, tzinfo=UTC) for d in range(10)]
    prices = [100.0 + i for i in range(10)]
    df = _bars_df(list(zip(dates, prices, strict=False)))
    assert check_stale_prices(df, max_stale_days=5) == []


def test_stale_prices_flagged() -> None:
    dates = [datetime(2024, 1, d + 2, tzinfo=UTC) for d in range(10)]
    prices = [100.0] * 10  # all identical
    df = _bars_df(list(zip(dates, prices, strict=False)))
    issues = check_stale_prices(df, max_stale_days=5)
    assert len(issues) == 1


# ── Composite run_all_checks ──────────────────────────────────────────────────

def test_run_all_checks_passes_clean_data() -> None:
    as_of = datetime(2024, 6, 1, tzinfo=UTC)
    since = datetime(2024, 1, 1, tzinfo=UTC)
    dates = [datetime(2024, 1, d + 2, tzinfo=UTC) for d in range(10)]
    prices = [100.0 + i for i in range(10)]
    df = _bars_df(list(zip(dates, prices, strict=False)))
    assert run_all_checks(df, as_of=as_of, since=since, until=as_of) == []


def test_run_all_checks_fails_on_leakage() -> None:
    as_of = datetime(2024, 1, 1, tzinfo=UTC)
    # available_at is after as_of
    df = _bars_df([(datetime(2024, 1, 2, tzinfo=UTC), 100.0)], available_at_offset_days=5)
    assert ("leakage", "error") in [(i.check, i.severity) for i in run_all_checks(df, as_of)]


def test_leakage_is_found_with_and_without_time_zones() -> None:
    when = datetime(2026, 1, 5)
    for known in (when, when.replace(tzinfo=UTC)):
        df = pl.DataFrame({"instrument_id": ["XNYS:IBM"], "event_time": [known], "available_at": [known]})
        assert check_leakage(df, datetime(2026, 1, 1, tzinfo=UTC))
        assert check_leakage(df, datetime(2026, 1, 10, tzinfo=UTC)) == []
