"""
Checks on stored prices, run by ``learntrade data check``.

Each check returns a list of issues. An "error" makes test results wrong; a "warning" is worth a look.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal

import polars as pl


@dataclass(frozen=True)
class Issue:
    check: str
    severity: Literal["error", "warning"]
    count: int
    message: str


def run_all_checks(df: pl.DataFrame, as_of: datetime, mic: str | None = None,
                   since: datetime | None = None, until: datetime | None = None) -> list[Issue]:
    """Every check on one market's prices. The gap check needs a market and a date range."""
    issues = check_leakage(df, as_of) + check_duplicates(df)
    if mic:
        issues += check_weekends(df)
        if since and until:
            issues += check_missing_bars(df, mic, since, until)
    return issues + check_corporate_actions(df) + check_outliers(df) + check_stale_prices(df)


def check_leakage(df: pl.DataFrame, as_of: datetime) -> list[Issue]:
    """Prices that were not public yet at ``as_of``."""
    if "available_at" not in df.columns:
        return []
    aware = getattr(df["available_at"].dtype, "time_zone", None)
    cutoff = (as_of if as_of.tzinfo else as_of.replace(tzinfo=UTC)) if aware \
        else as_of.replace(tzinfo=None)
    n = df.filter(pl.col("available_at") > cutoff).height
    return [Issue("leakage", "error", n,
                  f"{n} rows have available_at > as_of ({cutoff.isoformat()[:10]}). "
                  "These observations must be excluded from training.")] if n else []


def check_missing_bars(df: pl.DataFrame, mic: str, since: datetime, until: datetime) -> list[Issue]:
    """Trading days (by the exchange's calendar) without a single price."""
    try:
        import exchange_calendars as xcals

        from learntrade.markets.loader import get_pack

        calendar = xcals.get_calendar(get_pack(mic).calendar.split(":")[-1])
        expected = {str(d.date()) for d in calendar.sessions_in_range(since.date(), until.date())}
    except Exception:
        return [Issue("missing_bars", "warning", 0,
                      f"Could not load calendar for {mic} to check missing bars")]
    if df.is_empty() or "event_time" not in df.columns:
        return [Issue("missing_bars", "error", len(expected),
                      f"No bars found; {len(expected)} trading days expected")]
    missing = sorted(expected - set(_utc_days(df).dt.strftime("%Y-%m-%d").to_list()))
    return [Issue("missing_bars", "warning", len(missing),
                  f"{len(missing)} trading days missing for {mic}. "
                  f"First few: {', '.join(missing[:5])}")] if missing else []


def _utc_days(df: pl.DataFrame) -> pl.Series:
    return df["event_time"].cast(pl.Datetime("us", time_zone="UTC"))


def check_duplicates(df: pl.DataFrame) -> list[Issue]:
    """The same stock, day and source more than once."""
    keys = [c for c in ("instrument_id", "event_time", "source_id") if c in df.columns]
    n = df.filter(pl.struct(keys).is_duplicated()).height if keys else 0
    return [Issue("duplicates", "warning", n, f"{n} duplicate rows on {keys}")] if n else []


def check_weekends(df: pl.DataFrame) -> list[Issue]:
    """Prices dated on a Saturday or Sunday."""
    if df.is_empty() or "event_time" not in df.columns:
        return []
    n = int(_utc_days(df).dt.weekday().is_in([6, 7]).sum())
    return [Issue("timezone_consistency", "warning", n,
                  f"{n} bars fall on weekends (UTC). "
                  "Verify timezone handling for the market's local time zone.")] if n else []


def check_corporate_actions(df: pl.DataFrame, max_ratio: float = 10.0) -> list[Issue]:
    """A price many times the day before's usually means a split that was not adjusted for."""
    if df.is_empty() or not {"instrument_id", "event_time", "close"} <= set(df.columns):
        return []
    close = pl.col("close").cast(pl.Float64, strict=False)
    ratio = (close / close.shift(1).over("instrument_id")).abs()
    n = df.sort(["instrument_id", "event_time"]).filter(
        (ratio > max_ratio) | (ratio < 1.0 / max_ratio)).height
    return [Issue("corporate_actions", "warning", n,
                  f"{n} bar(s) show price ratio > {max_ratio}x vs prior close. "
                  "Verify corporate-action adjustments.")] if n else []


def check_outliers(df: pl.DataFrame, z_threshold: float = 10.0) -> list[Issue]:
    """Daily moves far outside the usual range."""
    if df.is_empty() or "close" not in df.columns:
        return []
    returns = df["close"].cast(pl.Float64, strict=False).drop_nulls().pct_change().drop_nulls()
    std = returns.std() if len(returns) >= 9 else None
    if not std:
        return []
    n = int((((returns - returns.mean()) / std).abs() > z_threshold).sum())
    return [Issue("outliers", "warning", n,
                  f"{n} return(s) exceed {z_threshold}σ. "
                  "Check for data errors or unadjusted corporate actions.")] if n else []


def check_stale_prices(df: pl.DataFrame, max_stale_days: int = 5) -> list[Issue]:
    """The same closing price many days in a row."""
    if df.is_empty() or "close" not in df.columns:
        return []
    close = df.sort("event_time")["close"].cast(pl.Float64, strict=False)
    runs = (close == close.shift(1)).fill_null(False).rle().struct
    n = sum(1 for length, same in zip(runs.field("len"), runs.field("value"), strict=True)
            if same and length >= max_stale_days)
    return [Issue("stale_prices", "warning", n,
                  f"{n} run(s) of {max_stale_days}+ identical consecutive closes. "
                  "May indicate stale/missing data.")] if n else []
