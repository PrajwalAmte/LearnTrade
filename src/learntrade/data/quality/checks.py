"""
Data quality checks run before any training or validated backtest.

Checks (all 7 from the spec):
1. Future leakage       — available_at > as_of
2. Missing bars         — trading days with no bar in the data
3. Duplicate observations
4. Timezone / session   — event_times on non-trading days
5. Corporate actions    — price jumps inconsistent with adjustments
6. Survivorship         — verify that the universe includes delisted instruments
7. Outliers / stale     — price jumps > N sigma; identical consecutive closes

All checks return a list of issue dicts with keys:
    check, severity (error|warning), count, message
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import polars as pl


IssueList = list[dict[str, Any]]


# ── 1. Future leakage ────────────────────────────────────────────────────────


def check_leakage(df: pl.DataFrame, as_of: datetime) -> IssueList:
    """Flag rows where available_at > as_of (look-ahead leakage)."""
    if "available_at" not in df.columns:
        return []
    # Normalise to same tz-awareness for comparison
    col = pl.col("available_at")
    col_dtype = df["available_at"].dtype
    if hasattr(col_dtype, "time_zone") and col_dtype.time_zone:
        # Column is tz-aware; ensure as_of is too
        import datetime as _dt
        if as_of.tzinfo is None:
            as_of = as_of.replace(tzinfo=_dt.timezone.utc)
    else:
        # Column is naive; strip tz from as_of
        as_of = as_of.replace(tzinfo=None)
    leaking = df.filter(col > as_of)
    if leaking.is_empty():
        return []
    return [
        {
            "check": "leakage",
            "severity": "error",
            "count": len(leaking),
            "message": (
                f"{len(leaking)} rows have available_at > as_of ({as_of.isoformat()[:10]}). "
                "These observations must be excluded from training."
            ),
        }
    ]


# ── 2. Missing bars ───────────────────────────────────────────────────────────


def check_missing_bars(
    df: pl.DataFrame, mic: str, since: datetime, until: datetime
) -> IssueList:
    """Compare actual trading days against the exchange calendar."""
    try:
        import exchange_calendars as xcals
        from learntrade.markets.loader import get_pack

        pack = get_pack(mic)
        cal_name = pack.calendar
        # exchange_calendars keys don't use "exchange_calendars:" prefix
        if ":" in cal_name:
            cal_name = cal_name.split(":")[1]
        cal = xcals.get_calendar(cal_name)
        expected = set(
            str(d.date())
            for d in cal.sessions_in_range(since.date(), until.date())
        )
    except Exception:
        return [
            {
                "check": "missing_bars",
                "severity": "warning",
                "count": 0,
                "message": f"Could not load calendar for {mic} to check missing bars",
            }
        ]

    if df.is_empty() or "event_time" not in df.columns:
        return [
            {
                "check": "missing_bars",
                "severity": "error",
                "count": len(expected),
                "message": f"No bars found; {len(expected)} trading days expected",
            }
        ]

    actual = set(
        df["event_time"]
        .cast(pl.Datetime("us", time_zone="UTC"))
        .dt.strftime("%Y-%m-%d")
        .to_list()
    )
    missing = expected - actual
    if not missing:
        return []
    sample = sorted(missing)[:5]
    return [
        {
            "check": "missing_bars",
            "severity": "warning",
            "count": len(missing),
            "message": (
                f"{len(missing)} trading days missing for {mic}. "
                f"First few: {', '.join(sample)}"
            ),
        }
    ]


# ── 3. Duplicate observations ─────────────────────────────────────────────────


def check_duplicates(
    df: pl.DataFrame, key_cols: list[str] | None = None
) -> IssueList:
    """Flag exact-duplicate rows on the given key columns."""
    keys = key_cols or ["instrument_id", "event_time", "source_id"]
    available_keys = [c for c in keys if c in df.columns]
    if not available_keys:
        return []
    dupes = df.filter(pl.struct(available_keys).is_duplicated())
    if dupes.is_empty():
        return []
    return [
        {
            "check": "duplicates",
            "severity": "warning",
            "count": len(dupes),
            "message": f"{len(dupes)} duplicate rows on {available_keys}",
        }
    ]


# ── 4. Timezone / session boundary ────────────────────────────────────────────


def check_timezone_consistency(df: pl.DataFrame, mic: str) -> IssueList:
    """Check that event_times are on expected trading days (not weekends in UTC)."""
    if df.is_empty() or "event_time" not in df.columns:
        return []
    weekends = df.filter(
        pl.col("event_time")
        .cast(pl.Datetime("us", time_zone="UTC"))
        .dt.weekday()
        .is_in([6, 7])  # Saturday=6, Sunday=7 in Polars ISO weekday
    )
    if weekends.is_empty():
        return []
    return [
        {
            "check": "timezone_consistency",
            "severity": "warning",
            "count": len(weekends),
            "message": (
                f"{len(weekends)} bars fall on weekends (UTC). "
                "Verify timezone handling for the market's local time zone."
            ),
        }
    ]


# ── 5. Corporate-action consistency ───────────────────────────────────────────


def check_corporate_actions(
    df: pl.DataFrame,
    max_ratio: float = 10.0,
) -> IssueList:
    """
    Flag large close→close price jumps that may indicate unadjusted splits.
    A ratio > max_ratio between consecutive closes on the same instrument is suspicious.
    """
    if df.is_empty():
        return []
    required = {"instrument_id", "event_time", "close"}
    if not required.issubset(set(df.columns)):
        return []

    df_sorted = df.sort(["instrument_id", "event_time"])
    close_col = pl.col("close").cast(pl.Float64, strict=False)
    lagged = close_col.shift(1).over("instrument_id")
    ratio = (close_col / lagged).abs()
    suspicious = df_sorted.with_columns(ratio.alias("_ratio")).filter(
        (pl.col("_ratio") > max_ratio) | (pl.col("_ratio") < 1.0 / max_ratio)
    )
    if suspicious.is_empty():
        return []
    return [
        {
            "check": "corporate_actions",
            "severity": "warning",
            "count": len(suspicious),
            "message": (
                f"{len(suspicious)} bar(s) show price ratio > {max_ratio}x vs prior close. "
                "Verify corporate-action adjustments."
            ),
        }
    ]


# ── 6. Survivorship bias ──────────────────────────────────────────────────────


def check_survivorship(
    universe_instruments: list[str],
    all_known_instruments: list[str],
) -> IssueList:
    """
    Warn if the universe contains only currently-listed instruments.
    Pass all_known_instruments including delisted ones from a PIT universe source.
    """
    universe_set = set(universe_instruments)
    all_set = set(all_known_instruments)
    delisted = all_set - universe_set
    if not delisted:
        return [
            {
                "check": "survivorship",
                "severity": "warning",
                "count": 0,
                "message": (
                    "No delisted instruments found in universe history. "
                    "If using a current-constituents-only source, backtests may have "
                    "survivorship bias. Use a pit_level='full' universe provider."
                ),
            }
        ]
    return []


# ── 7. Outliers and stale prices ──────────────────────────────────────────────


def check_outliers(df: pl.DataFrame, z_threshold: float = 10.0) -> IssueList:
    """Flag returns more than z_threshold standard deviations from zero."""
    if df.is_empty() or "close" not in df.columns:
        return []
    close = df["close"].cast(pl.Float64, strict=False).drop_nulls()
    if len(close) < 10:
        return []
    ret = close.pct_change().drop_nulls()
    mean = ret.mean()
    std = ret.std()
    if std == 0 or std is None:
        return []
    z = ((ret - mean) / std).abs()
    outlier_count = int((z > z_threshold).sum())
    if outlier_count == 0:
        return []
    return [
        {
            "check": "outliers",
            "severity": "warning",
            "count": outlier_count,
            "message": (
                f"{outlier_count} return(s) exceed {z_threshold}σ. "
                "Check for data errors or unadjusted corporate actions."
            ),
        }
    ]


def check_stale_prices(df: pl.DataFrame, max_stale_days: int = 5) -> IssueList:
    """Flag runs of identical consecutive closes longer than max_stale_days."""
    if df.is_empty() or "close" not in df.columns:
        return []
    close = df.sort("event_time")["close"].cast(pl.Float64, strict=False)
    is_same = (close == close.shift(1)).fill_null(False)
    rle_series = is_same.rle()
    # rle() returns struct Series with fields 'len' and 'value'
    lengths = rle_series.struct.field("len").to_list()
    values = rle_series.struct.field("value").to_list()
    long_runs = [l for l, v in zip(lengths, values) if v and l >= max_stale_days]
    if not long_runs:
        return []
    return [
        {
            "check": "stale_prices",
            "severity": "warning",
            "count": len(long_runs),
            "message": (
                f"{len(long_runs)} run(s) of {max_stale_days}+ identical consecutive closes. "
                "May indicate stale/missing data."
            ),
        }
    ]


# ── Composite runner ──────────────────────────────────────────────────────────


def run_all_checks(
    df: pl.DataFrame,
    as_of: datetime,
    snapshot_id: str,
    mic: str | None = None,
    since: datetime | None = None,
    until: datetime | None = None,
) -> "DataQualityReport":
    from learntrade.core.types import DataQualityReport

    all_issues: IssueList = []

    all_issues += check_leakage(df, as_of)
    all_issues += check_duplicates(df)
    if mic:
        all_issues += check_timezone_consistency(df, mic)
        if since and until:
            all_issues += check_missing_bars(df, mic, since, until)
    if "close" in df.columns:
        all_issues += check_corporate_actions(df)
        all_issues += check_outliers(df)
        all_issues += check_stale_prices(df)

    issues = [i for i in all_issues if i["severity"] == "error"]
    warnings = [i for i in all_issues if i["severity"] == "warning"]

    return DataQualityReport(
        snapshot_id=snapshot_id,
        as_of=as_of,
        issues=issues,
        warnings=warnings,
        passed=len(issues) == 0,
    )
