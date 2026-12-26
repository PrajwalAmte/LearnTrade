"""
Factor profile: where a stock stands against the market, measured not predicted.

For any stock (and, with price data only, any ETF or fund), six plain questions answered as a
percentile against the market's reference group (the stocks the model learns from, e.g. the
Nifty 500):

  Momentum  how strong has its price trend been over the last year (skipping the last month)
  Value     how cheap is it for its earnings and assets (earnings yield, book/price)
  Quality   how profitable and cash-generating is it, and how little debt (ROE, margins, cash flow)
  Growth    how fast are sales and profit growing
  Risk      how much does it swing, and how far has it fallen from highs
  Size      how large is the company (market value)

Percentiles are facts about today, so they never need the evidence gate that forecasts do: a
stock that is "cheap, small, high-risk" is cheap, small and high-risk whether or not any model
can predict returns. Funds and ETFs get Momentum and Risk only (they have no earnings).
"""

from __future__ import annotations

import json
import math
from contextlib import suppress
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from learntrade.core.types import InstrumentId
from learntrade.data.freshness import price_dates, stamp
from learntrade.data.store import PITStore, by_stock

FACTORS = ("momentum", "value", "quality", "growth", "risk", "size")
PRICE_ONLY_FACTORS = ("momentum", "risk")

METRICS = (
    "mom_12_1", "volatility", "neg_drawdown",
    "earnings_yield", "book_to_price", "roe", "gross_margin", "cfo_to_assets", "debt_to_assets",
    "rev_growth", "earn_growth", "log_market_value",
)

# Which metrics make up each factor; ("-", m) means a LOWER value is better/higher percentile.
_COMPONENTS: dict[str, list[tuple[str, str]]] = {
    "momentum": [("+", "mom_12_1")],
    "value": [("+", "earnings_yield"), ("+", "book_to_price")],
    "quality": [("+", "roe"), ("+", "gross_margin"), ("+", "cfo_to_assets"), ("-", "debt_to_assets")],
    "growth": [("+", "rev_growth"), ("+", "earn_growth")],
    "risk": [("+", "volatility"), ("+", "neg_drawdown")],
    "size": [("+", "log_market_value")],
}

_WORDS: dict[str, tuple[str, str, str, str, str]] = {   # bottom fifth ... top fifth
    "momentum": ("Weak trend", "Below-average trend", "Average trend", "Above-average trend", "Strong trend"),
    "value": ("Expensive", "Somewhat expensive", "Fairly priced", "Somewhat cheap", "Cheap"),
    "quality": ("Weak", "Below average", "Average", "Above average", "Strong"),
    "growth": ("Shrinking or slow", "Below-average growth", "Average growth", "Above-average growth",
               "Fast growing"),
    "risk": ("Calm", "Below-average swings", "Average swings", "Above-average swings", "Very volatile"),
    "size": ("Among the smallest", "Smaller than most", "Mid-sized", "Larger than most", "Among the largest"),
}


def _band(p: float) -> int:
    return 0 if p < 20 else 1 if p < 40 else 2 if p < 60 else 3 if p < 80 else 4


def describe(factor: str, percentile: float | None) -> str | None:
    return None if percentile is None else _WORDS[factor][_band(percentile)]


# ── Raw metrics from prices and statements ───────────────────────────────────────────────────

def metrics_for(store: PITStore, ids: list[str], now: datetime) -> dict[str, dict[str, float | None]]:
    """Raw factor inputs for each instrument id that has prices (others are left out)."""
    from learntrade.features.fundamentals import FUNDAMENTAL_FEATURES, attach_fundamentals

    if not ids:
        return {}
    bars = store.query_bars([InstrumentId(i) for i in ids], as_of=now, since=now - timedelta(days=420))
    if bars.is_empty():
        return {}
    bars = (bars.with_columns(pl.col("close").cast(pl.Float64, strict=False))
                .drop_nulls("close").filter(pl.col("close") > 0)
                .sort(["instrument_id", "event_time"]))
    out: dict[str, dict[str, float | None]] = {}
    last_rows: list[dict[str, Any]] = []
    for iid, g in by_stock(bars).items():
        c = g["close"].to_numpy()
        m: dict[str, float | None] = {k: None for k in METRICS}
        if len(c) >= 253:
            m["mom_12_1"] = float(c[-22] / c[-253] - 1)
        if len(c) >= 60:
            tail = c[-253:]
            r = np.diff(np.log(tail))
            m["volatility"] = float(np.std(r, ddof=1) * math.sqrt(252))
            m["neg_drawdown"] = float(-(tail / np.maximum.accumulate(tail) - 1).min())
        out[iid] = m
        last_rows.append({"instrument_id": iid, "event_time": now, "close": float(c[-1])})
    try:
        stmts = store.query_fundamentals(now, [InstrumentId(i) for i in out], period="annual")
        if not stmts.is_empty():
            att = attach_fundamentals(pl.DataFrame(last_rows), stmts, "event_time",
                                      splits=store.query_splits())
            for row in att.iter_rows(named=True):
                for k in FUNDAMENTAL_FEATURES:
                    v = row.get(k)
                    if v is not None and not (isinstance(v, float) and math.isnan(v)):
                        out[str(row["instrument_id"])][k] = float(v)
    except Exception:
        pass
    return out


# ── Reference distribution (the market's stocks), cached per day of data ──────────────────────

def reference(store: PITStore, mic: str, data_dir: Path, now: datetime) -> dict[str, Any]:
    """Sorted values of each metric across the market's reference group."""
    members = [str(i) for i in store.get_model_current(mic, now)]
    newest = store.newest_bars(members)
    dated, key = price_dates(newest, now.date()), stamp(newest)
    cache = Path(data_dir) / f"profile_ref_{mic}.json"
    try:
        d = json.loads(cache.read_text())
        if d.get("key") == key:
            return d
    except (FileNotFoundError, ValueError):
        pass
    mets = metrics_for(store, members, now)
    values = {k: sorted(v[k] for v in mets.values() if v.get(k) is not None) for k in METRICS}
    d = {"key": key, "market": mic, "n": len(mets),
         "as_of": dated["date"] if dated else "none", "values": values}
    with suppress(OSError):
        cache.write_text(json.dumps(d))
    return d


def _percentile(values: list[float], v: float) -> float:
    arr = np.asarray(values)
    lo, hi = np.searchsorted(arr, v, "left"), np.searchsorted(arr, v, "right")
    return float(100.0 * (lo + hi) / 2.0 / len(arr))


def profile_from_metrics(m: dict[str, float | None], ref: dict[str, Any],
                         company: bool = True) -> dict[str, Any]:
    """Percentile of each factor for one stock's raw metrics against the reference."""
    vals = ref.get("values") or {}
    factors: dict[str, Any] = {}
    for name in (FACTORS if company else PRICE_ONLY_FACTORS):
        pcts: list[float] = []
        for sign, metric in _COMPONENTS[name]:
            v, pool = m.get(metric), vals.get(metric) or []
            if v is None or len(pool) < 20:
                continue
            p = _percentile(pool, v)
            pcts.append(p if sign == "+" else 100.0 - p)
        pct = float(np.mean(pcts)) if pcts else None
        factors[name] = {"percentile": None if pct is None else round(pct),
                         "label": describe(name, pct)}
    return {
        "factors": factors,
        "reference": {"market": ref.get("market"), "stocks": ref.get("n"), "as_of": ref.get("as_of")},
        "note": None if company else "Funds and ETFs have no earnings, so only trend and risk are measured.",
    }


def comparison_market(store: PITStore, mic: str, now: datetime) -> str:
    """The market whose stocks ``mic``'s are compared with: BSE shares use the NSE list, because
    almost every one of them trades there too and there is no separate BSE list."""
    return "XNSE" if mic == "XBOM" and not store.get_model_current(mic, now) else mic


def profiles(store: PITStore, ids: list[str], mic: str, data_dir: Path, now: datetime | None = None,
             company: dict[str, bool] | None = None) -> dict[str, dict[str, Any]]:
    """Factor profile for each id (those with prices). ``company[id] = False`` marks funds/ETFs."""
    now = now or datetime.now(tz=UTC)
    ref = reference(store, comparison_market(store, mic, now), data_dir, now)
    if not ref.get("n"):
        return {}
    company = company or {}
    return {i: profile_from_metrics(m, ref, company.get(i, True))
            for i, m in metrics_for(store, ids, now).items()}
