"""
Stocks worth a look right now: names in a buy zone with quality behind them.

Scans the market's reference stocks (the Nifty 500 for India, the S&P 500 for the US), draws the
zones for each, and lists two kinds of idea:

  * Pullbacks: in an uptrend, price has come back into the swing buy zone, and quality is at least
    average against the market.
  * Cheap and sound: price is in the cheapest part of its own 3-year range (long-term buy zone)
    while quality and value are both above average against the market.

These are places to start looking, with the track record of the rule next to each, not
recommendations. Stocks you already own are left out.
"""

from __future__ import annotations

import json
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from learntrade.core.types import InstrumentId
from learntrade.data.freshness import price_dates, stamp
from learntrade.data.store import PITStore, by_stock
from learntrade.quant.profile import comparison_market, profiles
from learntrade.quant.zone_backtest import track_record
from learntrade.quant.zones import HISTORY, zones_now


def _scan(store: PITStore, mic: str, data_dir: Path, now: datetime) -> list[dict[str, Any]]:
    members = [str(i) for i in store.get_model_current(mic, now)]
    bars = store.query_bars([InstrumentId(i) for i in members], as_of=now, since=now - HISTORY)
    rows: list[dict[str, Any]] = []
    for iid, g in by_stock(bars).items():
        z = zones_now(g)
        if not z:
            continue
        swing, long = z["horizons"].get("swing", {}), z["horizons"].get("long", {})
        rows.append({"id": iid, "symbol": iid.split(":")[-1], "price": z["price"], "trend": z["trend"],
                     "swing_state": swing.get("state"), "swing_buy": swing.get("buy"),
                     "swing_stop": swing.get("stop"),
                     "long_state": long.get("state"), "long_buy": long.get("buy")})
    cheap = [r for r in rows if "in_buy_zone" in (r["swing_state"], r["long_state"])]
    measured = profiles(store, [r["id"] for r in cheap], mic, data_dir, now) if cheap else {}
    return [{**r, "profile": {k: v["percentile"] for k, v in measured[r["id"]]["factors"].items()}}
            for r in cheap if r["id"] in measured]


def ideas_market(store: PITStore, ids: list[str], now: datetime) -> str | None:
    """The market to look for ideas in: the one with a stock list that most holdings belong to."""
    mics = [comparison_market(store, i.split(":")[0], now) for i in ids if not i.startswith("AMFI:")]
    listed = [m for m in mics if store.get_model_current(m, now)]
    return max(sorted(set(listed)), key=listed.count) if listed else None


def ideas(store: PITStore, mic: str, data_dir: Path, stats: dict[str, Any] | None,
          held: set[str] | None = None, now: datetime | None = None, limit: int = 8) -> dict[str, Any]:
    now = now or datetime.now(tz=UTC)
    newest = store.newest_bars(store.get_model_current(mic, now))
    dated, key = price_dates(newest, now.date()), stamp(newest)
    cache = Path(data_dir) / f"ideas_{mic}.json"
    scan: list[dict[str, Any]] | None = None
    try:
        d = json.loads(cache.read_text())
        if d.get("key") == key:
            scan = d["scan"]
    except (FileNotFoundError, ValueError):
        pass
    if scan is None:
        scan = _scan(store, mic, data_dir, now)
        with suppress(OSError):
            cache.write_text(json.dumps({"key": key, "scan": scan}))

    def quality(r: dict[str, Any]) -> float:
        return r["profile"].get("quality") or 0

    def value(r: dict[str, Any]) -> float:
        return r["profile"].get("value") or 0

    new = sorted((r for r in scan if r["id"] not in (held or ())), key=lambda r: -(quality(r) + value(r)))
    pull = [r for r in new if r["swing_state"] == "in_buy_zone" and r["trend"] == "up" and quality(r) >= 50]
    cheap = [r for r in new if r["long_state"] == "in_buy_zone" and quality(r) >= 55 and value(r) >= 50]
    return {
        "market": mic, "as_of": dated["date"] if dated else "none",
        "scanned": len(newest),             # every stock looked at, not just the hits
        "pullbacks": pull[:limit], "pullbacks_total": len(pull),
        "cheap_and_sound": cheap[:limit], "cheap_total": len(cheap),
        "pullback_record": track_record(stats, "swing", "in_buy_zone"),
        "cheap_record": track_record(stats, "long", "in_buy_zone"),
    }
