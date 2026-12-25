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
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from learntrade.core.types import InstrumentId
from learntrade.data.freshness import price_dates, stamp
from learntrade.quant.zone_backtest import track_record
from learntrade.quant.zones import clean_bars, zones_now


def _scan(store: Any, mic: str, data_dir: Path, now: datetime) -> list[dict[str, Any]]:
    from learntrade.quant.profile import profiles

    members = [str(i) for i in store.get_model_current(mic, now)]
    bars = store.query_bars([InstrumentId(i) for i in members], as_of=now,
                            since=now - timedelta(days=1150))
    if bars.is_empty():
        return []
    rows: list[dict[str, Any]] = []
    for key, g in bars.group_by("instrument_id", maintain_order=True):
        iid = str(key[0] if isinstance(key, tuple) else key)
        z = zones_now(clean_bars(g))
        if not z:
            continue
        swing, long_ = z["horizons"].get("swing"), z["horizons"].get("long")
        rows.append({"id": iid, "symbol": iid.split(":")[-1], "price": z["price"], "trend": z["trend"],
                     "swing_state": swing["state"] if swing else None,
                     "swing_buy": swing["buy"] if swing else None, "swing_stop": swing["stop"] if swing else None,
                     "long_state": long_["state"] if long_ else None,
                     "long_buy": long_["buy"] if long_ else None})
    wanted = [r["id"] for r in rows if r["swing_state"] == "in_buy_zone" or r["long_state"] == "in_buy_zone"]
    profs = profiles(store, wanted, mic, data_dir, now) if wanted else {}
    out = []
    for r in rows:
        if r["id"] not in profs:
            continue
        f = profs[r["id"]]["factors"]
        r["profile"] = {k: v["percentile"] for k, v in f.items()}
        out.append(r)
    return out


def ideas(store: Any, mic: str, data_dir: Path, stats: dict[str, Any] | None,
          held: set[str] | None = None, now: datetime | None = None, limit: int = 8) -> dict[str, Any]:
    now = now or datetime.now(tz=timezone.utc)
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
        try:
            cache.write_text(json.dumps({"key": key, "scan": scan}))
        except OSError:
            pass
    held = held or set()
    q = lambda r: (r["profile"].get("quality") or 0)
    v = lambda r: (r["profile"].get("value") or 0)
    pull = [r for r in scan if r["id"] not in held and r["swing_state"] == "in_buy_zone"
            and r["trend"] == "up" and q(r) >= 50]
    cheap = [r for r in scan if r["id"] not in held and r["long_state"] == "in_buy_zone"
             and q(r) >= 55 and v(r) >= 50]
    pull.sort(key=lambda r: -(q(r) + v(r)))
    cheap.sort(key=lambda r: -(q(r) + v(r)))
    return {
        "market": mic, "as_of": dated["date"] if dated else "none", "scanned": len(newest),     # every stock looked at, not just the hits
        "pullbacks": pull[:limit], "pullbacks_total": len(pull),
        "cheap_and_sound": cheap[:limit], "cheap_total": len(cheap),
        "pullback_record": track_record(stats, "swing", "in_buy_zone"),
        "cheap_record": track_record(stats, "long", "in_buy_zone"),
    }
