"""
Do the buy and sell zones actually work? Test the rules on history.

For every stock and every past date the zone rules are evaluated with the same code that draws
today's zones (``zones.zone_arrays``), using only data up to that date. When the price was IN a
buy zone, what did the stock do over the next 10 / 30 / 120 trading days compared with the market
index? And compared with a random stock on that same day (the baseline)?

For each rule (a time frame plus a state such as "in the buy zone") this reports:

  cases         how many stock-days were in that state
  hit_rate      share that beat the index over the horizon (for sell zones: share that LAGGED it)
  baseline      the same share for all stock-days, so "54% vs 50%" can be read at a glance
  edge          average excess return versus the same-day average stock (sell zones: reversed
                so a positive edge always means the rule helped)
  t             overlap-corrected significance of that edge across dates
  evidence      "supported" (t >= 2 and both halves of history agree), "weak" (t >= 1 and
                agree) or "none"

Stocks in the same state on the same date are one observation, not many, because they move
together. Returns of neighbouring days overlap, so the effective number of independent periods is
the number of dates divided by the horizon.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from learntrade.core.types import InstrumentId
from learntrade.quant.zones import HORIZON_DAYS, HORIZONS, clean_bars, state_arrays, zone_arrays

RULES = {
    # (state, which side) -> text. side "buy": a good call means the stock beat the market.
    "in_buy_zone": ("buy", "Price in the buy zone"),
    "buy_zone_downtrend": ("buy", "Price in the buy zone while the trend is down"),
    "in_sell_zone": ("sell", "Price in the sell zone"),
    "above_sell_zone": ("sell", "Price above the sell zone"),
    "below_stop": ("sell", "Price below the stop"),
}
SAMPLE_EVERY = 3       # evaluate every 3rd trading day: neighbouring days say almost the same thing
MIN_CASES = 40
T_SUPPORTED, T_WEAK = 2.0, 1.0


def _cache_path(data_dir: Path, mic: str) -> Path:
    return Path(data_dir) / f"zone_stats_{mic}.json"


def collect(store: Any, mic: str, now: datetime, since: datetime | None = None) -> pl.DataFrame:
    """One row per stock-day: date, horizon states and forward excess returns for each horizon."""
    members = [str(i) for i in store.get_model_union(mic, now)]
    since = since or now - timedelta(days=366 * 9)
    bars = store.query_bars([InstrumentId(i) for i in members], as_of=now, since=since)
    if bars.is_empty():
        return pl.DataFrame()
    from learntrade.markets.loader import get_pack
    bm = get_pack(mic).benchmark
    bench = None
    if bm:
        b = clean_bars(store.query_bars([InstrumentId(bm)], as_of=now, since=since))
        if not b.is_empty():
            bench = b.select(["event_time", pl.col("close").alias("_bm")])
    frames = []
    for key, g in bars.group_by("instrument_id", maintain_order=True):
        iid = str(key[0] if isinstance(key, tuple) else key)
        g = clean_bars(g)
        if g.height < 260:
            continue
        z = zone_arrays(g)
        n = g.height
        idx = np.arange(n)
        cols: dict[str, Any] = {"date": g["event_time"].to_numpy(), "close": z["close"]}
        keep = (idx % SAMPLE_EVERY == 0)
        c = z["close"]
        if bench is not None:
            j = g.select("event_time").join(bench, on="event_time", how="left")["_bm"].to_numpy().astype(float)
        else:
            j = None
        for h in HORIZONS:
            days = HORIZON_DAYS[h]
            fwd = np.full(n, np.nan)
            fwd[:-days] = c[days:] / c[:-days] - 1
            if j is not None:
                bf = np.full(n, np.nan)
                bf[:-days] = j[days:] / j[:-days] - 1
                fwd = fwd - bf
            cols[f"{h}_state"] = state_arrays(z, h)
            cols[f"{h}_ret"] = fwd
        df = (pl.DataFrame(cols).filter(pl.Series(keep)).with_columns(pl.lit(iid).alias("instrument_id"))
              .with_columns([pl.col(f"{h}_ret").fill_nan(None) for h in HORIZONS]))
        frames.append(df)
    return pl.concat(frames) if frames else pl.DataFrame()


def _rule_stats(df: pl.DataFrame, horizon: str, state: str, side: str) -> dict[str, Any] | None:
    days = HORIZON_DAYS[horizon]
    base = df.filter(pl.col(f"{horizon}_ret").is_not_null() & (pl.col(f"{horizon}_state") != "none"))
    if base.is_empty():
        return None
    sel = base.filter(pl.col(f"{horizon}_state") == state)
    if sel.is_empty():
        return None            # this state cannot occur for this time frame
    if sel.height < MIN_CASES:
        return {"cases": int(sel.height), "evidence": "none", "note": "too few cases to judge"}
    rcol = f"{horizon}_ret"
    # Each date's market-wide average is the baseline for the cases on that date.
    day_mean = base.group_by("date").agg(pl.col(rcol).mean().alias("_m"))
    sel = sel.join(day_mean, on="date")
    sel = sel.with_columns((pl.col(rcol) - pl.col("_m")).alias("_edge"))
    sgn = 1.0 if side == "buy" else -1.0
    per_date = sel.group_by("date").agg(pl.col("_edge").mean()).sort("date")
    e = per_date["_edge"].to_numpy() * sgn
    n_eff = max(len(e) / days, 1.0)
    sd = float(np.std(e, ddof=1)) if len(e) > 2 else float("nan")
    t = float(np.mean(e) / (sd / math.sqrt(n_eff))) if sd and sd > 0 and n_eff >= 2 else float("nan")
    half = len(e) // 2
    agree = bool(half > 5 and np.sign(np.mean(e[:half])) == np.sign(np.mean(e[half:])) == np.sign(np.mean(e)))
    r = sel[rcol].to_numpy()
    hit = float(np.mean(r > 0)) if side == "buy" else float(np.mean(r < 0))
    allr = base[rcol].to_numpy()
    base_hit = float(np.mean(allr > 0)) if side == "buy" else float(np.mean(allr < 0))
    ev = ("supported" if (t >= T_SUPPORTED and agree) else "weak" if (t >= T_WEAK and agree) else "none")
    if np.isnan(t) or len(e) < 30:
        ev = "none"          # too few distinct dates: the cases cluster in a handful of days
    return {
        "cases": int(sel.height), "stocks": int(sel["instrument_id"].n_unique()),
        "dates": int(len(e)), "hit_rate": round(hit, 4), "baseline": round(base_hit, 4),
        "mean_excess": round(float(np.mean(r)), 4), "edge": round(float(np.mean(e)), 4),
        "t": None if np.isnan(t) else round(t, 2), "halves_agree": agree, "evidence": ev,
        **({"note": "the cases fall on very few distinct dates, so the numbers are unreliable"}
           if len(e) < 30 else {}),
    }


def run(store: Any, mic: str, data_dir: Path, now: datetime | None = None,
        since: datetime | None = None) -> dict[str, Any]:
    """Test every rule and save the result next to the data."""
    now = now or datetime.now(tz=timezone.utc)
    df = collect(store, mic, now, since)
    if df.is_empty():
        raise ValueError(f"No price history to test the zones on for {mic}. Pull prices first.")
    rules: dict[str, dict[str, Any]] = {}
    for h in HORIZONS:
        rules[h] = {}
        for state, (side, text) in RULES.items():
            st = _rule_stats(df, h, state, side)
            if st is not None:
                rules[h][state] = {**st, "side": side, "text": text}
    out = {
        "market": mic, "computed_at": now.isoformat(timespec="seconds"),
        "data_from": str(df["date"].min())[:10], "data_through": str(df["date"].max())[:10],
        "stocks": int(df["instrument_id"].n_unique()), "rules": rules,
        "method": "Excess return vs the market index over the next 10/30/120 trading days, "
                  "measured against the average stock on the same day.",
    }
    _cache_path(data_dir, mic).write_text(json.dumps(out, indent=2))
    return out


def load(data_dir: Path, mic: str) -> dict[str, Any] | None:
    try:
        return json.loads(_cache_path(data_dir, mic).read_text())
    except (FileNotFoundError, ValueError):
        return None


def track_record(stats: dict[str, Any] | None, horizon: str, state: str) -> dict[str, Any] | None:
    """The tested record for one rule, with a one-line plain-English summary."""
    r = ((stats or {}).get("rules") or {}).get(horizon, {}).get(state)
    if not r:
        return None
    out = dict(r)
    if r.get("cases", 0) >= MIN_CASES and r.get("hit_rate") is not None:
        verb = "beat" if r["side"] == "buy" else "lagged"
        out["summary"] = (
            f"{r['cases']:,} past cases ({stats['data_from'][:4]}–{stats['data_through'][:4]}): "
            f"{r['hit_rate']:.0%} {verb} the market over {HORIZON_DAYS[horizon]} trading days, "
            f"against {r['baseline']:.0%} for an ordinary day.")
    else:
        out["summary"] = "Too few past cases to judge this rule."
    out["verdict"] = {
        "supported": "Held up in testing",
        "weak": "Slight edge in testing, not conclusive",
        "none": "No proven edge in testing",
    }[out["evidence"]]
    return out
