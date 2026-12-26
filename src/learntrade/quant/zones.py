"""
Buy and sell zones for three time frames, computed from price history only.

A zone is a price RANGE with a definition anyone can check, not a forecast:

  Short term  (about 2 weeks):  buy near the last 10 days' low, sell near their high.
  Swing       (about 6 weeks):  buy on a pullback to the 50-day average in an uptrend (or near
                                the 20-day low when the trend is down); sell near the 60-day high.
  Long term   (about 6 months): buy in the cheapest part of the stock's own 3-year price range,
                                sell in the dearest part.

Distances are scaled by the stock's typical daily move (ATR, the 14-day average true range) so a
calm stock gets a narrow zone and a wild one a wide zone. Every zone also has a stop level: the
price below which the reason for buying there no longer holds.

The same function computes the levels for every past date, so the rules can be tested on history
(see ``zone_backtest``) with exactly the code that draws today's zones.
"""

from __future__ import annotations

import math
from datetime import timedelta
from typing import Any

import numpy as np
import polars as pl

HORIZONS = ("short", "swing", "long")
# Trading days the rule is judged over, and how it is described to the user.
HORIZON_DAYS = {"short": 10, "swing": 30, "long": 120}
HORIZON_LABELS = {"short": "Short term (about 2 weeks)", "swing": "Swing (about 6 weeks)",
                  "long": "Long term (about 6 months)"}
MIN_BARS = 60          # fewer than this and no zones are drawn
LONG_WINDOW = 756      # 3 years of trading days
HISTORY = timedelta(days=1150)     # what to load to draw every zone


def _f(x: Any) -> float:
    try:
        v = float(x)
        return v if math.isfinite(v) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def zone_arrays(df: pl.DataFrame) -> dict[str, np.ndarray]:
    """
    Levels for EVERY row of one stock's bars (columns: high, low, close; oldest first).

    Returns arrays aligned to the rows: close, atr, sma20, sma50, sma200, uptrend, and for each
    horizon ``{h}_buy_lo/hi``, ``{h}_sell_lo/hi``, ``{h}_stop``. NaN where history is too short.
    """
    d = df.select([
        pl.col("high").cast(pl.Float64, strict=False), pl.col("low").cast(pl.Float64, strict=False),
        pl.col("close").cast(pl.Float64, strict=False),
    ])
    # A missing high/low (some sources) falls back to the close.
    d = d.with_columns([pl.col("high").fill_null(pl.col("close")), pl.col("low").fill_null(pl.col("close"))])
    prev = pl.col("close").shift(1)
    tr = pl.max_horizontal(pl.col("high") - pl.col("low"), (pl.col("high") - prev).abs(),
                           (pl.col("low") - prev).abs())
    # Funds and NAV series have no intraday range: fall back to close-to-close moves.
    flat = (pl.col("high") - pl.col("low")).abs().sum() == 0
    d = d.with_columns(pl.when(flat).then((pl.col("close") - prev).abs()).otherwise(tr).alias("_tr"))
    d = d.with_columns([
        pl.col("_tr").rolling_mean(14, min_samples=14).alias("atr"),
        pl.col("close").rolling_mean(20, min_samples=20).alias("sma20"),
        pl.col("close").rolling_mean(50, min_samples=50).alias("sma50"),
        pl.col("close").rolling_mean(200, min_samples=200).alias("sma200"),
        pl.col("low").rolling_min(10, min_samples=10).alias("low10"),
        pl.col("high").rolling_max(10, min_samples=10).alias("high10"),
        pl.col("low").rolling_min(20, min_samples=20).alias("low20"),
        pl.col("high").rolling_max(60, min_samples=60).alias("high60"),
        pl.col("close").rolling_quantile(0.05, window_size=LONG_WINDOW, min_samples=250).alias("q05"),
        pl.col("close").rolling_quantile(0.30, window_size=LONG_WINDOW, min_samples=250).alias("q30"),
        pl.col("close").rolling_quantile(0.80, window_size=LONG_WINDOW, min_samples=250).alias("q80"),
        pl.col("close").rolling_quantile(0.95, window_size=LONG_WINDOW, min_samples=250).alias("q95"),
    ])
    a = {c: d[c].to_numpy().astype(float) for c in d.columns}
    atr, close = a["atr"], a["close"]
    sma50, sma200 = a["sma50"], a["sma200"]
    # Uptrend: above the 50-day average, and the 50-day above the 200-day when there is one.
    up = (close > sma50) & np.where(np.isnan(sma200), True, sma50 > sma200)
    out: dict[str, np.ndarray] = {"close": close, "atr": atr, "sma20": a["sma20"], "sma50": sma50,
                                  "sma200": sma200, "uptrend": up.astype(float)}
    # Short term
    out["short_buy_lo"] = a["low10"]
    out["short_buy_hi"] = a["low10"] + 0.5 * atr
    out["short_sell_lo"] = a["high10"] - 0.5 * atr
    out["short_sell_hi"] = a["high10"]
    out["short_stop"] = out["short_buy_lo"] - 1.0 * atr
    # Swing
    out["swing_buy_lo"] = np.where(up, sma50 - 0.5 * atr, a["low20"] - 0.25 * atr)
    out["swing_buy_hi"] = np.where(up, sma50 + 0.5 * atr, a["low20"] + 0.5 * atr)
    out["swing_sell_lo"] = a["high60"] - 0.75 * atr
    out["swing_sell_hi"] = a["high60"]
    out["swing_stop"] = out["swing_buy_lo"] - 1.0 * atr
    # Long term: the stock's own 3-year price range
    out["long_buy_lo"] = a["q05"]
    out["long_buy_hi"] = a["q30"]
    out["long_sell_lo"] = a["q80"]
    out["long_sell_hi"] = a["q95"]
    out["long_stop"] = a["q05"] - 2.0 * atr
    return out


def state_arrays(z: dict[str, np.ndarray], horizon: str) -> np.ndarray:
    """Where the close sits against the zones, as strings, for every row."""
    c = z["close"]
    lo, hi = z[f"{horizon}_buy_lo"], z[f"{horizon}_buy_hi"]
    slo, shi = z[f"{horizon}_sell_lo"], z[f"{horizon}_sell_hi"]
    stop = z[f"{horizon}_stop"]
    ok = ~(np.isnan(lo) | np.isnan(hi) | np.isnan(slo) | np.isnan(shi) | np.isnan(c))
    st = np.full(c.shape, "none", dtype=object)
    st[ok] = "between"
    st[ok & (c > shi)] = "above_sell_zone"
    st[ok & (c >= slo) & (c <= shi)] = "in_sell_zone"
    st[ok & (c < lo)] = "below_buy_zone"
    st[ok & (c >= lo) & (c <= hi)] = "in_buy_zone"
    # Short-term and swing buy zones are only good entries in an uptrend. In a downtrend the zone
    # is the 20-day low, i.e. "catching a falling knife", so it is its own state with its own record.
    if horizon in ("short", "swing"):
        st[(st == "in_buy_zone") & (z["uptrend"] == 0)] = "buy_zone_downtrend"
    st[ok & ~np.isnan(stop) & (c < stop)] = "below_stop"
    return st


_STATE_TEXT = {
    "in_buy_zone": "In the buy zone",
    "buy_zone_downtrend": "In the buy zone, but the trend is down",
    "below_buy_zone": "Below the buy zone (support is breaking)",
    "below_stop": "Below the stop level",
    "between": "Between the buy and sell zones",
    "in_sell_zone": "In the sell zone",
    "above_sell_zone": "Above the sell zone (extended)",
    "none": "Not enough history",
}


def _basis(horizon: str, z: dict[str, np.ndarray], i: int) -> list[str]:
    up = bool(z["uptrend"][i])
    if horizon == "short":
        return ["Buy zone: the last 10 days' low plus half a typical daily move.",
                "Sell zone: the last 10 days' high, less half a typical daily move.",
                "Stop: one typical daily move below the buy zone."]
    if horizon == "swing":
        buy = ("Buy zone: a pullback to the 50-day average (the trend is up)." if up else
               "Buy zone: near the 20-day low. The trend is not up, so wait for it to turn.")
        return [buy, "Sell zone: just under the 60-day high.",
                "Stop: one typical daily move below the buy zone."]
    return ["Buy zone: the cheapest 30% of the stock's own 3-year price range.",
            "Sell zone: the dearest 20% of that range.",
            "Stop: two typical daily moves below the cheapest 5%."]


def clean_bars(df: pl.DataFrame) -> pl.DataFrame:
    """Oldest first, one row per day, rows without a usable close dropped (the newest bar from
    a price source is often an unfinished one with no close)."""
    df = df.with_columns(pl.col("close").cast(pl.Float64, strict=False)).sort("event_time")
    return df.filter(pl.col("close").is_not_null() & (pl.col("close") > 0))


def zones_now(df: pl.DataFrame) -> dict[str, Any] | None:
    """Today's zones for one stock (bars oldest first). None if there is too little history."""
    df = clean_bars(df)
    if df.height < MIN_BARS:
        return None
    z = zone_arrays(df)
    i = df.height - 1
    close = float(z["close"][i])
    out: dict[str, Any] = {
        "price": round(close, 2),
        "atr": None if np.isnan(z["atr"][i]) else round(float(z["atr"][i]), 2),
        "atr_pct": None if np.isnan(z["atr"][i]) else round(float(z["atr"][i]) / close, 4),
        "trend": ("up" if z["uptrend"][i] else
                  "down" if (not np.isnan(z["sma50"][i]) and close < z["sma50"][i]) else "sideways"),
        "sma50": None if np.isnan(z["sma50"][i]) else round(float(z["sma50"][i]), 2),
        "sma200": None if np.isnan(z["sma200"][i]) else round(float(z["sma200"][i]), 2),
        "horizons": {},
    }
    for h in HORIZONS:
        vals = {k: z[f"{h}_{k}"][i] for k in ("buy_lo", "buy_hi", "sell_lo", "sell_hi", "stop")}
        if any(np.isnan(v) for v in vals.values()):
            continue
        state = str(state_arrays(z, h)[i])
        edge = {k: round(float(v), 2) for k, v in vals.items()}
        out["horizons"][h] = {
            "label": HORIZON_LABELS[h], "days": HORIZON_DAYS[h],
            "buy": [edge["buy_lo"], edge["buy_hi"]], "sell": [edge["sell_lo"], edge["sell_hi"]],
            "stop": edge["stop"],
            "state": state, "state_text": _STATE_TEXT[state],
            "to_buy_pct": round(float(vals["buy_hi"] / close - 1), 4),    # negative = below today's price
            "to_sell_pct": round(float(vals["sell_lo"] / close - 1), 4),
            "basis": _basis(h, z, i),
        }
    return out if out["horizons"] else None
