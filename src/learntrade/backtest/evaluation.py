"""
The honest test behind ``learntrade evaluate``.

Each model learns only from days before a final test period, then ranks the stocks on every day of that
period. All of them, and a plain "buy what rose most lately" rule, are scored on the same stocks, days
and trading costs. Read this table before believing any one model.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import polars as pl

from learntrade.backtest.simulate import simulate
from learntrade.core.errors import friendly_error
from learntrade.core.types import InstrumentId
from learntrade.data.store import PITStore
from learntrade.markets.loader import get_pack
from learntrade.quant.horizons import get_horizon
from learntrade.quant.models import MODELS, Model, RidgeReturnModel
from learntrade.quant.trainer import QuantTrainer
from learntrade.quant.validation import confidence_range, rank_ic_by_date, return_stats, t_stat


@dataclass
class Candidate:
    name: str
    rank_ic: float
    rank_ic_ci: tuple[float, float]
    hit_rate: float
    t_adj: float
    total_return: float
    sharpe: float
    max_dd: float
    cost_drag_bps: float


@dataclass
class EvaluationResult:
    market: str
    horizon: str
    rebalance_every: int
    start: str = ""
    end: str = ""
    n_instruments: int = 0
    candidates: list[Candidate] = field(default_factory=list)
    equal_weight_return: float | None = None
    benchmark_id: str | None = None
    benchmark_return: float | None = None
    notes: list[str] = field(default_factory=list)


def run_evaluation(store: PITStore, market: str, horizon: str, since: datetime, holdout_days: int,
                   models: dict[str, type[Model]] | None = None, top_n: int = 10) -> EvaluationResult:
    if holdout_days <= 0:
        raise ValueError("The test needs at least one untouched day (holdout_days).")
    now, days, pack = datetime.now(tz=UTC), get_horizon(horizon).forward_days, get_pack(market)
    out = EvaluationResult(market, horizon, rebalance_every=days)
    try:        # the data is built once and shared by every candidate
        data = QuantTrainer(store, horizon).build_dataset(market, since, now)
    except Exception as exc:
        out.notes.append(f"Nothing could be evaluated. {friendly_error(exc)}")
        return out
    out.n_instruments = data.n_instruments

    tested: pl.DataFrame | None = None
    for name, model in {"momentum (baseline)": None, **(models or MODELS)}.items():
        trainer = QuantTrainer(store, horizon, model_class=model or RidgeReturnModel,
                               holdout_days=holdout_days)
        try:
            scored = trainer.holdout_signals(data, "model" if model else "momentum")
        except Exception as exc:
            out.notes.append(f"{name}: could not be evaluated. {friendly_error(exc)}")
            continue
        if tested is None:
            tested = scored
            bars = store.query_bars(store.get_model_union(market, now), as_of=now,
                                    since=scored["event_time"].min() - timedelta(days=45))
        daily = rank_ic_by_date(*(scored[c].to_numpy() for c in ("event_time", "signal", "label")))
        if len(daily) < 3:
            out.notes.append(f"{name}: too few days with enough stocks to compare")
            continue
        money = simulate(scored, bars, pack, top_n=top_n, rebalance_every=days)
        stats = return_stats(money.daily_returns)
        out.candidates.append(Candidate(
            name=name, rank_ic=float(np.mean(daily)), rank_ic_ci=confidence_range(daily, min_block=days),
            hit_rate=float(np.mean(daily > 0)), t_adj=t_stat(daily, days),
            total_return=float(np.prod(1.0 + money.daily_returns) - 1.0),
            sharpe=stats["sharpe"], max_dd=stats["max_drawdown"],
            cost_drag_bps=float(np.mean(money.cost_bps) * 252)))

    if tested is not None:
        start, end = tested["event_time"].min(), tested["event_time"].max()
        out.start, out.end = str(start)[:10], str(end)[:10]
        held = [_period_return(bars, i, start, end) for i in tested["instrument_id"].unique()]
        known = [r for r in held if r is not None]
        out.equal_weight_return = float(np.mean(known)) if known else None
        if pack.benchmark:
            index = store.query_bars([InstrumentId(pack.benchmark)], as_of=now,
                                     since=start - timedelta(days=5))
            out.benchmark_id = pack.benchmark
            out.benchmark_return = (None if index.is_empty()
                                    else _period_return(index, pack.benchmark, start, end))
            if out.benchmark_return is None:
                out.notes.append(f"No prices for the index {pack.benchmark}; run `learntrade data pull`.")
    out.notes += [
        "One test window only. A different recent period could rank these differently; "
        "treat gaps between models smaller than their uncertainty ranges as ties.",
        _membership_note(data.membership)]
    return out


def _period_return(bars: pl.DataFrame, instrument: str, start: datetime, end: datetime) -> float | None:
    column = "adj_close" if "adj_close" in bars.columns else "close"
    prices = bars.filter((pl.col("instrument_id") == instrument)
                         & pl.col("event_time").is_between(start, end)).sort("event_time")[column]
    if len(prices) < 2 or float(prices[0]) <= 0:
        return None
    return float(prices[-1]) / float(prices[0]) - 1


def _membership_note(membership: dict[str, Any]) -> str:
    if membership["mode"] != "point_in_time":
        return ("The stock list is today's list. Companies that dropped out in the past are not "
                "included, which tends to make past results look a little better than they were.")
    note = (f"Stock membership is applied date by date ({membership['snapshots']} snapshots), "
            "so each date only uses stocks that were in the list then.")
    missing = 1 - membership["coverage"]
    if missing > 0.05:
        note += (f" {missing:.0%} of past members have no price data (usually delisted), so the picture "
                 "is not complete.")
    return note


def to_markdown(r: EvaluationResult) -> str:
    lines = [
        f"# Out-of-sample evaluation: {r.market} {r.horizon}", "",
        f"Test window: **{r.start} to {r.end}** (never used for fitting). {r.n_instruments} stocks, "
        f"trading every {r.rebalance_every} days, full {r.market} cost model, top stocks held "
        "equal-weight.", "",
        "| Candidate | Rank IC | 95% range | Hit rate | t (adjusted) | Return over window (net) | "
        "Sharpe | Max drawdown | Cost drag (bps/yr) |",
        "|---|---|---|---|---|---|---|---|---|"]
    lines += [
        f"| {c.name} | {c.rank_ic:+.3f} | [{c.rank_ic_ci[0]:+.3f}, {c.rank_ic_ci[1]:+.3f}] | "
        f"{c.hit_rate:.0%} | {c.t_adj:.2f} | {c.total_return:+.1%} | {c.sharpe:.2f} | "
        f"{c.max_dd:.1%} | {c.cost_drag_bps:.0f} |" for c in r.candidates]
    lines.append("")
    if r.equal_weight_return is not None:
        lines.append(f"- Equal-weight all {r.n_instruments} stocks over the window (no costs): "
                     f"**{r.equal_weight_return:+.1%}**")
    if r.benchmark_return is not None:
        lines.append(f"- Benchmark {r.benchmark_id} over the window: **{r.benchmark_return:+.1%}**")
    return "\n".join([*lines, "", *(f"- {n}" for n in r.notes)]) + "\n"
