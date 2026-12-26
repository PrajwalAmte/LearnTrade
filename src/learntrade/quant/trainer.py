"""
Training and testing one model for one market and horizon.

1. Build the data: each stock's indicators on each past day, and what it returned afterwards compared
   with the market index.
2. Keep the most recent days aside as a final test.
3. Walk forward through the rest: learn from earlier days, score later ones.
4. Learn how often each score came true, so it can be shown as a probability.
5. Score the final test once, then fit on everything and save the model with a report.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from learntrade.core.errors import friendly_error
from learntrade.core.types import InstrumentId
from learntrade.data.store import PITStore
from learntrade.data.universe import membership_filter
from learntrade.features.price_volume import FeatureSet, default_feature_set
from learntrade.markets.loader import get_pack
from learntrade.quant import model_files
from learntrade.quant.calibration import IsotonicCalibrator, calibration_report
from learntrade.quant.horizons import get_horizon
from learntrade.quant.labels import benchmark_returns, forward_returns
from learntrade.quant.models import Model, RidgeReturnModel
from learntrade.quant.validation import (
    PurgedWalkForwardCV,
    confidence_range,
    rank_ic_by_date,
    t_stat,
)

logger = logging.getLogger(__name__)


@dataclass
class Dataset:
    """What the models learn from. Building it is slow, so several models can share one."""

    rows: pl.DataFrame              # per stock and day: event_time, instrument_id, features, label
    columns: list[str]              # the feature columns
    feature_set: str
    benchmark_id: str | None        # None: labels are plain returns, not returns above an index
    n_instruments: int
    membership: dict[str, Any]
    fundamentals: dict[str, Any]


@dataclass
class TrainingResult:
    report: dict[str, Any]
    model_path: Path

    def summary(self) -> str:
        r, cv = self.report, self.report["cv"]
        against = f"vs {r['benchmark_id']}" if r["benchmark_id"] else "(raw return, no benchmark)"
        t = cv["tstat_overlap_adjusted"]
        return (f"{r['market']} {r['horizon']} {against} | model={r['model_id']} | "
                f"RankIC={cv['rank_ic_mean']:.4f} t={'n/a' if t is None else f'{t:.2f}'} "
                f"hit={cv['hit_rate']:.0%} n={cv['n_days']}")


class QuantTrainer:
    def __init__(
        self,
        store: PITStore,
        horizon_id: str,
        model_class: type[Model] = RidgeReturnModel,
        n_splits: int = 5,
        embargo_bars: int = 20,
        min_train_bars: int = 252,
        artifacts_dir: Path = Path("data/models"),
        holdout_days: int = 0,
        features: str = "auto",
        only: set[str] | None = None,
    ) -> None:
        """``holdout_days``: how many of the latest trading days to keep as the final test.
        ``features``: "auto" (company financials when stored), "price" or "price+fund".
        ``only``: learn from these symbols only (e.g. one size group of the list)."""
        self._store = store
        self._horizon = get_horizon(horizon_id)
        self._model_class = model_class
        self._cv = PurgedWalkForwardCV(n_splits, embargo_bars, min_train_bars)
        self._artifacts_dir = artifacts_dir
        self._holdout_days = holdout_days
        self._feature_choice = features
        self._only = {_symbol(s) for s in only} if only else None

    # ── The data ──

    def build_dataset(self, market: str, since: datetime, until: datetime) -> Dataset:
        store, days = self._store, self._horizon.forward_days
        features = (default_feature_set(store, market) if self._feature_choice == "auto"
                    else FeatureSet(fundamentals=self._feature_choice == "price+fund"))
        instruments, history = self._members(market, until)

        feature_rows = features.history(instruments, since, until, store)
        bars = store.query_bars(instruments, as_of=until, since=since)
        if feature_rows.is_empty() or bars.is_empty():
            raise ValueError("No prices are stored for these stocks. Run `learntrade data pull` first.")

        # Learn the return ABOVE the market index where its prices are stored. A stock that only rose
        # with everything else says nothing about picking stocks.
        benchmark_id, benchmark = self._benchmark(market, since, until)
        rows = feature_rows.join(forward_returns(bars, days, benchmark),
                                 on=["instrument_id", "event_time"], how="inner")
        if rows.is_empty():
            raise ValueError("Not enough price history: no forecast window has finished yet.")

        # Use each stock only on days it was in the list, not today's members for all of history.
        rows, membership = membership_filter(rows, history)
        if rows.is_empty():
            raise ValueError("No rows left after applying membership dates.")
        priced = {_symbol(i) for i in bars["instrument_id"].unique()}
        listed = {_symbol(i) for i in instruments}
        membership["coverage"] = len(listed & priced) / len(listed)
        membership["missing_symbols"] = sorted(listed - priced)[:25]

        fundamentals: dict[str, Any] = {"used": features.fundamentals}
        if features.fundamentals:
            known = 1.0 - rows["earnings_yield"].null_count() / rows.height
            fundamentals["coverage"] = round(known, 3)
        return Dataset(rows, features.columns, features.id, benchmark_id, len(instruments),
                       membership, fundamentals)

    def _members(self, market: str, until: datetime) -> tuple[list[InstrumentId], list]:
        """Every stock the market's model may learn from, and who was in the list on which date."""
        history = self._store.get_model_history(market, until)
        if not history:                     # a list saved today, used to train on an earlier period
            until = datetime.now(tz=UTC)
            history = self._store.get_model_history(market, until)
        instruments = self._store.get_model_union(market, until)
        if self._only is not None:
            instruments = [i for i in instruments if _symbol(i) in self._only]
            history = [(at, [m for m in members if _symbol(m) in self._only]) for at, members in history]
        if not instruments:
            raise ValueError(f"No stock list for {market}. Import one first.")
        return instruments, history

    def _benchmark(self, market: str, since: datetime,
                   until: datetime) -> tuple[str | None, pl.DataFrame | None]:
        name = get_pack(market).benchmark
        if not name:
            return None, None
        bars = self._store.query_bars([InstrumentId(name)], as_of=until, since=since)
        returns = benchmark_returns(bars, self._horizon.forward_days)
        if returns.is_empty():
            logger.warning("No prices for the index %s: learning plain returns instead of returns "
                           "above the index. `learntrade data pull` downloads it.", name)
            return None, None
        return name, returns

    def _split_holdout(self, rows: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame | None]:
        """
        (rows to learn from, the most recent ``holdout_days`` trading days or None).

        Days whose outcome window reaches into the final test are dropped, so nothing the model
        learns from overlaps it.
        """
        if self._holdout_days <= 0:
            return rows, None
        gap = self._horizon.forward_days
        dates = rows["event_time"].unique().sort()
        need = self._holdout_days + gap + self._cv.min_train_bars + 60
        if len(dates) < need:
            logger.warning("No final test: it needs about %d trading days of history, and there are %d.",
                           need, len(dates))
            return rows, None
        return (rows.filter(pl.col("event_time") <= dates[-self._holdout_days - 1 - gap]),
                rows.filter(pl.col("event_time") >= dates[-self._holdout_days]))

    # ── Fitting and scoring ──

    def _fit(self, data: Dataset, rows: pl.DataFrame) -> Model:
        model = self._model_class(horizon=self._horizon.id, feature_set_version=data.feature_set)
        model.fit(rows.select(data.columns), rows["label"], dates=rows["event_time"])
        return model

    @staticmethod
    def _score(model: Model, data: Dataset, rows: pl.DataFrame, as_of: datetime) -> np.ndarray:
        ids = [InstrumentId(i) for i in rows["instrument_id"]]
        forecasts = model.predict_distribution(rows.select(data.columns), ids, as_of)
        if len(forecasts) != rows.height:       # pairing scores with the wrong outcomes would follow
            raise ValueError(f"model returned {len(forecasts)} forecasts for {rows.height} rows")
        return np.array([f.expected_return for f in forecasts])

    def train(self, market: str, since: datetime, until: datetime,
              dataset: Dataset | None = None) -> TrainingResult:
        data = dataset or self.build_dataset(market, since, until)
        develop, final = self._split_holdout(data.rows)

        scores, labels, daily_ic, folds = self._cross_validate(data, develop, until)
        calibrator = IsotonicCalibrator()
        calibrator.fit(scores, labels)
        quality = calibration_report(calibrator.transform(scores), labels)
        final_test = None if final is None else self._final_test(data, develop, final, calibrator, until)

        model = self._fit(data, data.rows)
        self._artifacts_dir.mkdir(parents=True, exist_ok=True)
        files = model_files.paths(self._artifacts_dir, market, self._horizon.id, model.id)
        model.save(str(files.model))
        calibrator.save(str(files.calibrator))

        dates = data.rows["event_time"]
        report: dict[str, Any] = {
            "trained_at": datetime.now(tz=UTC).isoformat(timespec="seconds"),
            "market": market, "horizon": self._horizon.id, "model_id": model.id,
            "feature_set_version": data.feature_set, "benchmark_id": data.benchmark_id,
            "label_type": "excess" if data.benchmark_id else "raw",
            "n_rows": data.rows.height, "n_instruments": data.rows["instrument_id"].n_unique(),
            "n_days": dates.n_unique(),
            "data_start": str(dates.min())[:10], "data_end": str(dates.max())[:10],
            "membership": data.membership, "fundamentals": data.fundamentals,
            "cv": {**self._measure(daily_ic), "n_folds": folds, "n_folds_requested": self._cv.n_splits},
            "calibration": {
                "brier_score": quality.brier_score, "roc_auc": quality.roc_auc,
                "directional_accuracy": quality.directional_accuracy, "n_samples": quality.n_samples},
            "holdout": final_test,
        }
        files.report.write_text(json.dumps(report, indent=2, default=str))
        return TrainingResult(report, files.model)

    def _measure(self, daily_ic: np.ndarray) -> dict[str, Any]:
        """The figures quoted for a test period: average skill, its range and its significance."""
        days = self._horizon.forward_days
        t = t_stat(daily_ic, days)
        return {"rank_ic_mean": float(np.mean(daily_ic)),
                "rank_ic_ci": list(confidence_range(daily_ic, min_block=days)),
                "tstat_overlap_adjusted": None if np.isnan(t) else t,
                "hit_rate": float(np.mean(daily_ic > 0)), "n_days": len(daily_ic)}

    def _cross_validate(self, data: Dataset, rows: pl.DataFrame, until: datetime,
                        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
        """Scores for days the model had not seen: (scores, outcomes, daily rank ICs, test periods)."""
        scores, labels, daily = [], [], []
        error: Exception | None = None
        for fold in self._cv.split(rows["event_time"], self._horizon.forward_days):
            test = rows[fold.test_indices]
            try:
                got = self._score(self._fit(data, rows[fold.train_indices]), data, test, until)
            except Exception as exc:
                error = exc
                logger.warning("Test period %d failed: %s", fold.fold_id, exc)
                continue
            outcome = test["label"].to_numpy()
            scores.append(got)
            labels.append(outcome)
            daily.append(rank_ic_by_date(test["event_time"].to_numpy(), got, outcome))
        if not scores:
            raise ValueError("All CV folds failed. "
                             + (friendly_error(error) if error else "There is not enough history."))
        if len(scores) < self._cv.n_splits:
            logger.warning("Only %d of %d test periods had enough history.", len(scores), self._cv.n_splits)
        all_daily = np.concatenate(daily)
        if not len(all_daily):
            raise ValueError("No test day had at least 5 stocks to compare. Add more stocks to the list.")
        return np.concatenate(scores), np.concatenate(labels), all_daily, len(scores)

    def _final_test(self, data: Dataset, develop: pl.DataFrame, final: pl.DataFrame,
                    calibrator: IsotonicCalibrator, until: datetime) -> dict[str, Any] | None:
        """One look at the untouched days, by a model that never saw them. Nothing is chosen from it."""
        try:
            scores = self._score(self._fit(data, develop), data, final, until)
        except Exception as exc:
            logger.warning("The final test failed: %s", exc)
            return None
        labels = final["label"].to_numpy()
        daily = rank_ic_by_date(final["event_time"].to_numpy(), scores, labels)
        if len(daily) < 3:
            return None
        quality = calibration_report(calibrator.transform(scores), labels)
        return {**self._measure(daily), "brier_score": quality.brier_score, "roc_auc": quality.roc_auc,
                "start": str(final["event_time"].min())[:10], "end": str(final["event_time"].max())[:10]}

    def holdout_signals(self, data: Dataset, signal: str = "model") -> pl.DataFrame:
        """
        Scores for the untouched final days: [event_time, instrument_id, signal, label].

        ``signal="model"``: by a model that learned only from the days before them.
        ``signal="momentum"``: the last 20 days' return, which needs no learning.
        """
        develop, final = self._split_holdout(data.rows)
        if final is None:
            raise ValueError("Not enough history to keep final test days aside. Download more first.")
        if signal == "momentum":
            scores = final["ret_20d"].fill_null(0.0).to_numpy()
        else:
            scores = self._score(self._fit(data, develop), data, final, datetime.now(tz=UTC))
        return final.select("event_time", "instrument_id", "label").with_columns(
            pl.Series("signal", scores))


def _symbol(instrument: object) -> str:
    return str(instrument).split(":")[-1].upper()
