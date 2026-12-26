"""
The three models that rank stocks:

  ridge       a straight-line fit; the default, because it is the hardest to fool
  lgbm        gradient-boosted trees on the same target
  lgbm_rank   gradient-boosted trees that only learn the order of stocks on each day

They share how inputs are cleaned, how a score becomes a forecast with a range, and how they are saved.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np
import polars as pl

from learntrade.core.types import Forecast, ForecastQuantiles, InstrumentId
from learntrade.quant import model_files
from learntrade.quant.horizons import get_horizon

VOLATILITY = "ewma_vol_20d"             # each stock's own yearly volatility, one of the features
_MIN_ROWS = 30


class Model:
    id = ""

    def __init__(self, horizon: str, feature_set_version: str) -> None:
        self.horizon, self.feature_set_version = horizon, feature_set_version
        self._model: Any = None
        self._feature_names: list[str] = []
        self._medians = np.array([])

    def fit(self, X: pl.DataFrame, y: pl.Series, dates: pl.Series | None = None) -> None:
        """``dates``: the day of each row. Only the ranker needs it."""
        x, target = _matrix(X), y.to_numpy().astype(np.float64)
        known = ~np.isnan(target)
        x, target = x[known], target[known]
        if len(x) < _MIN_ROWS:
            raise ValueError(f"Too few training samples: {len(x)}")
        self._feature_names = list(X.columns)
        # A column that is empty everywhere counts as 0, which is neutral.
        self._medians = np.array([np.median(c[~np.isnan(c)]) if (~np.isnan(c)).any() else 0.0
                                  for c in x.T])
        self._train(self._filled(x), target,
                    None if dates is None else dates.to_numpy()[known])

    def predict_distribution(self, X: pl.DataFrame, instruments: list[InstrumentId],
                             as_of: datetime) -> list[Forecast]:
        """One forecast per row, in row order."""
        if self._model is None:
            raise RuntimeError("Model not fitted")
        x = self._filled(_matrix(X))
        expected, p_up, volatility, spread = self._score(x)
        return [
            Forecast(instrument_id=iid, as_of=as_of, horizon=self.horizon, model_id=self.id,
                     expected_return=float(e), p_positive=float(np.clip(p, 0.01, 0.99)),
                     volatility=float(v),
                     quantiles=ForecastQuantiles(
                         q05=float(e - 1.645 * s), q25=float(e - 0.674 * s), q50=float(e),
                         q75=float(e + 0.674 * s), q95=float(e + 1.645 * s)))
            for iid, e, p, v, s in zip(instruments, expected, p_up, volatility, spread, strict=True)
        ]

    def save(self, path: str) -> None:
        model_files.dump(path, {
            "model": self._model, "feature_names": self._feature_names, "medians": self._medians,
            "horizon": self.horizon, "feature_set_version": self.feature_set_version,
            **self._extra()})

    @classmethod
    def load(cls, path: str) -> Model:
        saved = model_files.load(path)
        try:
            model = cls(saved["horizon"], saved["feature_set_version"])
            model._model, model._feature_names = saved["model"], saved["feature_names"]
            model._medians = saved["medians"]
            model._restore(saved)
        except KeyError as exc:
            raise model_files.ModelCompatibilityError(f"{path} has no {exc}: train it again.") from None
        return model

    # ── What each model does its own way ──

    def _train(self, x: np.ndarray, target: np.ndarray, dates: np.ndarray | None) -> None:
        raise NotImplementedError

    def _score(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Per row: expected return, chance of beating the market, yearly volatility, and the
        standard deviation of the forecast range."""
        raise NotImplementedError

    def _extra(self) -> dict[str, Any]:
        return {}

    def _restore(self, saved: dict[str, Any]) -> None:
        pass

    # ── Shared ──

    def _filled(self, x: np.ndarray) -> np.ndarray:
        """Missing values replaced by the typical value seen in training."""
        return np.where(np.isnan(x), self._medians, x)

    def _own_volatility(self, x: np.ndarray) -> np.ndarray | None:
        return x[:, self._feature_names.index(VOLATILITY)] if VOLATILITY in self._feature_names else None

    def _swing(self, x: np.ndarray) -> np.ndarray:
        """How much each stock swings compared with a typical one (1 = the same), so that a calm
        utility gets a narrower forecast range than a small speculative stock."""
        own = self._own_volatility(x)
        if own is None:
            return np.ones(len(x))
        typical = self._medians[self._feature_names.index(VOLATILITY)]
        if typical <= 0:
            return np.ones(len(x))
        return np.clip(np.where(own > 0, own / typical, 1.0), 0.3, 3.0)


class _ReturnModel(Model):
    """A model whose score is itself a return."""

    _ERROR_KEY = ""                     # its name in saved files

    def __init__(self, horizon: str, feature_set_version: str) -> None:
        super().__init__(horizon, feature_set_version)
        self._error = 0.02              # standard deviation of the model's misses in training

    def _score(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        expected = self._predict(x)
        spread = self._error * self._swing(x)
        return (expected, 0.5 + expected / (2 * self._error + 1e-9) * 0.3,
                spread * np.sqrt(252 / get_horizon(self.horizon).forward_days), spread)

    def _predict(self, x: np.ndarray) -> np.ndarray:
        return self._model.predict(x)

    def _extra(self) -> dict[str, Any]:
        return {self._ERROR_KEY: self._error}

    def _restore(self, saved: dict[str, Any]) -> None:
        self._error = saved[self._ERROR_KEY]


class RidgeReturnModel(_ReturnModel):
    id = "ridge_v1"
    _ERROR_KEY = "residual_std"
    _scaler: Any = None

    def _train(self, x: np.ndarray, target: np.ndarray, dates: np.ndarray | None) -> None:
        from sklearn.linear_model import RidgeCV
        from sklearn.preprocessing import StandardScaler

        self._scaler = StandardScaler().fit(x)
        self._model = RidgeCV(alphas=(0.01, 0.1, 1.0, 10.0, 100.0)).fit(self._scaler.transform(x), target)
        self._error = float(np.std(target - self._predict(x))) or 0.02

    def _predict(self, x: np.ndarray) -> np.ndarray:
        return self._model.predict(self._scaler.transform(x))

    def _extra(self) -> dict[str, Any]:
        return {"scaler": self._scaler, **super()._extra()}

    def _restore(self, saved: dict[str, Any]) -> None:
        super()._restore(saved)
        self._scaler = saved["scaler"]


class LGBMReturnModel(_ReturnModel):
    id = "lgbm_v1"
    _ERROR_KEY = "pred_std"

    def _train(self, x: np.ndarray, target: np.ndarray, dates: np.ndarray | None) -> None:
        import lightgbm as lgb

        self._model = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31,
                                        random_state=42, n_jobs=-1, verbosity=-1)
        self._model.fit(x, target, feature_name=self._feature_names)
        self._error = float(np.std(self._predict(x) - target)) or 0.02


class LGBMRankModel(Model):
    """
    Learns only which stocks did better than others on the same day, so its score has no unit.

    Pages expect a return, so the order is spread evenly over a plausible range: the top stock gets
    +2.5% and the bottom one -2.5%. Read those as positions in the list, not as forecasts.
    """

    id = "lgbm_rank_v1"
    _HALF_SPREAD = 0.025
    _LEVELS = 30                        # LightGBM allows at most 32 grades

    def _train(self, x: np.ndarray, target: np.ndarray, dates: np.ndarray | None) -> None:
        import lightgbm as lgb

        if dates is None:
            raise ValueError("LGBMRankModel.fit() requires `dates`: it ranks stocks within each day.")
        # LightGBM wants each day's rows together, and a grade per row: 0 for the day's worst stock.
        order = np.argsort(dates, kind="stable")
        x, target = x[order], target[order]
        _, per_day = np.unique(dates[order], return_counts=True)
        grades = np.concatenate([
            np.round(np.argsort(np.argsort(day)) / max(len(day) - 1, 1) * self._LEVELS)
            for day in np.split(target, np.cumsum(per_day)[:-1])]).astype(np.int32)
        self._model = lgb.LGBMRanker(n_estimators=300, random_state=42, verbosity=-1, n_jobs=-1)
        self._model.fit(x, grades, group=per_day, feature_name=self._feature_names)

    def _score(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        raw = self._model.predict(x)
        place = (raw - raw.min()) / (raw.max() - raw.min() + 1e-9)      # 0 = weakest, 1 = strongest
        own = self._own_volatility(x)
        volatility = np.full(len(x), 0.2) if own is None else np.where(own > 0, own, 0.2)
        return ((place - 0.5) * 2.0 * self._HALF_SPREAD, place, volatility,
                self._HALF_SPREAD * self._swing(x))


MODELS: dict[str, type[Model]] = {
    "ridge": RidgeReturnModel, "lgbm": LGBMReturnModel, "lgbm_rank": LGBMRankModel}


def get_model(name: str) -> type[Model]:
    if name not in MODELS:
        raise ValueError(f"Unknown model {name!r}. Use one of: {', '.join(MODELS)}.")
    return MODELS[name]


def _matrix(X: pl.DataFrame) -> np.ndarray:
    """The features as numbers; infinite values count as missing."""
    x = X.to_numpy().astype(np.float64)
    x[np.isinf(x)] = np.nan
    return x
