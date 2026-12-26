"""
Today's forecasts: from the trained model when there is one, else plain price momentum.

Every screen, command and AI tool gets its forecasts here, so they always agree.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from learntrade.core.types import Forecast, ForecastQuantiles, InstrumentId
from learntrade.data.store import PITStore
from learntrade.features.price_volume import default_feature_set
from learntrade.quant import model_files
from learntrade.quant.calibration import IsotonicCalibrator
from learntrade.quant.horizons import get_horizon
from learntrade.quant.models import Model, get_model

logger = logging.getLogger(__name__)
MIN_DAYS = 60                   # of prices, before a stock outside the list can be scored


@dataclass(frozen=True)
class Ranking:
    """One market's forecasts, one per stock in the user's list."""

    forecasts: list[Forecast] = field(default_factory=list)
    trained: bool = False       # made by a trained model, not by momentum
    source: str = ""            # what made them, in words
    problem: str | None = None  # why there are none


def todays_forecasts(store: PITStore, data_dir: Path, market: str, horizon: str,
                     model: str = "ridge") -> Ranking:
    now = datetime.now(tz=UTC)
    listed = store.get_universe(market, now)
    if not listed:
        return Ranking(problem=f"No stock list for {market}. Run `learntrade universe import`.")
    rows = _features(store, market, listed, now).filter(pl.col("instrument_id").is_in(listed))
    if rows.is_empty():
        return Ranking(problem=f"No prices for {market}. Run `learntrade data pull`.")

    trained, calibrator = load_trained(store, data_dir, market, horizon, model)
    if trained is not None:
        return Ranking(_predict(trained, calibrator, store, market, rows, now), True,
                       f"trained model ({trained.id})")
    return Ranking(_momentum(rows, horizon, now), False, "raw momentum fallback (no trained model)")


def forecast_unlisted(store: PITStore, data_dir: Path, iid: InstrumentId, horizon: str,
                      model: str = "ridge") -> Forecast:
    """
    The forecast for ONE stock that is not in the user's list. Downloads its prices and financials.

    Raises ValueError with the reason when it cannot be scored.
    """
    market = iid.mic
    if load_trained(store, data_dir, market, horizon, model)[0] is None:
        raise ValueError(f"No trained {model} model for {market}. Set up and train on a list of "
                         "stocks first.")
    if model == "lgbm_rank":
        raise ValueError("The ranking model only compares stocks inside a list. "
                         "Use the ridge or lgbm model to check a single stock.")
    _download(store, iid)
    # Taken after the download: new prices count as known from the moment they arrive.
    now = datetime.now(tz=UTC)
    rows = _features(store, market, [iid], now).filter(pl.col("instrument_id") == iid)
    if rows.is_empty():
        raise ValueError(f"Could not compute indicators for {iid} (too little history).")
    # Loaded again, because its financials may have switched the market to another feature set.
    trained, calibrator = load_trained(store, data_dir, market, horizon, model)
    if trained is None:
        raise ValueError(f"The {market} model needs to be trained again first.")
    return _predict(trained, calibrator, store, market, rows, now)[0]


def load_trained(store: PITStore, data_dir: Path, market: str, horizon: str,
                 model: str) -> tuple[Model | None, IsotonicCalibrator | None]:
    """
    The saved model and the calibrator that turns its scores into probabilities.

    A model saved by other library versions, or trained on other features than today's, counts as
    not trained: it might load and still give wrong numbers.
    """
    kind = get_model(model)
    files = model_files.paths(Path(data_dir) / "models", market, get_horizon(horizon).id, kind.id)
    if not files.model.exists():
        return None, None
    try:
        trained = kind.load(str(files.model))
        current = default_feature_set(store, market).id
        if trained.feature_set_version != current:
            logger.warning("%s was trained on features %r, and today's are %r. Train it again.",
                           files.model.name, trained.feature_set_version, current)
            return None, None
        return trained, IsotonicCalibrator.load(str(files.calibrator)) if files.calibrator.exists() else None
    except model_files.ModelCompatibilityError as exc:
        logger.warning("%s", exc)
        return None, None


def _features(store: PITStore, market: str, wanted: list[InstrumentId], now: datetime) -> pl.DataFrame:
    """Rows for ``wanted``, along with every stock they are compared with: features say how a stock
    stands against the others, and those must be the stocks the model learned from."""
    everyone = dict.fromkeys(
        [*wanted, *store.get_universe(market, now), *store.get_model_current(market, now)])
    rows = default_feature_set(store, market).latest(list(everyone), now, store)
    return rows if not rows.is_empty() else pl.DataFrame(schema={"instrument_id": pl.Utf8})


def _predict(model: Model, calibrator: IsotonicCalibrator | None, store: PITStore, market: str,
             rows: pl.DataFrame, now: datetime) -> list[Forecast]:
    ids = [InstrumentId(i) for i in rows["instrument_id"]]
    forecasts = model.predict_distribution(rows.select(default_feature_set(store, market).columns), ids, now)
    if calibrator is not None:
        chances = calibrator.transform(np.array([f.expected_return for f in forecasts]))
        for f, p in zip(forecasts, chances, strict=True):
            f.p_positive = float(p)
    return forecasts


def _momentum(rows: pl.DataFrame, horizon: str, now: datetime) -> list[Forecast]:
    """The last month's return in place of a forecast. The 0.5 chance means "unknown"."""
    out = []
    for r in rows.drop_nulls("ret_20d").iter_rows(named=True):
        moved, volatility = float(r["ret_20d"]), float(r["ewma_vol_20d"] or 0.2)
        spread = volatility * (get_horizon(horizon).forward_days / 252) ** 0.5
        out.append(Forecast(
            instrument_id=InstrumentId(r["instrument_id"]), as_of=now, horizon=horizon,
            expected_return=moved, p_positive=0.5, volatility=volatility, model_id="momentum",
            quantiles=ForecastQuantiles(
                q05=moved - 1.645 * spread, q25=moved - 0.674 * spread, q50=moved,
                q75=moved + 0.674 * spread, q95=moved + 1.645 * spread)))
    return out


def _download(store: PITStore, iid: InstrumentId) -> None:
    """Two years of one stock's prices, and its financials so it is scored like the others."""
    from learntrade.data.providers.base import FetchRequest
    from learntrade.data.providers.yahoo import YahooProvider

    now, yahoo = datetime.now(tz=UTC), YahooProvider()
    try:
        prices = list(yahoo.fetch(FetchRequest("bars_daily", now - timedelta(days=730), now, {iid})))
    except Exception as exc:
        raise ValueError(f"Could not download prices for {iid}: {exc}") from exc
    days = sum(o.kind == "bar" for o in prices)
    if days < MIN_DAYS:
        raise ValueError(f"Not enough price history for {iid} ({days} days found). Check the symbol.")
    store.ingest(prices, replace=True)
    try:
        store.ingest([*yahoo.fundamentals(iid), *yahoo.corporate_actions(iid)])
    except Exception as exc:
        logger.warning("No financials for %s: %s", iid, exc)
