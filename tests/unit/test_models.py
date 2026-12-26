"""The models that rank stocks: learning, forecasting, saving and loading."""

from __future__ import annotations

import pickle
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from learntrade.core.types import InstrumentId
from learntrade.quant import model_files
from learntrade.quant.models import RidgeReturnModel, get_model

UTC = UTC


def _make_Xy(n: int = 200, n_features: int = 8, seed: int = 42) -> tuple[pl.DataFrame, pl.Series]:
    rng = np.random.default_rng(seed)
    X_np = rng.normal(size=(n, n_features))
    # Label has a noisy linear relationship with the first two features
    y_np = X_np[:, 0] * 0.3 + X_np[:, 1] * 0.2 + rng.normal(0, 0.1, n)
    cols = [f"feat_{i}" for i in range(n_features)]
    return pl.DataFrame(X_np, schema=cols), pl.Series(y_np)


def test_ridge_fit_predict():
    X, y = _make_Xy()
    model = RidgeReturnModel("swing_20d", "v1")
    model.fit(X, y)
    iids = [InstrumentId(f"XNYS:SYM{i:02d}") for i in range(len(X))]
    forecasts = model.predict_distribution(X, iids, datetime.now(tz=UTC))
    assert len(forecasts) == len(X)
    for f in forecasts:
        assert not np.isnan(f.expected_return)
        assert 0 < f.p_positive < 1
        assert f.volatility > 0


def test_ridge_raises_before_fit():
    model = RidgeReturnModel("swing_20d", "v1")
    X, _ = _make_Xy(n=10)
    iids = [InstrumentId(f"XNYS:SYM{i}") for i in range(10)]
    with pytest.raises(RuntimeError):
        model.predict_distribution(X, iids, datetime.now(tz=UTC))


def test_ridge_save_load_roundtrip(tmp_path: Path):
    X, y = _make_Xy()
    model = RidgeReturnModel("swing_20d", "v1")
    model.fit(X, y)
    path = str(tmp_path / "ridge.pkl")
    model.save(path)

    loaded = RidgeReturnModel.load(path)
    iids = [InstrumentId(f"XNYS:SYM{i}") for i in range(len(X))]
    orig_preds = [f.expected_return for f in model.predict_distribution(X, iids, datetime.now(tz=UTC))]
    load_preds = [f.expected_return for f in loaded.predict_distribution(X, iids, datetime.now(tz=UTC))]
    assert orig_preds == pytest.approx(load_preds, rel=1e-5)


def test_ridge_requires_min_samples():
    X, y = _make_Xy(n=10)
    model = RidgeReturnModel("swing_20d", "v1")
    with pytest.raises(ValueError, match="Too few"):
        model.fit(X, y)


@pytest.mark.parametrize("name", ["lgbm", "lgbm_rank"])
def test_the_tree_models_find_the_pattern_and_can_be_saved(name, tmp_path: Path):
    X, y = _make_Xy(n=400)
    days = pl.Series([datetime(2024, 1, 1 + i // 20, tzinfo=UTC) for i in range(400)])
    model = get_model(name)("swing_20d", "v1")
    model.fit(X, y, dates=days)
    ids = [InstrumentId(f"XNYS:SYM{i:03d}") for i in range(400)]
    scores = [f.expected_return for f in model.predict_distribution(X, ids, datetime.now(tz=UTC))]
    assert np.corrcoef(scores, y.to_numpy())[0, 1] > 0.8

    path = str(tmp_path / "model.pkl")
    model.save(path)
    again = get_model(name).load(path).predict_distribution(X, ids, datetime.now(tz=UTC))
    assert [f.expected_return for f in again] == pytest.approx(scores)


def test_an_unknown_model_is_explained():
    with pytest.raises(ValueError, match="ridge, lgbm, lgbm_rank"):
        get_model("magic")


def test_the_yearly_swing_does_not_depend_on_the_forecast_length():
    """The same misses over one week and over one month mean very different yearly swings."""
    X, y = _make_Xy()
    ids = [InstrumentId(f"XNYS:SYM{i:03d}") for i in range(len(X))]
    swing = {}
    for horizon in ("swing_5d", "swing_20d"):
        model = RidgeReturnModel(horizon, "v1")
        model.fit(X, y)
        swing[horizon] = model.predict_distribution(X, ids, datetime.now(tz=UTC))[0].volatility
    assert swing["swing_5d"] == pytest.approx(2 * swing["swing_20d"])


def test_a_model_saved_with_other_library_versions_is_not_used(tmp_path: Path):
    """It might load and quietly give wrong numbers."""
    X, y = _make_Xy()
    model = RidgeReturnModel("swing_20d", "v1")
    model.fit(X, y)
    path = tmp_path / "model.pkl"
    model.save(str(path))
    with path.open("rb") as f:
        header, content = pickle.load(f), pickle.load(f)
    header["versions"]["scikit-learn"] = "0.1"
    path.write_bytes(pickle.dumps(header) + pickle.dumps(content))
    with pytest.raises(model_files.ModelCompatibilityError, match="scikit-learn 0.1"):
        RidgeReturnModel.load(str(path))
    path.write_bytes(pickle.dumps(content))                     # saved before versions were noted
    with pytest.raises(model_files.ModelCompatibilityError, match="old LearnTrade"):
        RidgeReturnModel.load(str(path))


def test_each_model_has_its_own_files(tmp_path: Path):
    ridge, lgbm = (model_files.paths(tmp_path, "XNYS", "swing_20d", m) for m in ("ridge_v1", "lgbm_v1"))
    assert ridge.calibrator.name == "XNYS_swing_20d_ridge_v1_calibrator.pkl"
    assert not set(ridge) & set(lgbm)
