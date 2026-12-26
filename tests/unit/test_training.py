"""Training and comparing models on made-up prices."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from learntrade.backtest.evaluation import run_evaluation, to_markdown
from learntrade.backtest.sweep import judge, run_sweep
from learntrade.backtest.sweep import to_markdown as sweep_report
from learntrade.data.store import PITStore
from learntrade.data.universe import save_list, save_snapshots
from learntrade.quant.forecasts import todays_forecasts
from learntrade.quant.models import RidgeReturnModel
from learntrade.quant.reliability import assess_reliability
from learntrade.quant.trainer import QuantTrainer
from learntrade.setup.demo import SYMBOLS, generate_demo_data

NOW = datetime.now(tz=UTC)
THREE_YEARS_AGO = NOW - timedelta(days=1100)


@pytest.fixture
def demo(tmp_path):
    with PITStore(tmp_path) as store:
        generate_demo_data(store, n_days=700, seed=7)
        yield store, tmp_path


def test_a_small_list_is_ranked_by_a_model_that_learned_from_the_whole_market(demo):
    store, folder = demo
    save_snapshots(store, "XNYS", [(NOW, SYMBOLS)], "index:TEST", for_model=True)
    save_list(store, "XNYS", SYMBOLS[:10], NOW)
    before = todays_forecasts(store, folder, "XNYS", "swing_20d")
    assert not before.trained and "momentum" in before.source

    result = QuantTrainer(store, "swing_20d", artifacts_dir=folder / "models").train(
        "XNYS", THREE_YEARS_AGO, datetime.now(tz=UTC))
    assert result.report["n_instruments"] == 50 and result.model_path.exists()
    assert "RankIC=" in result.summary() and 0 <= result.report["calibration"]["brier_score"] <= 0.26
    after = todays_forecasts(store, folder, "XNYS", "swing_20d")
    assert after.trained and after.source == "trained model (ridge_v1)"
    assert {f.instrument_id.symbol for f in after.forecasts} == set(SYMBOLS[:10])


def test_scores_are_never_paired_with_the_wrong_stocks(demo):
    class LosesOne(RidgeReturnModel):
        def predict_distribution(self, X, ids, as_of):
            return super().predict_distribution(X, ids, as_of)[:-1]

    store, folder = demo
    with pytest.raises(ValueError, match="All CV folds failed"):
        QuantTrainer(store, "swing_20d", LosesOne, artifacts_dir=folder / "models").train(
            "XNYS", THREE_YEARS_AGO, datetime.now(tz=UTC))
    assert not (folder / "models").exists()


def test_fewer_test_periods_than_planned_is_said():
    reasons = assess_reliability({
        "cv": {"rank_ic_mean": 0.0, "rank_ic_ci": [-0.05, 0.05], "n_days": 300, "n_folds": 2,
               "n_folds_requested": 5}, "n_instruments": 40, "n_days": 800, "label_type": "excess"})["reasons"]
    assert any("Only 2 of 5 test periods" in r for r in reasons)


def test_evaluate_scores_every_model_on_the_same_data(demo, monkeypatch):
    built = []
    build = QuantTrainer.build_dataset
    monkeypatch.setattr(QuantTrainer, "build_dataset", lambda self, *a: built.append(a) or build(self, *a))
    result = run_evaluation(demo[0], "XNYS", "swing_20d", THREE_YEARS_AGO, 60,
                            {"ridge": RidgeReturnModel, "again": RidgeReturnModel})
    assert [c.name for c in result.candidates] == ["momentum (baseline)", "ridge", "again"]
    assert len(built) == 1                                      # the slow part, done once
    assert "| momentum (baseline) |" in to_markdown(result)


def test_sweep_uses_one_fixed_rule_and_leaves_the_saved_models_alone(demo):
    assert judge(0.03, 2.5, 0.01)
    assert not any([judge(0.03, 1.9, 0.01), judge(0.03, 2.5, -0.01), judge(None, 3.0, 0.1)])
    store, folder = demo
    result = run_sweep(store, "XNYS", THREE_YEARS_AGO, datetime.now(tz=UTC),
                       {"Whole list": None, "Half": set(SYMBOLS[:25])}, ["swing_20d"], ["price"],
                       {"ridge": RidgeReturnModel}, holdout_days=60)
    assert [(r.group, r.n_stocks, r.error) for r in result.rows] == [("Whole list", 50, None), ("Half", 25, None)]
    assert "would pass by luck" in sweep_report(result)
    assert not (folder / "models").exists()
