"""Turning a model's score into a probability that has matched how often things really happened."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from learntrade.quant import model_files


class IsotonicCalibrator:
    """Maps a model's score to the chance of beating the market. Fitted on scores the model gave to
    days it had not seen, so it is not flattered by them."""

    def __init__(self) -> None:
        self._ir: Any = None

    def fit(self, scores: np.ndarray, labels: np.ndarray) -> None:
        from sklearn.isotonic import IsotonicRegression

        self._ir = IsotonicRegression(out_of_bounds="clip", increasing=True)
        self._ir.fit(scores, (labels > 0).astype(float))

    def transform(self, scores: np.ndarray) -> np.ndarray:
        if self._ir is None:
            raise RuntimeError("Calibrator not fitted. Call fit() first.")
        return np.clip(self._ir.transform(scores), 0.0, 1.0)

    def save(self, path: str) -> None:
        model_files.dump(path, {"isotonic": self._ir})

    @classmethod
    def load(cls, path: str) -> IsotonicCalibrator:
        cal, saved = cls(), model_files.load(path)
        cal._ir = saved["isotonic"] if isinstance(saved, dict) else saved
        return cal


@dataclass(frozen=True)
class CalibrationReport:
    brier_score: float              # average squared error of the probabilities; 0.25 = a coin toss
    roc_auc: float                  # 0.5 = cannot tell winners from losers, 1 = always can
    directional_accuracy: float     # share of stocks called on the right side
    n_samples: int


def calibration_report(p_positive: np.ndarray, labels: np.ndarray) -> CalibrationReport:
    """How good the probabilities are against what happened."""
    from sklearn.metrics import brier_score_loss, roc_auc_score

    won = (labels > 0).astype(int)
    return CalibrationReport(
        brier_score=float(brier_score_loss(won, p_positive)),
        roc_auc=float(roc_auc_score(won, p_positive)) if 0 < won.sum() < len(won) else float("nan"),
        directional_accuracy=float(np.mean((p_positive > 0.5).astype(int) == won)),
        n_samples=len(labels))
