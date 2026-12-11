from __future__ import annotations
import numpy as np


class SplitConformalCalibrator:
    """Distribution-free split conformal predictor for multi-horizon regression intervals."""

    def __init__(self, alpha: float = 0.10) -> None:
        self.alpha = alpha
        self.quantiles: np.ndarray | None = None

    def fit(self, y_cal_true: np.ndarray, y_cal_pred: np.ndarray) -> "SplitConformalCalibrator":
        # Nonconformity score: absolute residual |y - y_hat|
        residuals = np.abs(y_cal_true - y_cal_pred)  # shape: (N, H)
        n = residuals.shape[0]
        q_level = min(1.0, np.ceil((n + 1) * (1.0 - self.alpha)) / n)
        self.quantiles = np.quantile(residuals, q_level, axis=0)
        return self

    def predict_intervals(self, y_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.quantiles is None:
            raise RuntimeError("Calibrator must be fit on calibration residuals first.")
        lower = np.clip(y_pred - self.quantiles[None, :], 0.0, None)
        upper = y_pred + self.quantiles[None, :]
        return lower, upper

    def evaluate_coverage(self, y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, list[float]]:
        lower, upper = self.predict_intervals(y_pred)
        covered = (y_true >= lower) & (y_true <= upper)
        empirical_coverage = np.mean(covered, axis=0).round(4).tolist()
        mean_width = np.mean(upper - lower, axis=0).round(2).tolist()
        return {"target_coverage": round(1.0 - self.alpha, 2), "empirical_coverage": empirical_coverage, "mean_interval_width_ugm3": mean_width,}