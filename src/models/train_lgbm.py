from __future__ import annotations
import json
from pathlib import Path
import joblib
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, mean_absolute_error, r2_score, root_mean_squared_error
from src.features.build_features import HORIZONS, WHO_IT3_THRESHOLD

NON_FEATURE_COLS = {"date","city","region","split","target_pm2_5_h1","target_pm2_5_h3","target_pm2_5_h7",}


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in NON_FEATURE_COLS and pd.api.types.is_numeric_dtype(df[c])]


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    rmse = float(root_mean_squared_error(y_true, y_pred))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    y_true_bin = (y_true >= WHO_IT3_THRESHOLD).astype(int)
    y_pred_bin = (y_pred >= WHO_IT3_THRESHOLD).astype(int)
    exceed_f1 = float(f1_score(y_true_bin, y_pred_bin, zero_division=0))
    return {"rmse": round(rmse, 3), "mae": round(mae, 3), "r2": round(r2, 4), "exceedance_f1_37_5": round(exceed_f1, 4),}


def train_and_evaluate(
    features_path: Path = Path("data/processed/features_tabular.parquet"),
    artifacts_dir: Path = Path("artifacts/lgbm"),
    metrics_out: Path = Path("docs/lgbm_baseline_metrics.json"),
    fig_out: Path = Path("docs/figures/lgbm_feature_importance.png"),) -> dict:
    df = pd.read_parquet(features_path)
    feature_cols = get_feature_columns(df)
    print(f"Training LightGBM baseline using {len(feature_cols)} features...")

    train_df = df[df["split"] == "train"]
    val_df = df[df["split"] == "val_temporal"]
    test_df = df[df["split"] == "test_temporal"]
    holdout_df = df[df["split"] == "holdout_spatial"]

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    metrics_out.parent.mkdir(parents=True, exist_ok=True)
    fig_out.parent.mkdir(parents=True, exist_ok=True)

    all_metrics: dict[str, dict] = {}
    h1_importances = None

    for h in HORIZONS:
        target = f"target_pm2_5_h{h}"
        model = lgb.LGBMRegressor(n_estimators=1200, learning_rate=0.03, num_leaves=31, subsample_for_bin=50000, colsample_bytree=0.8, subsample=0.8, reg_alpha=1.0, reg_lambda=2.0, random_state=42 + h, n_jobs=-1, verbose=-1,)
        model.fit(train_df[feature_cols], train_df[target], eval_set=[(val_df[feature_cols], val_df[target])],callbacks=[lgb.early_stopping(stopping_rounds=60, verbose=False)],)

        joblib.dump(model, artifacts_dir / f"lgbm_h{h}.joblib")

        horizon_res = {}
        for split_name, split_subset in [("val_temporal_2025", val_df),("test_temporal_2026", test_df),("holdout_spatial_unseen", holdout_df),]:
            preds = np.clip(model.predict(split_subset[feature_cols]), 0.0, None)
            horizon_res[split_name] = evaluate_predictions(split_subset[target].to_numpy(), preds)

        all_metrics[f"horizon_{h}d"] = horizon_res
        print(f"\n*~*~*~ Horizon +{h}d Results ~*~*~*")
        for s_name, m in horizon_res.items():
            print(f"  {s_name:24s} | RMSE = {m['rmse']:6.2f} | MAE = {m['mae']:6.2f} | R2 = {m['r2']:6.3f} | F1 = {m['exceedance_f1_37_5']:.3f}")

        if h == 1:
            h1_importances = (pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=True).tail(15))

    with open(metrics_out, "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2)

    if h1_importances is not None:
        fig, ax = plt.subplots(figsize=(9, 6))
        h1_importances.plot(kind="barh", ax=ax, color="#1f77b4")
        ax.set_title("LightGBM (+1d PM2.5) ~~ Top 15 Feature Importances")
        ax.set_xlabel("Split Importance")
        plt.tight_layout()
        plt.savefig(fig_out, dpi=150)
        plt.close(fig)

    print(f"\nSaved metrics to {metrics_out} and feature importance plot to {fig_out}")
    return all_metrics


if __name__ == "__main__":
    train_and_evaluate()