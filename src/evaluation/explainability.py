from __future__ import annotations
import json
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import torch
from torch.utils.data import DataLoader

from src.data.multimodal_dataset import build_multimodal_datasets
from src.features.build_features import HORIZONS
from src.models.aeras_net import AerasNet
from src.models.train_lgbm import get_feature_columns


def run_shap_analysis(features_path: Path = Path("data/processed/features_tabular.parquet"), model_path: Path = Path("artifacts/lgbm/lgbm_h1.joblib"), fig_out: Path = Path("docs/figures/shap_summary_h1.png"),) -> pd.DataFrame:
    """Compute exact TreeExplainer SHAP values on the temporal test + spatial holdout splits."""
    df = pd.read_parquet(features_path)
    feature_cols = get_feature_columns(df)
    model = joblib.load(model_path)

    eval_df = df[df["split"].isin(["test_temporal", "holdout_spatial"])].copy()
    # Sample up to 600 rows for fast, crisp visualization
    sample_df = eval_df.sample(n=min(600, len(eval_df)), random_state=42)
    X_sample = sample_df[feature_cols]

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)

    fig_out.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_sample, max_display=14, show=False)
    plt.title("Aeras (+1d PM2.5) — SHAP Feature Impact on Unseen Splits")
    plt.tight_layout()
    plt.savefig(fig_out, dpi=150, bbox_inches="tight")
    plt.close()

    mean_abs = np.abs(shap_values).mean(axis=0)
    shap_rank = (pd.DataFrame({"feature": feature_cols, "mean_abs_shap": mean_abs}).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True))
    print("Top 10 SHAP Features (+1d PM2.5):")
    print(shap_rank.head(10).to_string(index=False))
    return shap_rank


@torch.no_grad()
def analyze_multimodal_gates_and_conformal(artifacts_dir: Path = Path("artifacts/multimodal"), fig_out: Path = Path("docs/figures/conformal_forecast_sample.png"),) -> dict[str, float]:
    """Inspect AerasNet spatial gate weights and plot 90% conformal prediction bands."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    datasets, _, seq_cols = build_multimodal_datasets()

    model = AerasNet(num_temporal_features=len(seq_cols), hidden_dim=128, num_horizons=len(HORIZONS), pretrained_vision=False,).to(device)
    model.load_state_dict(torch.load(artifacts_dir / "aeras_net_best.pt", map_location=device))
    model.eval()

    conformal = joblib.load(artifacts_dir / "conformal_90.joblib")

    gate_means: dict[str, float] = {}
    for split_name in ["test_temporal", "holdout_spatial"]:
        loader = DataLoader(datasets[split_name], batch_size=64, shuffle=False)
        gates = []
        for seq, patch, _ in loader:
            seq, patch = seq.to(device), patch.to(device)
            z_temp = model.temporal_encoder(seq)
            z_spat = model.spatial_encoder(patch)
            g = model.gate(torch.cat([z_temp, z_spat], dim=-1))
            gates.append(g.mean(dim=-1).cpu().numpy())
        gate_means[split_name] = round(float(np.concatenate(gates).mean()), 4)

    # Plot first 90 days of +1d predictions with 90% conformal interval on holdout_spatial
    holdout_loader = DataLoader(datasets["holdout_spatial"], batch_size=128, shuffle=False)
    preds_list, targets_list = [], []
    for seq, patch, y in holdout_loader:
        preds_list.append(model(seq.to(device), patch.to(device)).cpu().numpy())
        targets_list.append(y.numpy())

    preds = np.concatenate(preds_list, axis=0)[:90]
    targets = np.concatenate(targets_list, axis=0)[:90]
    lower, upper = conformal.predict_intervals(preds)

    fig_out.parent.mkdir(parents=True, exist_ok=True)
    x = np.arange(len(targets))
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(x, targets[:, 0], label="Observed PM2.5", color="#111827", linewidth=1.6)
    ax.plot(x, preds[:, 0], label="AerasNet +1d Forecast", color="#2563eb", linewidth=1.6)
    ax.fill_between(x, lower[:, 0], upper[:, 0], color="#3b82f6", alpha=0.22, label="90% Split Conformal Band")
    ax.axhline(37.5, color="#dc2626", linestyle="--", linewidth=1.1, label="WHO Interim Target-3 (37.5 µg/m³)")
    ax.set_title("Zero-Shot Spatial Holdout (Unseen City) — +1d PM2.5 & 90% Conformal Interval")
    ax.set_xlabel("Forecast Days")
    ax.set_ylabel("PM2.5 (µg/m³)")
    ax.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(fig_out, dpi=150)
    plt.close()

    print("Mean Spatial Gate Weight (0=pure meteorology, 1=full satellite fusion):", gate_means)
    return gate_means


def generate_comparison_report(
    lgbm_path: Path = Path("docs/lgbm_baseline_metrics.json"),
    mm_path: Path = Path("docs/multimodal_metrics.json"),
    report_out: Path = Path("docs/model_comparison.md"),
) -> None:
    """Create a clean Markdown benchmark table comparing LightGBM vs. AerasNet."""
    with open(lgbm_path, encoding="utf-8") as f:
        lgbm = json.load(f)
    with open(mm_path, encoding="utf-8") as f:
        mm = json.load(f)

    lines = [
        "# Aeras Benchmark Report: LightGBM Tabular vs. AerasNet Multimodal",
        "",
        "| Split | Horizon | LightGBM RMSE | AerasNet RMSE | LightGBM MAE | AerasNet MAE | LightGBM R² | AerasNet R² | 90% Conformal Coverage |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for split_key, label in [
        ("test_temporal_2026", "Temporal Test (2026)"),
        ("holdout_spatial_unseen", "Spatial Holdout (Unseen Cities)"),
    ]:
        cov_list = mm[split_key]["conformal_90"]["empirical_coverage"]
        for idx, h in enumerate(HORIZONS):
            h_key = f"horizon_{h}d"
            l_m = lgbm[h_key][split_key]
            m_m = mm[split_key][h_key]
            lines.append(
                f"| {label} | +{h}d | {l_m['rmse']:.2f} | **{m_m['rmse']:.2f}** | "
                f"{l_m['mae']:.2f} | **{m_m['mae']:.2f}** | {l_m['r2']:.3f} | **{m_m['r2']:.3f}** | "
                f"{cov_list[idx]*100:.1f}% |"
            )

    report_out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved comparison report to {report_out}")


if __name__ == "__main__":
    run_shap_analysis()
    analyze_multimodal_gates_and_conformal()
    generate_comparison_report()