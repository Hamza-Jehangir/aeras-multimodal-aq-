from __future__ import annotations
import json
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch
from src.data.multimodal_dataset import SEQ_LEN, map_rows_to_patch_indices
from src.features.build_features import HOLDOUT_CITIES, HORIZONS, WHO_24H_GUIDELINE, WHO_IT3_THRESHOLD
from src.models.aeras_net import AerasNet

st.set_page_config(
    page_title="Aeras — Multimodal Air-Quality Forecasting",
    page_icon="🌍",
    layout="wide",
)

FEATURES_PATH = Path("data/processed/features_tabular.parquet")
PATCHES_PATH = Path("data/processed/patches.npy")
PATCH_INDEX_PATH = Path("data/processed/patch_index.parquet")
MM_ARTIFACTS = Path("artifacts/multimodal")
LGBM_ARTIFACTS = Path("artifacts/lgbm")


@st.cache_resource
def load_models_and_data():
    has_local_data = (
        FEATURES_PATH.exists()
        and PATCHES_PATH.exists()
        and (MM_ARTIFACTS / "aeras_net_best.pt").exists()
    )
    with open("docs/lgbm_baseline_metrics.json", encoding="utf-8") as f:
        lgbm_metrics = json.load(f)
    with open("docs/multimodal_metrics.json", encoding="utf-8") as f:
        mm_metrics = json.load(f)

    if not has_local_data:
        return None, None, None, None, None, None, lgbm_metrics, mm_metrics

    df = pd.read_parquet(FEATURES_PATH).sort_values(["city", "date"]).reset_index(drop=True)
    patches = np.load(PATCHES_PATH).astype(np.float32)
    patch_index = pd.read_parquet(PATCH_INDEX_PATH)
    df["patch_idx"] = map_rows_to_patch_indices(df, patch_index)

    meta = joblib.load(MM_ARTIFACTS / "scaler_meta.joblib")
    conformal = joblib.load(MM_ARTIFACTS / "conformal_90.joblib")

    device = torch.device("cpu")
    model = AerasNet(num_temporal_features=len(meta["seq_cols"]), hidden_dim=128, num_horizons=len(HORIZONS), pretrained_vision=False,).to(device)
    model.load_state_dict(torch.load(MM_ARTIFACTS / "aeras_net_best.pt", map_location=device))
    model.eval()

    lgbm_models = {h: joblib.load(LGBM_ARTIFACTS / f"lgbm_h{h}.joblib") for h in HORIZONS}
    return df, patches, model, meta, conformal, lgbm_models, lgbm_metrics, mm_metrics


def classify_who_risk(pm25: float) -> tuple[str, str]:
    if pm25 <= WHO_24H_GUIDELINE:
        return "Good (Meets WHO 24h AQG ≤ 15 µg/m³)", "normal"
    if pm25 <= WHO_IT3_THRESHOLD:
        return "Moderate (Exceeds WHO AQG, Below IT-3)", "off"
    if pm25 <= 75.0:
        return "Unhealthy (Exceeds WHO IT-3 > 37.5 µg/m³)", "inverse"
    return "Hazardous Episode (> 75 µg/m³)", "inverse"


def main() -> None:
    st.title("🌍 Aeras: Multimodal Urban PM2.5 Forecasting & Uncertainty System")
    st.caption(
        "Fusing 14-day boundary-layer atmospheric physics (Temporal Transformer) with 5-band Sentinel-2 "
        "satellite imagery (ResNet-18) and Split Conformal Prediction across 12 South Asian & European cities."
    )

    df, patches, model, meta, conformal, lgbm_models, lgbm_metrics, mm_metrics = load_models_and_data()

    tab_forecast, tab_benchmark, tab_explain = st.tabs(["📡 Live City Forecast & Satellite View", "📊 Model Benchmark (LightGBM vs. AerasNet)", "🧠 Explainability (SHAP)"])

    with tab_forecast:
        if df is None:
            st.warning(
                "Local `.parquet` / `.npy` datasets were not found in this deployment environment. "
                "View full benchmark and SHAP outputs in the adjacent tabs, or run locally where `data/processed/` exists."
            )
        else:
            cities = sorted(df["city"].unique().tolist())
            col_sel1, col_sel2 = st.columns([1, 2])
            with col_sel1:
                selected_city = st.selectbox(
                    "Select City",
                    cities,
                    format_func=lambda c: f"{c.title()} {'[Unseen Spatial Holdout]' if c in HOLDOUT_CITIES else ''}",
                )

            city_df = df[df["city"] == selected_city].sort_values("date").reset_index(drop=True)
            valid_dates = city_df.iloc[SEQ_LEN - 1 :]["date"].dt.strftime("%Y-%m-%d").tolist()

            with col_sel2:
                selected_date_str = st.select_slider(
                    "Forecast Origin Date (t)",
                    options=valid_dates,
                    value=valid_dates[-1],
                )

            origin_pos = city_df.index[city_df["date"].dt.strftime("%Y-%m-%d") == selected_date_str][0]
            window_df = city_df.iloc[origin_pos - SEQ_LEN + 1 : origin_pos + 1]
            origin_row = city_df.iloc[origin_pos]

            # Multimodal inference
            seq_scaled = meta["scaler"].transform(window_df[meta["seq_cols"]].to_numpy(dtype=np.float32))
            seq_tensor = torch.tensor(seq_scaled[None, :, :], dtype=torch.float32)

            p_idx = int(origin_row["patch_idx"])
            patch_arr = patches[p_idx]  # (5, 64, 64)
            patch_tensor = torch.tensor(patch_arr[None, :, :, :], dtype=torch.float32)

            with torch.no_grad():
                mm_pred = model(seq_tensor, patch_tensor).numpy()[0]  # (3,)
            lower, upper = conformal.predict_intervals(mm_pred[None, :])
            lower, upper = lower[0], upper[0]

            # KPI Cards
            st.subheader(f"Forecasts Issued on {selected_date_str} for {selected_city.title()}")
            kpi_cols = st.columns(4)
            current_pm = float(origin_row["pm2_5"])
            kpi_cols[0].metric("Observed PM2.5 (Day t)", f"{current_pm:.1f} µg/m³")

            for i, h in enumerate(HORIZONS):
                actual_val = float(origin_row[f"target_pm2_5_h{h}"])
                risk_label, _ = classify_who_risk(float(mm_pred[i]))
                kpi_cols[i + 1].metric(
                    label=f"+{h}d Forecast (90% CI: {lower[i]:.1f}–{upper[i]:.1f})",
                    value=f"{mm_pred[i]:.1f} µg/m³",
                    delta=f"Actual: {actual_val:.1f} µg/m³",
                )
                kpi_cols[i + 1].caption(risk_label)

            # Trajectory Chart + Satellite Multispectral View
            left_chart, right_sat = st.columns([3, 2])
            with left_chart:
                hist_dates = window_df["date"].dt.strftime("%Y-%m-%d").tolist()
                hist_pm = window_df["pm2_5"].tolist()
                fut_dates = [
                    (origin_row["date"] + pd.Timedelta(days=h)).strftime("%Y-%m-%d") for h in HORIZONS
                ]
                fut_actuals = [float(origin_row[f"target_pm2_5_h{h}"]) for h in HORIZONS]

                fig = go.Figure()
                fig.add_trace(
                    go.Scatter(x=hist_dates, y=hist_pm, name="14-Day History", line=dict(color="#334155", width=2.5))
                )
                fig.add_trace(
                    go.Scatter(
                        x=[hist_dates[-1]] + fut_dates,
                        y=[hist_pm[-1]] + mm_pred.tolist(),
                        name="AerasNet Forecast",
                        line=dict(color="#2563eb", width=3),
                        mode="lines+markers",
                    )
                )
                fig.add_trace(
                    go.Scatter(
                        x=fut_dates + fut_dates[::-1],
                        y=upper.tolist() + lower.tolist()[::-1],
                        fill="toself",
                        fillcolor="rgba(37, 99, 235, 0.18)",
                        line=dict(color="rgba(255,255,255,0)"),
                        name="90% Conformal Interval",
                    )
                )
                fig.add_trace(
                    go.Scatter(
                        x=fut_dates,
                        y=fut_actuals,
                        name="Observed Ground Truth",
                        mode="markers",
                        marker=dict(color="#16a34a", size=10, symbol="diamond"),
                    )
                )
                fig.add_hline(y=WHO_IT3_THRESHOLD, line_dash="dash", line_color="#dc2626", annotation_text="WHO IT-3 (37.5)")
                fig.update_layout(
                    title="14-Day Context Window & Multi-Horizon Conformal Forecast",
                    yaxis_title="PM2.5 (µg/m³)",
                    height=410,
                    margin=dict(l=20, r=20, t=45, b=20),
                )
                st.plotly_chart(fig, use_container_width=True)

            with right_sat:
                st.markdown("**Sentinel-2 Causal Land-Use Patch (64×64)**")
                band_choice = st.radio(
                    "Spectral Layer",
                    ["True Color (RGB)", "Vegetation Index (NDVI)", "Built-Up Index (NDBI)"],
                    horizontal=True,
                )
                if band_choice == "True Color (RGB)":
                    rgb = np.transpose(patch_arr[:3], (1, 2, 0))
                    rgb_norm = np.clip((rgb - rgb.min()) / (rgb.max() - rgb.min() + 1e-6), 0.0, 1.0)
                    st.image(rgb_norm, caption=f"Patch #{p_idx} — RGB Composite", use_container_width=True)
                elif band_choice == "Vegetation Index (NDVI)":
                    ndvi = patch_arr[3]
                    fig_sat = go.Figure(data=go.Heatmap(z=np.flipud(ndvi), colorscale="YlGn", zmin=-0.2, zmax=0.8))
                    fig_sat.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10))
                    st.plotly_chart(fig_sat, use_container_width=True)
                else:
                    ndbi = patch_arr[4]
                    fig_sat = go.Figure(data=go.Heatmap(z=np.flipud(ndbi), colorscale="OrRd", zmin=-0.4, zmax=0.5))
                    fig_sat.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10))
                    st.plotly_chart(fig_sat, use_container_width=True)

    with tab_benchmark:
        st.subheader("Strict Spatiotemporal Generalization: LightGBM vs. AerasNet")
        rows = []
        for split_key, label in [
            ("test_temporal_2026", "Temporal Test (2026)"),
            ("holdout_spatial_unseen", "Zero-Shot Spatial Holdout (Kathmandu & Stuttgart)"),
        ]:
            cov = mm_metrics[split_key]["conformal_90"]["empirical_coverage"]
            for idx, h in enumerate(HORIZONS):
                hk = f"horizon_{h}d"
                rows.append({
                    "Evaluation Split": label,
                    "Horizon": f"+{h}d",
                    "LightGBM RMSE": lgbm_metrics[hk][split_key]["rmse"],
                    "AerasNet RMSE": mm_metrics[split_key][hk]["rmse"],
                    "LightGBM MAE": lgbm_metrics[hk][split_key]["mae"],
                    "AerasNet MAE": mm_metrics[split_key][hk]["mae"],
                    "LightGBM R²": lgbm_metrics[hk][split_key]["r2"],
                    "AerasNet R²": mm_metrics[split_key][hk]["r2"],
                    "90% Conformal Coverage": f"{cov[idx]*100:.1f}%",
                })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        if Path("docs/figures/conformal_forecast_sample.png").exists():
            st.image("docs/figures/conformal_forecast_sample.png", use_container_width=True)

    with tab_explain:
        st.subheader("Physical & Feature Attribution (SHAP TreeExplainer)")
        col_img1, col_img2 = st.columns(2)
        with col_img1:
            if Path("docs/figures/shap_summary_h1.png").exists():
                st.image("docs/figures/shap_summary_h1.png", caption="SHAP Summary (+1d PM2.5)", use_container_width=True)
        with col_img2:
            if Path("docs/figures/lgbm_feature_importance.png").exists():
                st.image("docs/figures/lgbm_feature_importance.png", caption="Top Split Features", use_container_width=True)


if __name__ == "__main__":
    main()