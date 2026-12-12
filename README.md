# 🌍 Aeras: Multimodal Urban PM₂.₅ Forecasting & Uncertainty Calibration System

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-ResNet18%20%2B%20Transformer-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![LightGBM](https://img.shields.io/badge/LightGBM-Physics%20Baseline-2E7D32)](https://lightgbm.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Interactive%20Dashboard-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Pytest](https://img.shields.io/badge/Tests-Pytest%20Verified-0A9EDC?logo=pytest&logoColor=white)](https://docs.pytest.org/)

**Aeras** is an end-to-end, leak-free multimodal machine learning pipeline that forecasts **+1-day, +3-day, and +7-day urban fine particulate matter ($\text{PM}_{2.5}$)** across **12 South Asian and European cities** while providing distribution-free **90% Split Conformal prediction intervals** and physical feature attribution.

---

## 🎯 Problem & Motivation

Operational air-quality forecasting across rapidly urbanizing basins (such as the Indo-Gangetic Plain) and European urban valleys faces three core modeling challenges:

1. **Multimodal Physics:** Daily $\text{PM}_{2.5}$ depends on both fast-evolving boundary-layer meteorology (thermal inversions, wind dispersion, wet deposition) and slow-evolving urban morphology (impervious built-up density vs. vegetative sinks).
2. **Spatiotemporal Leakage:** Standard random cross-validation inflates accuracy by leaking future weather states, overlapping rolling windows, or future satellite imagery into training splits.
3. **Unquantified Tail Risk:** Point forecasts alone fail public health decision-making during hazardous pollution episodes; decision-makers require calibrated prediction intervals with finite-sample coverage guarantees.

---

## 🏗️ System Architecture

Aeras fuses two domain-specific encoders through a learned cross-modal gate (`AerasNet`):

```text
┌───────────────────────────────────────────┐    ┌───────────────────────────────────────────┐
│   14-Day Atmospheric & Physics Sequence   │    │  5-Band Sentinel-2 Patch (64×64, Causal)  │
│  • Ventilation Coeff (Wind × BLH)         │    │  • Ch 0–2: Red, Green, Blue (RGB)         │
│  • Hygroscopic Temp × Humidity Term       │    │  • Ch 3: Vegetation Index (NDVI)          │
│  • Wet Deposition & Pressure Tendency     │    │  • Ch 4: Built-Up Index (NDBI)            │
│  • Causal Pollutant Lags & Rolling Stats  │    │  • Strictly Prior Completed Quarter       │
└─────────────────────┬─────────────────────┘    └─────────────────────┬─────────────────────┘
                      │                                                │
                      ▼                                                ▼
┌───────────────────────────────────────────┐    ┌───────────────────────────────────────────┐
│       Temporal Atmospheric Encoder        │    │      Multispectral Spatial Encoder        │
│  • Linear Projection + LayerNorm + GELU   │    │  • Modified 5-Channel ResNet-18 Backbone  │
│  • Sinusoidal Positional Encoding         │    │  • ImageNet RGB Pretrained + Mean Init    │
│  • 2-Layer Transformer Encoder (4 Heads)  │    │  • 128-D Spatial Land-Use Embedding       │
└─────────────────────┬─────────────────────┘    └─────────────────────┬─────────────────────┘
                      │                                                │
                      └───────────────────────┬────────────────────────┘
                                              ▼
                       ┌─────────────────────────────────────────────┐
                       │       Cross-Modal Gated Fusion Head         │
                       │  • Learned Gate g = σ(W · [z_temp, z_spat]) │
                       │  • Non-Negative Softplus Multi-Horizon Out  │
                       │  • +1d, +3d, and +7d PM₂.₅ Point Forecasts  │
                       └──────────────────────┬──────────────────────┘
                                              │
                                              ▼
                       ┌─────────────────────────────────────────────┐
                       │      Split Conformal Uncertainty Layer      │
                       │  • Calibrated on 2025 Validation Residuals  │
                       │  • Distribution-Free 90% Prediction Bands   │
                       └─────────────────────────────────────────────┘

Project by:
Hamza Faheem Jehangir
