# aeras-multimodal-aq

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-ee4c2c.svg)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-ONNX%20Serving-009688.svg)](https://fastapi.tiangolo.com/)
[![Docker](https://img.shields.io/badge/Docker-Containerized-2496ed.svg)](https://www.docker.com/)

## 🎯 What This Project Achieves

This project evolves retrospective statistical air quality research into an **end-to-end, multi-modal deep learning forecasting system** capable of predicting urban $\text{PM}_{2.5}$ concentrations at **$t+1$, $t+3$, and $t+7$ day horizons**.

Specifically, the system achieves four core objectives:
1. **Cross-Regional Generalization:** Models air quality dynamics across **12 climatically and topographically distinct cities** spanning South Asia (*Islamabad, Lahore, Karachi, Delhi, Dhaka, Kathmandu*) and Europe (*Milan, Warsaw, Coimbra, Vienna, Stuttgart, Athens*).
2. **Multi-Modal Environmental Fusion:** Combines high-frequency meteorological and pollutant time-series with orbital remote sensing imagery to capture both short-term atmospheric dispersion and long-term urban land-use structure.
3. **Calibrated Risk Quantification:** Replaces bare point estimates with **statistically calibrated 90% prediction intervals**, enabling decision-makers to evaluate worst-case pollution exceedance risk rather than average error alone.
4. **Production-Ready MLOps:** Bridges the gap between research notebooks and deployable software through leak-free validation, experiment tracking, ONNX runtime optimization, and containerized REST inference.

---

## 🛠️ What I Built (Engineering Scope & Architecture)

The repository is structured as a modular, four-layer machine learning system:

### 1. Spatiotemporal Data Ingestion & Alignment
* **Asynchronous Time-Series Pipeline:** Built an async Python client (`httpx`) to ingest historical daily meteorological variables (temperature, humidity, wind speed/direction, surface pressure, precipitation, boundary layer height) and atmospheric pollutants ($\text{PM}_{2.5}$, $\text{PM}_{10}$, $\text{NO}_2$, $\text{SO}_2$, $\text{CO}$, $\text{O}_3$) via the Open-Meteo Archive API, consolidated into compressed Parquet and DuckDB storage.
* **Satellite Raster Extraction:** Extracted multi-band $64 \times 64$ orbital patches (Sentinel-2 optical/urban indices + Sentinel-5P aerosol data) via Google Earth Engine aligned to each city's bounding box.
* **Physics-Informed Feature Engineering:** Decomposed wind vectors into orthogonal zonal ($u$) and meridional ($v$) components and computed atmospheric ventilation indices ($\text{wind speed} \times \text{boundary layer height}$) to capture winter temperature-inversion trapping.

### 2. Leak-Free Validation & Tabular Benchmarking
* **Two-Axis Evaluation Split:** Enforced strict **temporal holdout** (training on 2021–2024, calibrating on 2025, testing on 2026) alongside **zero-shot spatial holdout** (completely excluding *Kathmandu* and *Stuttgart* from training) to measure true out-of-distribution generalization.
* **Baseline Modeling:** Trained and tuned multi-horizon `LightGBM` models with lagged and rolling statistical features to establish a rigorous tabular performance benchmark.

### 3. Multi-Modal Deep Fusion, Uncertainty & Explainability
* **Gated Fusion Network (`PyTorch`):** Designed a dual-branch neural architecture combining a **1D-CNN + Transformer Encoder** (processing 14-day multivariate weather/pollutant sequences) with a **ResNet-18 Spatial Encoder** (extracting land-use embeddings from satellite patches) via a learned gating mechanism.
* **Split Conformal Prediction:** Implemented distribution-free conformal calibration on the 2025 validation set to generate finite-sample 90% prediction intervals across all forecast horizons.
* **Model Interpretability:** Integrated `Captum` (Integrated Gradients) for temporal feature attribution and `Grad-CAM` overlays to visualize spatial zones driving high-pollution predictions.

### 4. MLOps, Serving & Interactive Exploration
* **Low-Latency Serving:** Tracked experiments in `MLflow`, exported the fused PyTorch graph to `ONNX` for `<25ms` CPU inference, and exposed `/predict`, `/explain`, and `/health` endpoints via `FastAPI` and `Pydantic`.
* **CI/CD & Dashboarding:** Containerized the inference service with `Docker`, automated linting and schema/leakage unit tests via `GitHub Actions`, and built an interactive `Streamlit` dashboard for horizon forecasting and uncertainty exploration.

---

## 📚 Key Technical & Research Learnings

* **Preventing Spatiotemporal Data Leakage:** Standard random or $k$-fold cross-validation severely inflates environmental forecasting metrics due to temporal autocorrelation and spatial proximity. Designing strict chronological and unseen-city splits revealed how models actually perform under distribution shifts.
* **Domain Physics Boosts Representation Learning:** Raw wind direction angles ($0^\circ$–$360^\circ$) introduce artificial boundary discontinuities; converting them into continuous $(u, v)$ vectors and modeling boundary-layer ventilation significantly improved multi-day inversion forecasts.
* **Tabular vs. Multi-Modal Trade-Offs:** While gradient-boosted trees (`LightGBM`) are remarkably strong on short-term ($t+1$) autoregressive tabular lags, fusing spatial satellite context with temporal attention improves $t+3$ and $t+7$ horizon stability and zero-shot transfer to unseen cities.
* **Uncertainty Matters More Than Point Accuracy in Environmental ML:** Implementing Split Conformal Prediction demonstrated how to wrap any black-box neural network with mathematically grounded coverage guarantees without retraining.
