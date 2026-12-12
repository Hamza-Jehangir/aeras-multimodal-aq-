# Aeras Benchmark Report: LightGBM Tabular vs. AerasNet Multimodal

| Split | Horizon | LightGBM RMSE | AerasNet RMSE | LightGBM MAE | AerasNet MAE | LightGBM R² | AerasNet R² | 90% Conformal Coverage |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Temporal Test (2026) | +1d | 12.17 | **14.29** | 7.27 | **8.33** | 0.861 | **0.809** | 89.7% |
| Temporal Test (2026) | +3d | 17.10 | **17.02** | 10.20 | **10.07** | 0.726 | **0.729** | 90.2% |
| Temporal Test (2026) | +7d | 18.94 | **18.56** | 11.36 | **10.91** | 0.668 | **0.681** | 89.9% |
| Spatial Holdout (Unseen Cities) | +1d | 6.64 | **11.23** | 4.52 | **7.08** | 0.881 | **0.663** | 91.2% |
| Spatial Holdout (Unseen Cities) | +3d | 16.00 | **11.62** | 10.33 | **7.49** | 0.314 | **0.640** | 94.2% |
| Spatial Holdout (Unseen Cities) | +7d | 18.11 | **12.46** | 11.71 | **8.02** | 0.121 | **0.587** | 94.6% |
