from __future__ import annotations
import json
from pathlib import Path
import joblib
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from src.data.multimodal_dataset import build_multimodal_datasets
from src.features.build_features import HORIZONS
from src.models.aeras_net import AerasNet
from src.models.conformal import SplitConformalCalibrator
from src.models.train_lgbm import evaluate_predictions


@torch.no_grad()
def predict_loader(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    preds_all, targets_all = [], []
    for seq, patch, y in loader:
        seq = seq.to(device)
        patch = patch.to(device)
        out = model(seq, patch).cpu().numpy()
        preds_all.append(out)
        targets_all.append(y.numpy())
    return np.concatenate(preds_all, axis=0), np.concatenate(targets_all, axis=0)


def train_multimodal(epochs: int = 18, batch_size: int = 64, lr: float = 1e-3, artifacts_dir: Path = Path("artifacts/multimodal"), metrics_out: Path = Path("docs/multimodal_metrics.json"),) -> dict:
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training AerasNet on device: {device}")

    datasets, scaler, seq_cols = build_multimodal_datasets()
    loaders = {k: DataLoader(ds, batch_size=batch_size, shuffle=(k == "train"), num_workers=0,) for k, ds in datasets.items()}

    model = AerasNet(num_temporal_features=len(seq_cols), hidden_dim=128, num_horizons=len(HORIZONS), pretrained_vision=True,).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.HuberLoss(delta=15.0)

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    metrics_out.parent.mkdir(parents=True, exist_ok=True)

    best_val_loss = float("inf")
    best_path = artifacts_dir / "aeras_net_best.pt"

    for epoch in range(1, epochs + 1):
        model.train()
        train_losses = []
        for seq, patch, y in loaders["train"]:
            seq, patch, y = seq.to(device), patch.to(device), y.to(device)
            optimizer.zero_grad()
            pred = model(seq, patch)
            loss = criterion(pred, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_losses.append(loss.item())

        scheduler.step()

        val_preds, val_targets = predict_loader(model, loaders["val_temporal"], device)
        val_loss = float(np.mean(np.abs(val_targets - val_preds)))

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), best_path)

        print(f"Epoch {epoch:02d}/{epochs:02d} | Train Huber: {np.mean(train_losses):6.2f} | Val MAE: {val_loss:6.2f}")

    # Load best checkpoint and calibrate 90% Split Conformal intervals on 2025 validation set
    model.load_state_dict(torch.load(best_path, map_location=device))
    joblib.dump({"scaler": scaler, "seq_cols": seq_cols}, artifacts_dir / "scaler_meta.joblib")

    val_preds, val_targets = predict_loader(model, loaders["val_temporal"], device)
    conformal = SplitConformalCalibrator(alpha=0.10).fit(val_targets, val_preds)
    joblib.dump(conformal, artifacts_dir / "conformal_90.joblib")

    results: dict[str, dict] = {"conformal_calibration_alpha": 0.10}

    for split_name, loader_key in [("val_temporal_2025", "val_temporal"), ("test_temporal_2026", "test_temporal"), ("holdout_spatial_unseen", "holdout_spatial"),]:
        preds, targets = predict_loader(model, loaders[loader_key], device)
        cov_stats = conformal.evaluate_coverage(targets, preds)
        results[split_name] = {"conformal_90": cov_stats}

        print(f"\n*~*~*~ AerasNet Multimodal: {split_name} ~*~*~*")
        print(f"  90% Conformal Coverage (+1d/+3d/+7d): {cov_stats['empirical_coverage']} | Mean Width: {cov_stats['mean_interval_width_ugm3']} µg/m³")
        for h_idx, h in enumerate(HORIZONS):
            m = evaluate_predictions(targets[:, h_idx], preds[:, h_idx])
            results[split_name][f"horizon_{h}d"] = m
            print(f"  +{h}d | RMSE = {m['rmse']:6.2f} | MAE = {m['mae']:6.2f} | R2 = {m['r2']:6.3f} | F1 = {m['exceedance_f1_37_5']:.3f}")

    with open(metrics_out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\nSaved multimodal benchmark and conformal calibration metrics to {metrics_out}")
    return results


if __name__ == "__main__":
    train_multimodal()