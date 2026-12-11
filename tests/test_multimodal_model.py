import numpy as np
import torch
from src.models.aeras_net import AerasNet
from src.models.conformal import SplitConformalCalibrator

def test_aeras_net_forward_and_backward() -> None:
    model = AerasNet(num_temporal_features=24, hidden_dim=64, num_horizons=3, pretrained_vision=False)
    seq = torch.randn(4, 14, 24)
    patch = torch.randn(4, 5, 64, 64)

    out = model(seq, patch)
    assert out.shape == (4, 3)
    assert torch.all(out >= 0.0)

    loss = out.sum()
    loss.backward()
    assert model.spatial_encoder.encoder.conv1.weight.grad is not None


def test_split_conformal_calibrator_bounds() -> None:
    rng = np.random.default_rng(42)
    y_cal_true = rng.uniform(10.0, 120.0, size=(200, 3))
    y_cal_pred = y_cal_true + rng.normal(0.0, 8.0, size=(200, 3))

    cal = SplitConformalCalibrator(alpha=0.10).fit(y_cal_true, y_cal_pred)
    lower, upper = cal.predict_intervals(y_cal_pred[:10])

    assert lower.shape == (10, 3)
    assert upper.shape == (10, 3)
    assert np.all(lower >= 0.0)
    assert np.all(lower <= upper)