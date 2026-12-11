from __future__ import annotations
import math
import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 64) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1), :]


class MultispectralSpatialEncoder(nn.Module):
    """5-channel (R, G, B, NDVI, NDBI) ResNet-18 spatial encoder."""

    def __init__(self, out_dim: int = 128, pretrained: bool = True) -> None:
        super().__init__()
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = resnet18(weights=weights)

        old_conv = backbone.conv1
        new_conv = nn.Conv2d(in_channels=5, out_channels=old_conv.out_channels, kernel_size=old_conv.kernel_size, stride=old_conv.stride, padding=old_conv.padding, bias=False,)
        with torch.no_grad():
            new_conv.weight[:, :3] = old_conv.weight
            # Initialize NDVI and NDBI filters with the RGB filter mean for stable early gradients
            mean_rgb = old_conv.weight.mean(dim=1, keepdim=True)
            new_conv.weight[:, 3:5] = mean_rgb.repeat(1, 2, 1, 1)

        backbone.conv1 = new_conv
        in_features = backbone.fc.in_features
        backbone.fc = nn.Sequential(nn.Linear(in_features, out_dim), nn.LayerNorm(out_dim), nn.GELU(),)
        self.encoder = backbone

    def forward(self, patch: torch.Tensor) -> torch.Tensor:
        return self.encoder(patch)


class TemporalAtmosphericEncoder(nn.Module):
    """Transformer encoder over 14-day multivariate physics & air-quality sequences."""

    def __init__(self, num_features: int, d_model: int = 128, nhead: int = 4, num_layers: int = 2, dropout: float = 0.15,) -> None:
        super().__init__()
        self.input_proj = nn.Sequential(nn.Linear(num_features, d_model), nn.LayerNorm(d_model),nn.GELU(),)
        self.pos_enc = PositionalEncoding(d_model=d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2, dropout=dropout, activation="gelu", batch_first=True,)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        # seq: (B, T, F)
        h = self.pos_enc(self.input_proj(seq))
        h = self.transformer(h)
        # Fuse final-step state with temporal mean pooling
        return 0.5 * (h[:, -1, :] + h.mean(dim=1))


class AerasNet(nn.Module):
    """Gated Multimodal Spatial-Temporal Forecaster (+1d, +3d, +7d PM2.5)."""

    def __init__(self, num_temporal_features: int, hidden_dim: int = 128, num_horizons: int = 3, pretrained_vision: bool = True,) -> None:
        super().__init__()
        self.spatial_encoder = MultispectralSpatialEncoder(out_dim=hidden_dim, pretrained=pretrained_vision)
        self.temporal_encoder = TemporalAtmosphericEncoder(num_features=num_temporal_features, d_model=hidden_dim)

        # Cross-modal gating mechanism learns how much weight to give land-use vs meteorology
        self.gate = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.Sigmoid(),)
        self.head = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.GELU(), nn.Dropout(0.2), nn.Linear(hidden_dim, num_horizons),)

    def forward(self, seq: torch.Tensor, patch: torch.Tensor) -> torch.Tensor:
        z_temp = self.temporal_encoder(seq)
        z_spat = self.spatial_encoder(patch)
        g = self.gate(torch.cat([z_temp, z_spat], dim=-1))
        fused = torch.cat([z_temp, g * z_spat], dim=-1)
        # Ensure non-negative PM2.5 concentrations
        return torch.nn.functional.softplus(self.head(fused))