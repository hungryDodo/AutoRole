"""MLP baseline model for HAR classification."""
from __future__ import annotations

import torch
import torch.nn as nn

from .registry import register_model


class MLPBaseline(nn.Module):
    """Simple MLP: flatten → Linear → ReLU → Linear."""

    def __init__(self, in_features: int, num_classes: int, hidden_dim: int = 128):
        super().__init__()
        self.flatten = torch.nn.Flatten()
        self.fc1 = nn.Linear(in_features, hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.flatten(x)
        x = self.fc1(x)
        x = self.relu(x)
        return self.fc2(x)

    def embedding(self, x: torch.Tensor) -> torch.Tensor:
        x = self.flatten(x)
        x = self.fc1(x)
        return self.relu(x)


def build_mlp(in_channels: int, window_size: int, num_classes: int) -> MLPBaseline:
    in_features = in_channels * window_size
    return MLPBaseline(in_features=in_features, num_classes=num_classes)


def register_mlp():
    # MACs approx for (W=128, C=9, H=128, num_classes=6):
    # fc1: (128*9)*128 = 147456, fc2: 128*6 = 768
    macs = 128 * 9 * 128 + 128 * 6
    # num_params=0 since MLP is input-size dependent (deferred to build time)
    register_model("mlp", MLPBaseline, num_params=0, macs=macs, input_channels=["accel", "gyro"])


register_mlp()
