"""1D-CNN baseline model for HAR classification."""
from __future__ import annotations

import torch
import torch.nn as nn


class CNN1DBaseline(nn.Module):
    """Simple 1D-CNN: Conv1D → ReLU → Conv1D → ReLU → AdaptiveAvgPool → Linear."""

    def __init__(self, in_channels: int, num_classes: int, hidden_channels: int = 32):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, hidden_channels, kernel_size=7, padding=3)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool1d(2)
        self.conv2 = nn.Conv1d(hidden_channels, hidden_channels * 2, kernel_size=5, padding=2)
        self.relu2 = nn.ReLU()
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(hidden_channels * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, W, C) → (B, C, W)
        x = x.permute(0, 2, 1)
        x = self.conv1(x)
        x = self.relu(x)
        x = self.pool(x)
        x = self.conv2(x)
        x = self.relu2(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)

    def embedding(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 1)
        x = self.conv1(x)
        x = self.relu(x)
        x = self.pool(x)
        x = self.conv2(x)
        x = self.relu2(x)
        x = self.avgpool(x)
        return x.view(x.size(0), -1)


def build_cnn1d(in_channels: int, num_classes: int) -> CNN1DBaseline:
    return CNN1DBaseline(in_channels=in_channels, num_classes=num_classes)
