"""Depthwise Separable CNN (DS-CNN) baseline for HAR classification."""
from __future__ import annotations

import torch
import torch.nn as nn


class DSCNNBaseline(nn.Module):
    """Depthwise Separable CNN: multiple DWConv layers + pointwise + classification head."""

    def __init__(self, in_channels: int, num_classes: int, hidden_channels: int = 64):
        super().__init__()
        # Depthwise separable conv block 1
        self.dwconv1 = nn.Conv1d(in_channels, in_channels, kernel_size=7, padding=3, groups=in_channels)
        self.bn1 = nn.BatchNorm1d(in_channels)
        self.pwconv1 = nn.Conv1d(in_channels, hidden_channels, kernel_size=1)
        self.bn2 = nn.BatchNorm1d(hidden_channels)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool1d(2)

        # Block 2
        self.dwconv2 = nn.Conv1d(hidden_channels, hidden_channels, kernel_size=5, padding=2, groups=hidden_channels)
        self.bn3 = nn.BatchNorm1d(hidden_channels)
        self.pwconv2 = nn.Conv1d(hidden_channels, hidden_channels * 2, kernel_size=1)
        self.bn4 = nn.BatchNorm1d(hidden_channels * 2)
        self.relu2 = nn.ReLU()

        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(hidden_channels * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, W, C) → (B, C, W)
        x = x.permute(0, 2, 1)
        x = self.dwconv1(x)
        x = self.bn1(x)
        x = self.pwconv1(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.pool(x)

        x = self.dwconv2(x)
        x = self.bn3(x)
        x = self.pwconv2(x)
        x = self.bn4(x)
        x = self.relu2(x)

        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)

    def embedding(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 1)
        x = self.dwconv1(x)
        x = self.bn1(x)
        x = self.pwconv1(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.pool(x)

        x = self.dwconv2(x)
        x = self.bn3(x)
        x = self.pwconv2(x)
        x = self.bn4(x)
        x = self.relu2(x)

        x = self.avgpool(x)
        return x.view(x.size(0), -1)


def build_dscnn(in_channels: int, num_classes: int) -> DSCNNBaseline:
    return DSCNNBaseline(in_channels=in_channels, num_classes=num_classes)
