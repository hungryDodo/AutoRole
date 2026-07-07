from __future__ import annotations

from typing import Dict

import torch
from torch import nn


class CentralizedTeacher(nn.Module):
    """Small centralized teacher used only during training."""

    def __init__(self, cfg: Dict):
        super().__init__()
        m = cfg["model"]
        n = int(cfg["data"]["num_nodes"])
        sensor_dim = int(m["sensor_dim"])
        hidden = max(64, int(m["hidden_dim"]) * 4)
        self.net = nn.Sequential(
            nn.Linear(n * sensor_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n * int(m["task_dim"])),
        )
        self.n = n
        self.task_dim = int(m["task_dim"])

    def forward(self, x):
        b, n, c = x.shape
        return self.net(x.reshape(b, n * c)).reshape(b, n, self.task_dim)
