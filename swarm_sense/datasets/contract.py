from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, TypedDict

import numpy as np


class WindowedSample(TypedDict):
    X: np.ndarray
    y: int
    subject_id: int
    node_id: int
    sensor_name: str
    timestamp: int
    window_id: int
    split: str


@dataclass(frozen=True)
class WindowSpec:
    window_sec: float
    stride_sec: float
    sample_rate_hz: float

    @property
    def window_size(self) -> int:
        return int(round(self.window_sec * self.sample_rate_hz))

    @property
    def stride_size(self) -> int:
        return int(round(self.stride_sec * self.sample_rate_hz))


@dataclass(frozen=True)
class SplitSpec:
    train_ratio: float = 0.7
    val_ratio: float = 0.1
    test_ratio: float = 0.2

    def validate(self) -> None:
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(total - 1.0) > 1e-9:
            raise ValueError("Split ratios must sum to 1.0")


@dataclass(frozen=True)
class PreprocessContract:
    dataset_id: str
    window: WindowSpec
    split: SplitSpec
    label_map: Dict[int, str]
    sensor_names: List[str]


def validate_output_schema(data: Dict[str, np.ndarray]) -> None:
    required = [
        "X",
        "y",
        "subject_id",
        "node_id",
        "sensor_name",
        "timestamp",
        "window_id",
        "split",
    ]
    missing = [k for k in required if k not in data]
    if missing:
        raise ValueError(f"Missing output keys: {missing}")

    n = data["X"].shape[0]
    for key in required[1:]:
        if len(data[key]) != n:
            raise ValueError(f"Length mismatch for {key}: {len(data[key])} != {n}")
