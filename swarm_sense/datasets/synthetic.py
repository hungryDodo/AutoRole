from __future__ import annotations

from typing import Dict

import numpy as np


def make_synthetic_windows(
    n_samples: int,
    window_size: int,
    n_channels: int,
    n_classes: int,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)

    X = rng.normal(loc=0.0, scale=1.0, size=(n_samples, window_size, n_channels)).astype(np.float32)
    y = rng.integers(low=0, high=n_classes, size=n_samples, dtype=np.int64)

    n_subjects = max(4, min(10, n_samples // 8))
    subject_id = (np.arange(n_samples) % n_subjects).astype(np.int64)
    node_id = np.zeros(n_samples, dtype=np.int64)
    sensor_name = np.array(["imu"] * n_samples, dtype="U16")
    timestamp = (np.arange(n_samples, dtype=np.int64) * 1000)
    window_id = np.arange(n_samples, dtype=np.int64)

    split = np.empty(n_samples, dtype="U10")
    split[:] = "train"
    split[subject_id % 10 == 7] = "val"
    split[subject_id % 10 >= 8] = "test"

    return {
        "X": X,
        "y": y,
        "subject_id": subject_id,
        "node_id": node_id,
        "sensor_name": sensor_name,
        "timestamp": timestamp,
        "window_id": window_id,
        "split": split,
    }
