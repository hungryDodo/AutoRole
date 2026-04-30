"""Load NPZ windowed data from Phase 1 preprocess output."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np


@dataclass(frozen=True)
class WindowedData:
    X: np.ndarray        # (N, W, C) float32
    y: np.ndarray        # (N,) int64
    subject_id: np.ndarray  # (N,) int64
    node_id: np.ndarray    # (N,) int64
    sensor_name: np.ndarray  # (N,) str
    timestamp: np.ndarray   # (N,) int64
    window_id: np.ndarray   # (N,) int64
    split: np.ndarray       # (N,) str


def load_npz(path: Path) -> WindowedData:
    """Load a Phase 1 windowed NPZ file.

    Args:
        path: Path to the .npz file (e.g., synthetic_windowed.npz)

    Returns:
        WindowedData with all contract fields.
    """
    data = np.load(path)
    mapping = {k: data[k] for k in data.files}
    required = ["X", "y", "subject_id", "node_id", "sensor_name", "timestamp", "window_id", "split"]
    missing = [k for k in required if k not in mapping]
    if missing:
        raise ValueError(f"Missing required keys in {path}: {missing}")
    return WindowedData(
        X=mapping["X"],
        y=mapping["y"],
        subject_id=mapping["subject_id"],
        node_id=mapping["node_id"],
        sensor_name=mapping["sensor_name"],
        timestamp=mapping["timestamp"],
        window_id=mapping["window_id"],
        split=mapping["split"],
    )


def _subset(data: WindowedData, indices: np.ndarray) -> WindowedData:
    return WindowedData(
        X=data.X[indices], y=data.y[indices],
        subject_id=data.subject_id[indices], node_id=data.node_id[indices],
        sensor_name=data.sensor_name[indices], timestamp=data.timestamp[indices],
        window_id=data.window_id[indices], split=data.split[indices],
    )


def train_val_test_split(
    data: WindowedData,
    val_fraction: float = 0.1,
    split_mode: str = "subject_disjoint",
) -> Tuple[WindowedData, WindowedData, WindowedData]:
    """Split data into train/val/test.

    split_mode:
        subject_disjoint: use existing split field (from preprocess)
        window_random: randomly split all windows ignoring subject
    """
    if split_mode == "window_random":
        # Random shuffle with seed, split into train/val/test
        n = len(data.y)
        indices = np.arange(n)
        rng = np.random.default_rng(42)
        rng.shuffle(indices)
        n_val = max(1, int(n * val_fraction))
        n_test = max(1, int(n * val_fraction))
        n_train = n - n_val - n_test
        train_idx = indices[:n_train]
        val_idx = indices[n_train:n_train + n_val]
        test_idx = indices[n_train + n_val:]
        return _subset(data, train_idx), _subset(data, val_idx), _subset(data, test_idx)

    # subject_disjoint: existing logic
    train_mask = data.split == "train"
    val_mask = data.split == "val"
    test_mask = data.split == "test"

    def subset(m: np.ndarray) -> WindowedData:
        return WindowedData(
            X=data.X[m], y=data.y[m], subject_id=data.subject_id[m],
            node_id=data.node_id[m], sensor_name=data.sensor_name[m],
            timestamp=data.timestamp[m], window_id=data.window_id[m], split=data.split[m],
        )

    train_data = subset(train_mask)
    val_data = subset(val_mask) if val_mask.sum() > 0 else None
    test_data = subset(test_mask)

    # If val is empty but train exists, split train into train/val
    if val_data is None and len(train_data.y) > 0:
        n_train = len(train_data.y)
        n_val = max(1, int(n_train * val_fraction))
        idx = np.arange(n_train)
        rng = np.random.default_rng(42)
        rng.shuffle(idx)
        val_idx = idx[:n_val]
        train_idx = idx[n_val:]
        # Capture original arrays before reassignment
        orig_X = train_data.X
        orig_y = train_data.y
        orig_subject = train_data.subject_id
        orig_node = train_data.node_id
        orig_sensor = train_data.sensor_name
        orig_ts = train_data.timestamp
        orig_wid = train_data.window_id
        orig_split = train_data.split
        train_data = WindowedData(
            X=orig_X[train_idx], y=orig_y[train_idx],
            subject_id=orig_subject[train_idx], node_id=orig_node[train_idx],
            sensor_name=orig_sensor[train_idx], timestamp=orig_ts[train_idx],
            window_id=orig_wid[train_idx], split=orig_split[train_idx],
        )
        val_data = WindowedData(
            X=orig_X[val_idx], y=orig_y[val_idx],
            subject_id=orig_subject[val_idx], node_id=orig_node[val_idx],
            sensor_name=orig_sensor[val_idx], timestamp=orig_ts[val_idx],
            window_id=orig_wid[val_idx], split=orig_split[val_idx],
        )

    return train_data, val_data, test_data
