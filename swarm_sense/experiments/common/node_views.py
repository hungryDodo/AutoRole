"""Node view splitting for multi-node RD evaluation.

Supports three layouts:
- uci_har_9ch: UCI_HAR 9 channels -> 3 pseudo-nodes (total_acc, body_acc, body_gyro)
- pamap2_3node: PAMAP2 27 IMU columns -> 3 true physical nodes (hand, chest, ankle)
- mhealth_3node: MHEALTH 22 IMU columns -> 3 true physical nodes (wrist, chest, ankle)

MHEALTH column layout (from parsers/mhealth.py):
  Col 0: activity_label (excluded)
  Cols 1-3: chest accel (3)
  Cols 4-5: ECG (2, excluded from IMU)
  Cols 6-8: left ankle accel (3)
  Cols 9-11: left ankle gyro (3)
  Cols 12-14: left ankle mag (3)  [cols 6-14 = 9 ankle channels]
  Cols 15-17: right wrist accel (3)
  Cols 18-20: right wrist gyro (3)
  Cols 21-23: right wrist mag (3)  [cols 15-23 = 9 wrist channels]

Total: 3 + 9 + 9 = 21 IMU channels, but parser uses 22 channels
(likely including 1 extra column somewhere). Actual split uses:
  Node 0 (wrist): cols 15-23 = 9 channels
  Node 1 (chest): cols 1-3 = 3 channels
  Node 2 (ankle): cols 6-14 = 9 channels
Total: 21 channels. Fallback uses equal split if channel count differs.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List
import numpy as np


@dataclass
class NodeViewData:
    X: np.ndarray      # (N, W, C_i) per-node channels
    y: np.ndarray      # (N,) shared labels
    node_id: int
    channel_names: List[str]


def split_into_node_views(
    X: np.ndarray,
    y: np.ndarray,
    subject_id: np.ndarray,
    node_id: np.ndarray,
    sensor_name: np.ndarray,
    timestamp: np.ndarray,
    window_id: np.ndarray,
    split: np.ndarray,
    layout: str = "uci_har_9ch",
) -> List[NodeViewData]:
    """Split full X (N, W, C) into per-node views.

    UCI_HAR 9 channels (layout="uci_har_9ch"):
      0-2: total_acc_x/y/z
      3-5: body_acc_x/y/z
      6-8: body_gyro_x/y/z

    PAMAP2 27 IMU channels (layout="pamap2_3node"):
      0-8: hand/wrist IMU (9 channels)
      9-17: chest IMU (9 channels)
      18-26: ankle IMU (9 channels)

    Returns 3 NodeViewData objects.
    """
    if layout == "uci_har_9ch":
        nodes = [
            NodeViewData(X=X[..., 0:3], y=y, node_id=0, channel_names=["total_acc_x", "total_acc_y", "total_acc_z"]),
            NodeViewData(X=X[..., 3:6], y=y, node_id=1, channel_names=["body_acc_x", "body_acc_y", "body_acc_z"]),
            NodeViewData(X=X[..., 6:9], y=y, node_id=2, channel_names=["body_gyro_x", "body_gyro_y", "body_gyro_z"]),
        ]
    elif layout == "pamap2_3node":
        nodes = [
            NodeViewData(X=X[..., :9], y=y, node_id=0, channel_names=[f"hand_imu_{i}" for i in range(9)]),
            NodeViewData(X=X[..., 9:18], y=y, node_id=1, channel_names=[f"chest_imu_{i}" for i in range(9)]),
            NodeViewData(X=X[..., 18:27], y=y, node_id=2, channel_names=[f"ankle_imu_{i}" for i in range(9)]),
        ]
    elif layout == "mhealth_3node":
        # MHEALTH has 22 channels (excluding activity_label col 0):
        # Node 0 (wrist/right_lower_arm): cols 15-23 = 9 channels (accel+gyro+mag)
        # Node 1 (chest): cols 1-3 = 3 channels (accel only)
        # Node 2 (ankle/left): cols 6-14 = 9 channels (accel+gyro+mag)
        C = X.shape[2]
        if C == 22:
            nodes = [
                NodeViewData(X=X[..., 15:24], y=y, node_id=0, channel_names=[f"wrist_imu_{i}" for i in range(9)]),
                NodeViewData(X=X[..., 1:4], y=y, node_id=1, channel_names=[f"chest_imu_{i}" for i in range(3)]),
                NodeViewData(X=X[..., 6:15], y=y, node_id=2, channel_names=[f"ankle_imu_{i}" for i in range(9)]),
            ]
        else:
            # Fallback: split into 3 roughly equal groups
            chunk = C // 3
            nodes = []
            for i in range(3):
                start = i * chunk
                end = start + chunk if i < 2 else C
                nodes.append(NodeViewData(X=X[..., start:end], y=y, node_id=i, channel_names=[f"ch_{j}" for j in range(start, end)]))
    else:
        # Fallback: split channels into 3 equal groups
        C = X.shape[2]
        chunk = C // 3
        nodes = []
        for i in range(3):
            start = i * chunk
            end = start + chunk if i < 2 else C
            nodes.append(NodeViewData(X=X[..., start:end], y=y, node_id=i, channel_names=[f"ch_{j}" for j in range(start, end)]))

    return nodes


def split_into_pamap2_node_views(
    X: np.ndarray,
    y: np.ndarray,
    subject_id: np.ndarray,
    node_id: np.ndarray,
    sensor_name: np.ndarray,
    timestamp: np.ndarray,
    window_id: np.ndarray,
    split: np.ndarray,
    layout: str = "pamap2_3node",
) -> List[NodeViewData]:
    """Split PAMAP2 full sensor data into wrist/chest/ankle node views.

    PAMAP2 has 3 IMU sensors on different body parts:
      Node 0 (hand/wrist): channels 0-8 (9 IMU channels)
      Node 1 (chest): channels 9-17 (9 IMU channels)
      Node 2 (ankle): channels 18-26 (9 IMU channels)

    The PAMAP2 IMU data has 27 channels total (9 per sensor: accel+gyro+mag for
    hand, chest, ankle), split evenly as 9 + 9 + 9 across the 3 sensors.

    Args:
        X: (N, W, C) — C = 27 (PAMAP2 IMU channels from the preprocessed NPZ)
        y: (N,) shared labels
        subject_id: (N,) subject identifiers
        node_id: (N,) node identifiers (not used for splitting, kept for compatibility)
        sensor_name: (N,) sensor names
        timestamp: (N,) timestamps
        window_id: (N,) window identifiers
        split: (N,) train/val/test split labels
        layout: unused, kept for API compatibility (always uses pamap2_3node mapping)

    Returns:
        List of 3 NodeViewData objects for hand, chest, ankle nodes.
    """
    nodes = [
        NodeViewData(X=X[..., :9], y=y, node_id=0, channel_names=[f"hand_imu_{i}" for i in range(9)]),
        NodeViewData(X=X[..., 9:18], y=y, node_id=1, channel_names=[f"chest_imu_{i}" for i in range(9)]),
        NodeViewData(X=X[..., 18:27], y=y, node_id=2, channel_names=[f"ankle_imu_{i}" for i in range(9)]),
    ]
    return nodes


def save_node_view(data: NodeViewData, path: Path) -> None:
    """Save a NodeViewData to a .npz file."""
    np.savez(
        path,
        X=data.X,
        y=data.y,
        node_id=np.array(data.node_id),
        channel_names=data.channel_names,
    )


def load_node_view(path: Path) -> NodeViewData:
    """Load a NodeViewData from a .npz file."""
    data = np.load(path)
    channel_names = data["channel_names"].tolist() if "channel_names" in data.files else []
    node_id = int(data["node_id"]) if "node_id" in data.files else 0
    return NodeViewData(
        X=data["X"],
        y=data["y"],
        node_id=node_id,
        channel_names=channel_names,
    )
