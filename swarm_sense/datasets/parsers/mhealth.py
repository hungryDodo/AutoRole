"""MHEALTH dataset parser.

MHEALTH (Mobile HEALTH) dataset comprises body motion and vital signs
recordings from 10 volunteers performing physical activities.

Dataset format:
- 50Hz sampling rate
- Columns: activity_label (0-12), chest sensors (17 cols), right_wrist (17 cols), left_ankle (17 cols)
- Chest: 3 accel + 3 gyro + 3 mag + 2 ECG = 11 cols
- Wrist/Ankle: 3 accel + 3 gyro + 3 mag = 9 cols each
- Total: 1 + 11 + 9 + 9 = 30 columns per row

Activity labels (0-12):
  0: standing
  1: walking
  2: stairs_up
  3: stairs_down
  4: lying
  5: sitting
  6: rope_jumping
  7: cycling
  8: jogging
  9: running
  10: jump_front
  11: jump_back
  12: standing_sitting_transfer
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


# MHEALTH activity label mapping (original 0-12 → registry 0-12)
MHEALTH_LABEL_MAP = {
    0: 0,   # standing
    1: 1,   # walking
    2: 2,   # stairs_up
    3: 3,   # stairs_down
    4: 4,   # lying
    5: 5,   # sitting
    6: 6,   # rope_jumping
    7: 7,   # cycling
    8: 8,   # jogging
    9: 9,   # running
    10: 10, # jump_front
    11: 11, # jump_back
    12: 12, # standing_sitting_transfer
}

MHEALTH_ACTIVITY_NAMES = {
    0: "standing",
    1: "walking",
    2: "stairs_up",
    3: "stairs_down",
    4: "lying",
    5: "sitting",
    6: "rope_jumping",
    7: "cycling",
    8: "jogging",
    9: "running",
    10: "jump_front",
    11: "jump_back",
    12: "standing_sitting_transfer",
}

# MHEALTH column layout (0-indexed):
# Col 0: activity_label
# Cols 1-11: chest sensor (11 cols: accel xyz, gyro xyz, mag xyz, ECG 2-lead)
# Cols 12-20: right_wrist sensor (9 cols: accel xyz, gyro xyz, mag xyz)
# Cols 21-29: left_ankle sensor (9 cols: accel xyz, gyro xyz, mag xyz)
CHEST_COLS = slice(1, 12)    # 11 cols: accel(3) + gyro(3) + mag(3) + ECG(2)
WRIST_COLS = slice(12, 21)   # 9 cols: accel(3) + gyro(3) + mag(3)
ANKLE_COLS = slice(21, 30)   # 9 cols: accel(3) + gyro(3) + mag(3)

# Sensor channel names for each of the 3 body locations
SENSOR_CHANNEL_NAMES = [
    # chest (11 channels)
    "chest_acc_x", "chest_acc_y", "chest_acc_z",
    "chest_gyro_x", "chest_gyro_y", "chest_gyro_z",
    "chest_mag_x", "chest_mag_y", "chest_mag_z",
    "chest_ecg_1", "chest_ecg_2",
    # right wrist (9 channels)
    "wrist_acc_x", "wrist_acc_y", "wrist_acc_z",
    "wrist_gyro_x", "wrist_gyro_y", "wrist_gyro_z",
    "wrist_mag_x", "wrist_mag_y", "wrist_mag_z",
    # left ankle (9 channels)
    "ankle_acc_x", "ankle_acc_y", "ankle_acc_z",
    "ankle_gyro_x", "ankle_gyro_y", "ankle_gyro_z",
    "ankle_mag_x", "ankle_mag_y", "ankle_mag_z",
]

SAMPLE_RATE_HZ = 50.0
DEFAULT_WINDOW_SEC = 10.0
DEFAULT_STRIDE_SEC = 5.0


class MHEALTHParser:
    """MHEALTH dataset parser.

    Parses MHEALTH CSV/LOG files and returns windowed HAR data.
    """

    VALID_POSITIONS = {"chest", "left_wrist", "left_ankle"}

    def __init__(
        self,
        data_dir: Path,
        position: str = "chest",
        window_size: int = 100,
        stride: int = 50,
    ):
        if position not in self.VALID_POSITIONS:
            raise ValueError(
                f"Invalid position '{position}'. Must be one of {self.VALID_POSITIONS}"
            )
        self.data_dir = Path(data_dir)
        self.position = position
        self.window_size = window_size
        self.stride = stride

    def get_role_config(self) -> Dict:
        """Return role config dict for this dataset."""
        return {
            "role_type": "perception_har",
            "position": self.position,
            "window_size": self.window_size,
            "stride": self.stride,
            "sample_rate_hz": SAMPLE_RATE_HZ,
            "num_classes": 13,
            "label_map": {i: name for i, name in MHEALTH_ACTIVITY_NAMES.items()},
        }


def read_mhealth_csv(filepath: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Read MHEALTH CSV file.

    Returns (data, activity_ids):
      data: (N, 29) raw sensor columns as float64 (NaN for missing)
      activity_ids: (N,) int64
    """
    # Try comma delimiter first (MHEALTH uses comma-separated)
    try:
        data = np.loadtxt(filepath, dtype=np.float64, delimiter=",")
    except ValueError:
        # Fallback to space/whitespace delimiter
        data = np.loadtxt(filepath, dtype=np.float64)

    # Label is LAST column (col 23, 0-indexed), not col 0
    # Col 0 is chest acceleration X, not activity label
    activity_ids = data[:, -1].astype(np.int64)
    # Sensor columns are 0-22 (23 IMU cols: chest 11 + wrist 9 + ankle 9, excluding ECG)
    sensor_data = data[:, :-1]
    return sensor_data, activity_ids


def parse_mhealth_raw(
    root: Path,
    filter_activities: bool = True,
    limit_subjects: Optional[int] = None,
) -> Dict[str, np.ndarray]:
    """Parse MHEALTH subject files from a root directory.

    Expected layout under ``root``:
        mHealth_subject*.log or mHealth_subject*.csv
    Or any CSV/LOG file conforming to MHEALTH 30-column format.

    Args:
        root: Root directory containing subject files
        filter_activities: If True, filter to known activity labels (0-12)
        limit_subjects: Optional limit on number of subjects to process

    Returns dict with:
        raw_X: (N, 29) float32  -- extracted sensor data
        activity_ids: (N,) int64 -- raw MHEALTH activity IDs (0-12)
        subject_ids: (N,) int64 -- subject IDs extracted from filename
        timestamps: (N,) float64 -- original timestamps (sample index / 50Hz)
    """
    # Find CSV or LOG files
    mhealth_files: List[Path] = []
    for pattern in ["**/*.csv", "**/*.log", "*.csv", "*.log"]:
        mhealth_files.extend(root.glob(pattern))

    if not mhealth_files:
        raise FileNotFoundError(
            f"No .csv or .log files found in {root}. "
            "Expected MHEALTH subject files (e.g., mHealth_subject1.log). "
            f"MHEALTH directory layout: subject CSV/LOG files directly under {root}."
        )

    # Sort for reproducibility; limit if requested
    mhealth_files = sorted(mhealth_files)
    if limit_subjects is not None:
        mhealth_files = mhealth_files[:limit_subjects]

    all_sensor_data: List[np.ndarray] = []
    all_activity_ids: List[np.ndarray] = []
    all_subject_ids: List[np.ndarray] = []

    for file_path in mhealth_files:
        # Extract subject ID from filename
        fname = file_path.name
        subj_id = 0
        for part in fname.replace("mHealth_", "").replace("mhealth_", "").split("_"):
            if part.isdigit():
                subj_id = int(part)
                break
            # Try to extract from "subjectN" pattern (strip extension first)
            base = part.replace(".log", "").replace(".csv", "").replace(".LOG", "")
            if base.startswith("subject") and base[7:].isdigit():
                subj_id = int(base[7:])
                break

        sensor_data, activity_ids = read_mhealth_csv(file_path)

        # Extract sensor channels (chest + wrist + ankle = 29 channels)
        chest_data = sensor_data[:, CHEST_COLS]
        wrist_data = sensor_data[:, WRIST_COLS]
        ankle_data = sensor_data[:, ANKLE_COLS]

        # Concatenate: (N, 29)
        combined = np.concatenate([chest_data, wrist_data, ankle_data], axis=-1).astype(np.float32)

        all_sensor_data.append(combined)
        all_activity_ids.append(activity_ids)
        all_subject_ids.append(np.full(len(activity_ids), subj_id, dtype=np.int64))

    X = np.concatenate(all_sensor_data, axis=0)
    activity_ids = np.concatenate(all_activity_ids, axis=0)
    subject_ids = np.concatenate(all_subject_ids, axis=0)

    n = len(X)

    # Map activity IDs to registry label indices
    y = np.empty(n, dtype=np.int64)
    for mhealth_id, registry_id in MHEALTH_LABEL_MAP.items():
        y[activity_ids == mhealth_id] = registry_id

    # Filter out label 0 (null class / standing) when filter_activities=True
    if filter_activities:
        valid_mask = activity_ids != 0
        X = X[valid_mask]
        y = y[valid_mask]
        subject_ids = subject_ids[valid_mask]

    return {
        "raw_X": X,
        "y": y,
        "activity_ids": activity_ids[valid_mask] if filter_activities else activity_ids,
        "subject_id": subject_ids,
    }


def window_mhealth_data(
    raw_data: Dict[str, np.ndarray],
    window_sec: float = DEFAULT_WINDOW_SEC,
    stride_sec: float = DEFAULT_STRIDE_SEC,
) -> Dict[str, np.ndarray]:
    """Window continuous MHEALTH data into fixed-size windows.

    Args:
        raw_data: Output of parse_mhealth_raw()
        window_sec: Window duration in seconds (default 10.0)
        stride_sec: Stride in seconds (default 5.0)

    Returns dict with windowed arrays conforming to the contract:
        X        : (N_windows, window_size, 29) float32
        y        : (N_windows,) int64
        subject_id: (N_windows,) int64
        node_id  : (N_windows,) int64
        sensor_name: (N_windows,) str
        timestamp: (N_windows,) int64  -- window start timestamp (ms)
        window_id: (N_windows,) int64
        split    : (N_windows,) str
    """
    window_size = int(window_sec * SAMPLE_RATE_HZ)   # 500 samples at 50Hz
    stride = int(stride_sec * SAMPLE_RATE_HZ)         # 250 samples

    X_raw = raw_data["raw_X"]
    y_raw = raw_data["y"]
    subject_ids = raw_data["subject_id"]

    n = X_raw.shape[0]

    # Collect windows
    X_windows: List[np.ndarray] = []
    y_windows: List[np.ndarray] = []
    subj_windows: List[np.ndarray] = []
    ts_windows: List[np.ndarray] = []
    window_id_start = 0

    # Process each subject separately to avoid cross-subject windows
    unique_subjects = np.unique(subject_ids)
    for subj in unique_subjects:
        mask = subject_ids == subj
        X_subj = X_raw[mask]
        y_subj = y_raw[mask]

        n_subj = len(X_subj)
        starts = list(range(0, n_subj - window_size + 1, stride))

        for start in starts:
            X_windows.append(X_subj[start:start + window_size])
            y_windows.append(y_subj[start])
            subj_windows.append(subj)
            ts_windows.append(start)  # sample index as timestamp

    if not X_windows:
        raise ValueError(
            f"Dataset too small for {window_sec}s window at {SAMPLE_RATE_HZ}Hz. "
            f"Need at least {window_size} samples per subject."
        )

    X = np.stack(X_windows, axis=0).astype(np.float32)
    y = np.array(y_windows, dtype=np.int64)
    ts_arr = np.array(ts_windows, dtype=np.float64)
    subj_arr = np.array(subj_windows, dtype=np.int64)

    n_windows = len(X)
    window_ids = np.arange(n_windows, dtype=np.int64)

    # Convert timestamp to ms (sample index / 50Hz * 1000)
    ts_ms = (ts_arr / SAMPLE_RATE_HZ * 1000).astype(np.int64)

    # Subject-disjoint split: subjects % 10 < 7 → train, >= 7 → test
    split_arr = np.empty(n_windows, dtype="U10")
    split_arr[:] = "train"
    split_arr[subj_arr % 10 >= 7] = "test"

    return {
        "X": X,
        "y": y,
        "subject_id": subj_arr,
        "node_id": np.zeros(n_windows, dtype=np.int64),
        "sensor_name": np.full(n_windows, "imu", dtype="U16"),
        "timestamp": ts_ms,
        "window_id": window_ids,
        "split": split_arr,
    }


def parse_mhealth(
    root: Path,
    window_sec: float = DEFAULT_WINDOW_SEC,
    stride_sec: float = DEFAULT_STRIDE_SEC,
    filter_activities: bool = True,
) -> Dict[str, np.ndarray]:
    """Parse and window MHEALTH data in one call.

    This is the main entry point. It calls parse_mhealth_raw() to load raw data,
    then window_mhealth_data() to create fixed-size windows.

    Returns a dict with windowed arrays conforming to the contract:
        X        : (N, W, 29) float32
        y        : (N,) int64
        subject_id: (N,) int64
        node_id  : (N,) int64
        sensor_name: (N,) str
        timestamp: (N,) int64
        window_id: (N,) int64
        split    : (N,) str
    """
    raw_data = parse_mhealth_raw(root, filter_activities=filter_activities)
    return window_mhealth_data(raw_data, window_sec=window_sec, stride_sec=stride_sec)