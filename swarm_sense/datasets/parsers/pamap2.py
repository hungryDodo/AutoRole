"""Parser for PAMAP2 dataset format.

PAMAP2 (Physical Activity Monitoring) dataset.
- Protocol subjects 101-104, Optional subjects 105-109
- 100Hz IMU sampling, heart rate at ~9Hz
- 54 columns: timestamp, activityId, heartRate, hand18, chest18, ankle18
- activityId=0 is "other/transient" — filtered by default
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


# PAMAP2 label mapping (activityId → registry label index)
# Original PAMAP2 has 12 labeled activities (IDs 1-12) plus ID 0 (no activity).
# Activity 0 is filtered. IDs 1-12 map to registry 0-11.
PAMAP2_LABEL_MAP = {
    1: 0,   # lying
    2: 1,   # sitting
    3: 2,   # standing
    4: 3,   # walking
    5: 4,   # running
    6: 5,   # cycling
    7: 6,   # Nordic walking
    8: 7,   # ascending stairs
    9: 8,   # descending stairs
    10: 9,  # vacuum cleaning
    11: 10, # ironing
    12: 11, # rope jumping
    # 0 = no activity → filtered
}

# Full descriptive names for reference
PAMAP2_ACTIVITY_NAMES = {
    0: "other/transient",
    1: "lying",
    2: "sitting",
    3: "standing",
    4: "walking",
    5: "running",
    6: "cycling",
    7: "Nordic walking",
    8: "ascending stairs",
    9: "descending stairs",
    10: "vacuum cleaning",
    11: "ironing",
    12: "rope jumping",
}

# Sensor column ranges (0-indexed from file columns)
# File columns: 0=timestamp, 1=activityId, 2=heartRate, 3-20=hand, 21-38=chest, 39-56=ankle
HAND_IMU_COLS = slice(3, 21)    # 18 columns
CHEST_IMU_COLS = slice(21, 39)  # 18 columns
ANKLE_IMU_COLS = slice(39, 57)  # 18 columns

# Per-sensor channel names (9 channels per sensor × 3 sensors = 27 total)
# Using accel(3) + gyro(3) + mag(3) = 9 channels per sensor
SENSOR_CHANNEL_NAMES = [
    # hand (columns 3,5,7,9,11,13,15,17,19 → every other from start of hand block)
    "hand_acc_x", "hand_acc_y", "hand_acc_z",
    "hand_gyro_x", "hand_gyro_y", "hand_gyro_z",
    "hand_mag_x", "hand_mag_y", "hand_mag_z",
    # chest
    "chest_acc_x", "chest_acc_y", "chest_acc_z",
    "chest_gyro_x", "chest_gyro_y", "chest_gyro_z",
    "chest_mag_x", "chest_mag_y", "chest_mag_z",
    # ankle
    "ankle_acc_x", "ankle_acc_y", "ankle_acc_z",
    "ankle_gyro_x", "ankle_gyro_y", "ankle_gyro_z",
    "ankle_mag_x", "ankle_mag_y", "ankle_mag_z",
]

# Indices within each 18-column IMU block for accel/gyro/mag (every other column)
_IMU_ACCEL_COLS = [0, 1, 2]
_IMU_GYRO_COLS = [3, 4, 5]
_IMU_MAG_COLS = [6, 7, 8]

SAMPLE_RATE_HZ = 100.0
DEFAULT_WINDOW_SEC = 5.12
DEFAULT_STRIDE_SEC = 2.56


def _extract_imu_cols(raw_cols: np.ndarray, sensor_offset: int) -> np.ndarray:
    """Extract 9 channels (accel+gyro+mag) from an 18-column IMU block.

    Each 18-column IMU block layout:
      0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17
      acc_x,acc_y,acc_z, gyro_x,gyro_y,gyro_z, mag_x,mag_y,mag_z, quaternion...

    We take every other column starting at offset to get accel(3) + gyro(3) + mag(3).
    """
    indices = []
    for base in [0, 3, 6]:  # accel, gyro, mag start positions within block
        for i in range(3):
            indices.append(base + i)
    # Filter to only indices < 18 (in case of short blocks)
    indices = [j for j in indices if j < 18]
    return raw_cols[..., indices]


def read_pamap2_dat(filepath: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read PAMAP2 .dat file.

    Returns (data, timestamps, activity_ids):
      data: (N, 54) raw columns as float64 (NaN for missing)
      timestamps: (N,) float
      activity_ids: (N,) int
    """
    # PAMAP2 .dat uses space-separated values with NaN for missing
    data = np.loadtxt(filepath, dtype=np.float64)
    timestamps = data[:, 0]
    activity_ids = data[:, 1].astype(np.int64)
    return data, timestamps, activity_ids


def parse_pamap2_dat(
    root: Path,
    filter_activities: bool = True,
    limit_subjects: Optional[int] = None,
) -> Dict[str, np.ndarray]:
    """Parse PAMAP2 subject files from a root directory.

    Expected layout under ``root``:
        Protocol/subject101.dat   (or subject101.dat directly)
        Optional/subject105.dat
    Or any .dat file that conforms to PAMAP2 54-column format.

    Args:
        root: Root directory containing subject .dat files
        filter_activities: If True (default), filter out activityId==0 (other/transient)
        limit_subjects: Optional limit on number of subjects to process

    Returns dict with:
        raw_X: (N, 27) float32  -- extracted accel+gyro+mag per sensor
        timestamps: (N,) float64 -- original timestamps
        activity_ids: (N,) int64 -- raw PAMAP2 activity IDs (1-12)
        heart_rate: (N,) float64 -- heart rate or NaN
        subject_ids: (N,) int64 -- subject IDs extracted from filename
        node_id: (N,) int64 -- zeros (single-node baseline)
        sensor_name: (N,) str -- "imu"
        split: (N,) str -- "train" or "test" (subject-disjoint 80/20)
    """
    # Find all .dat files
    dat_files: List[Path] = []
    for pattern in ["**/*.dat", "*.dat"]:
        dat_files.extend(root.glob(pattern))

    if not dat_files:
        raise FileNotFoundError(
            f"No .dat files found in {root}. "
            "Expected PAMAP2 subject .dat files (e.g., subject101.dat). "
            "PAMAP2 directory layout: Protocol/subject101.dat etc."
        )

    # Sort for reproducibility; limit if requested
    dat_files = sorted(dat_files)
    if limit_subjects is not None:
        dat_files = dat_files[:limit_subjects]

    all_raw_X: List[np.ndarray] = []
    all_timestamps: List[np.ndarray] = []
    all_activity_ids: List[np.ndarray] = []
    all_heart_rate: List[np.ndarray] = []
    all_subject_ids: List[np.ndarray] = []

    for dat_path in dat_files:
        # Extract subject ID from filename (e.g., subject101.dat → 101)
        fname = dat_path.name
        try:
            subj_id = int(fname.replace("subject", "").replace(".dat", ""))
        except ValueError:
            subj_id = 0

        raw_data, timestamps, activity_ids = read_pamap2_dat(dat_path)

        # Extract 9 channels per sensor (27 total)
        hand_raw = raw_data[:, HAND_IMU_COLS]
        chest_raw = raw_data[:, CHEST_IMU_COLS]
        ankle_raw = raw_data[:, ANKLE_IMU_COLS]

        hand_9 = _extract_imu_cols(hand_raw, 0)
        chest_9 = _extract_imu_cols(chest_raw, 0)
        ankle_9 = _extract_imu_cols(ankle_raw, 0)

        # Concatenate: (N, 27)
        sensor_data = np.concatenate([hand_9, chest_9, ankle_9], axis=-1).astype(np.float32)

        heart_rate = raw_data[:, 2]  # column 2 = heartRate

        all_raw_X.append(sensor_data)
        all_timestamps.append(timestamps)
        all_activity_ids.append(activity_ids)
        all_heart_rate.append(heart_rate)
        all_subject_ids.append(np.full(len(activity_ids), subj_id, dtype=np.int64))

    X = np.concatenate(all_raw_X, axis=0)
    timestamps = np.concatenate(all_timestamps, axis=0)
    activity_ids = np.concatenate(all_activity_ids, axis=0)
    heart_rate = np.concatenate(all_heart_rate, axis=0)
    subject_ids = np.concatenate(all_subject_ids, axis=0)

    # Filter out activityId==0 (no activity) and activities not in PAMAP2_LABEL_MAP (7+)
    if filter_activities:
        wanted_ids = set(PAMAP2_LABEL_MAP.keys())  # {1, 2, 3, 4, 5, 6}
        valid_mask = np.array([aid in wanted_ids for aid in activity_ids], dtype=bool)
        X = X[valid_mask]
        timestamps = timestamps[valid_mask]
        activity_ids = activity_ids[valid_mask]
        heart_rate = heart_rate[valid_mask]
        subject_ids = subject_ids[valid_mask]

    n = len(X)

    # Map activity IDs to registry label indices
    y = np.empty(n, dtype=np.int64)
    for pamap_id, registry_id in PAMAP2_LABEL_MAP.items():
        y[activity_ids == pamap_id] = registry_id

    node_id = np.zeros(n, dtype=np.int64)
    sensor_name = np.full(n, "imu", dtype="U16")

    # Subject-disjoint train/test split: subjects % 10 < 8 → train, >= 8 → test
    split_arr = np.empty(n, dtype="U10")
    split_arr[:] = "train"
    split_arr[subject_ids % 10 >= 8] = "test"

    return {
        "raw_X": X,
        "y": y,
        "timestamps": timestamps,
        "activity_ids": activity_ids,
        "heart_rate": heart_rate,
        "subject_id": subject_ids,
        "node_id": node_id,
        "sensor_name": sensor_name,
        "split": split_arr,
    }


def window_pamap2_data(
    raw_data: Dict[str, np.ndarray],
    window_sec: float = DEFAULT_WINDOW_SEC,
    stride_sec: float = DEFAULT_STRIDE_SEC,
) -> Dict[str, np.ndarray]:
    """Window continuous PAMAP2 data into fixed-size windows.

    Windowing uses a simple sliding window approach. For subject-disjoint splits,
    windows are created per-subject and the split assignment is preserved.

    Args:
        raw_data: Output of parse_pamap2_dat()
        window_sec: Window duration in seconds (default 5.12)
        stride_sec: Stride in seconds (default 2.56)

    Returns dict with windowed arrays conforming to the contract:
        X        : (N_windows, window_size, 27) float32
        y        : (N_windows,) int64
        subject_id: (N_windows,) int64
        node_id  : (N_windows,) int64
        sensor_name: (N_windows,) str
        timestamp: (N_windows,) int64  -- window start timestamp (ms)
        window_id: (N_windows,) int64
        split    : (N_windows,) str
    """
    window_size = int(window_sec * SAMPLE_RATE_HZ)   # 512 samples at 100Hz
    stride = int(stride_sec * SAMPLE_RATE_HZ)         # 256 samples

    X_raw = raw_data["raw_X"]
    y_raw = raw_data["y"]
    subject_ids = raw_data["subject_id"]
    timestamps = raw_data["timestamps"]
    splits = raw_data["split"]

    n = X_raw.shape[0]

    # Collect windows
    X_windows: List[np.ndarray] = []
    y_windows: List[np.ndarray] = []
    subj_windows: List[np.ndarray] = []
    ts_windows: List[np.ndarray] = []
    split_windows: List[np.ndarray] = []
    window_id_start = 0

    # Process each subject separately to avoid cross-subject windows
    unique_subjects = np.unique(subject_ids)
    for subj in unique_subjects:
        mask = subject_ids == subj
        X_subj = X_raw[mask]
        y_subj = y_raw[mask]
        ts_subj = timestamps[mask]
        split_subj = splits[mask]

        n_subj = len(X_subj)
        starts = list(range(0, n_subj - window_size + 1, stride))

        for start in starts:
            X_windows.append(X_subj[start:start + window_size])
            y_windows.append(y_subj[start])
            ts_windows.append(ts_subj[start])
            subj_windows.append(subj)
            split_windows.append(split_subj[start])

    if not X_windows:
        raise ValueError(
            f"Dataset too small for {window_sec}s window at {SAMPLE_RATE_HZ}Hz. "
            f"Need at least {window_size} samples per subject."
        )

    X = np.stack(X_windows, axis=0).astype(np.float32)
    y = np.array(y_windows, dtype=np.int64)
    ts_arr = np.array(ts_windows, dtype=np.float64)
    subj_arr = np.array(subj_windows, dtype=np.int64)
    split_arr = np.array(split_windows, dtype="U10")

    n_windows = len(X)
    window_ids = np.arange(n_windows, dtype=np.int64)

    # Convert timestamp to ms (original is seconds from start of recording)
    ts_ms = (ts_arr * 1000).astype(np.int64)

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


def parse_pamap2(
    root: Path,
    window_sec: float = DEFAULT_WINDOW_SEC,
    stride_sec: float = DEFAULT_STRIDE_SEC,
    filter_activities: bool = True,
) -> Dict[str, np.ndarray]:
    """Parse and window PAMAP2 data in one call.

    This is the main entry point. It calls parse_pamap2_dat() to load raw data,
    then window_pamap2_data() to create fixed-size windows.

    Returns a dict with windowed arrays conforming to the contract:
        X        : (N, W, 27) float32
        y        : (N,) int64
        subject_id: (N,) int64
        node_id  : (N,) int64
        sensor_name: (N,) str
        timestamp: (N,) int64
        window_id: (N,) int64
        split    : (N,) str
    """
    raw_data = parse_pamap2_dat(root, filter_activities=filter_activities)
    return window_pamap2_data(raw_data, window_sec=window_sec, stride_sec=stride_sec)
