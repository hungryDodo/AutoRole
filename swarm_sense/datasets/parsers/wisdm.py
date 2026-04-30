"""Parser for WISDM dataset format.

WISDM raw format (per line):
  user_id,activity,timestamp,x_accel,y_accel,z_accel

Activity names: Walking, Jogging, Upstairs, Downstairs, Sitting, Standing
Registry label indices:
  0: walking   → Walking
  1: jogging   → Jogging
  2: upstairs  → Upstairs
  3: downstairs → Downstairs
  4: sitting   → Sitting
  5: standing  → Standing

This parser handles both real WISDM data (single CSV/TXT) and the tiny_fixture
format which is also a single CSV/TXT file with minimal rows.

Windowing: 20Hz, 10s window = 200 samples, 5s stride = 100 samples.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np

# WISDM uses string activity names; map to registry label indices
_WISDM_ACTIVITY_MAP = {
    "walking": 0,
    "jogging": 1,
    "upstairs": 2,
    "downstairs": 3,
    "sitting": 4,
    "standing": 5,
    # Case variants sometimes seen
    "Walking": 0,
    "Jogging": 1,
    "Upstairs": 2,
    "Downstairs": 3,
    "Sitting": 4,
    "Standing": 5,
}

_SAMPLE_RATE = 20.0  # Hz
_WINDOW_SEC = 10.0
_STRIDE_SEC = 5.0


def _sliding_windows(x: np.ndarray, y: np.ndarray, subject_id: np.ndarray,
                      window_size: int, stride: int) -> tuple:
    """Simple non-overlapping or overlapping sliding window."""
    n = x.shape[0]
    starts = list(range(0, n - window_size + 1, stride))
    if not starts:
        return np.array([]), np.array([]), np.array([])
    X_win = np.stack([x[s:s + window_size] for s in starts])
    y_win = np.array([y[s] for s in starts])
    subj_win = np.array([subject_id[s] for s in starts])
    return X_win, y_win, subj_win


def parse_wisdm(root: Path) -> Dict[str, np.ndarray]:
    """Parse WISDM format from a root directory.

    Expected: a single file named ``wisdm_tiny.txt`` (or ``wisdm.txt``) under ``root``.
    Format per line:
        user_id,activity,timestamp,x_accel,y_accel,z_accel

    Falls back to scanning all .txt/.csv files in ``root`` if no named file found.

    Windowing: 20Hz, 10s window (200 samples), 5s stride (100 samples).

    Returns a dict with fields conforming to the windowed contract:
        X        : (N, 200, 3) float32  -- x,y,z accelerometer
        y        : (N,) int64            -- label 0-5
        subject_id: (N,) int64
        node_id  : (N,) int64            -- zeros (single-node baseline)
        sensor_name: (N,) str           -- "accel"
        timestamp: (N,) int64             -- window start timestamp (ms)
        window_id: (N,) int64
        split    : (N,) str              -- "train" or "test" (subject_disjoint via 80/20 split)
    """
    candidates = list(root.glob("*.txt")) + list(root.glob("*.csv"))
    if not candidates:
        raise FileNotFoundError(
            f"No .txt or .csv file found in {root}. "
            "Expected a wisdm_tiny.txt or wisdm.txt file. "
            "Use --input pointing to a WISDM fixture directory or manually downloaded WISDM data."
        )
    data_path = candidates[0]

    # Load raw WISDM CSV
    user_ids, activity_names, timestamps_raw = [], [], []
    x_arr, y_arr, z_arr = [], [], []

    skipped_bad = 0
    with data_path.open("r", encoding="utf-8") as f:
        for line_num, raw_line in enumerate(f, 1):
            line = raw_line.strip()
            # Skip blank lines, comment lines, and header lines
            if not line or line.startswith("#") or line.startswith("user_id"):
                continue
            # Remove trailing semicolons and whitespace
            line = line.rstrip(";").strip()
            parts = line.split(",")
            if len(parts) < 6:
                skipped_bad += 1
                continue
            # Validate numeric fields before appending
            try:
                user_ids.append(int(parts[0]))
                activity_names.append(parts[1].strip().lower())
                timestamps_raw.append(int(parts[2]))
                x_arr.append(float(parts[3]))
                y_arr.append(float(parts[4]))
                z_arr.append(float(parts[5]))
            except (ValueError, IndexError) as e:
                skipped_bad += 1
                continue
    if skipped_bad > 0:
        import sys
        print(f"Warning: skipped {skipped_bad} malformed lines in {data_path}", file=sys.stderr)

    user_ids = np.array(user_ids, dtype=np.int64)
    x_arr = np.stack([x_arr, y_arr, z_arr], axis=-1).astype(np.float32)  # (N, 3)

    # Map activity names to label indices
    label_idx = []
    for name in activity_names:
        if name not in _WISDM_ACTIVITY_MAP:
            raise ValueError(f"Unknown WISDM activity: {name!r}")
        label_idx.append(_WISDM_ACTIVITY_MAP[name])
    y_raw = np.array(label_idx, dtype=np.int64)

    # Sliding window
    window_size = int(_WINDOW_SEC * _SAMPLE_RATE)   # 200
    stride = int(_STRIDE_SEC * _SAMPLE_RATE)        # 100

    X_win, y_win, subj_win = _sliding_windows(x_arr, y_raw, user_ids, window_size, stride)

    if len(X_win) == 0:
        raise ValueError(f"Dataset too small for {_WINDOW_SEC}s window at {_SAMPLE_RATE}Hz in {data_path}")

    n = len(X_win)
    window_id_arr = np.arange(n, dtype=np.int64)
    node_id = np.zeros(n, dtype=np.int64)
    sensor_name = np.full(n, "accel", dtype="U16")
    timestamp = (np.arange(n) * stride * int(1000 / _SAMPLE_RATE)).astype(np.int64)

    # Subject-disjoint train/test split: use subject mod 10
    # Subjects % 10 < 8 → train, >= 8 → test (approximately 80/20)
    split_arr = np.empty(n, dtype="U10")
    split_arr[:] = "train"
    split_arr[subj_win % 10 >= 8] = "test"

    return {
        "X": X_win,
        "y": y_win,
        "subject_id": subj_win,
        "node_id": node_id,
        "sensor_name": sensor_name,
        "timestamp": timestamp,
        "window_id": window_id_arr,
        "split": split_arr,
    }
