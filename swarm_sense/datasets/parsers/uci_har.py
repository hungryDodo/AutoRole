"""Parser for UCI HAR dataset format.

UCI HAR directory layout (per split = train/test):
  <split>/
    Inertial Signals/
      body_acc_x_<split>.txt   -- 128 cols, 50Hz, shape (N_windows, 128)
      body_acc_y_<split>.txt
      body_acc_z_<split>.txt
      body_gyro_x_<split>.txt
      body_gyro_y_<split>.txt
      body_gyro_z_<split>.txt
    y_<split>.txt              -- one label 1-6 per window
    subject_id_<split>.txt      -- one subject id per window

Label mapping (UCI original 1-6 → registry 0-5):
  1 WALKING → 0
  2 WALKING_UPSTAIRS → 1
  3 WALKING_DOWNSTAIRS → 2
  4 SITTING → 3
  5 STANDING → 4
  6 LAYING → 5

This parser handles both real UCI HAR data and the tiny_fixture format
which uses the same file layout with minimal rows.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


def _read_inertial_signals(base: Path, split: str) -> np.ndarray:
    """Read all 9 inertial signal files and stack into (N, 128, 9).

    UCI HAR Inertial Signals order (9 channels):
      0-2: total_acc_x/y/z
      3-5: body_acc_x/y/z
      6-8: body_gyro_x/y/z
    """
    components = ["x", "y", "z"]
    signals = []
    for sensor in ["total_acc", "body_acc", "body_gyro"]:
        for comp in components:
            fname = base / f"{sensor}_{comp}_{split}.txt"
            signals.append(np.loadtxt(fname))
    return np.stack(signals, axis=-1)  # (N, 128, 9)


def _read_labels(base: Path, split: str) -> np.ndarray:
    path = base / f"y_{split}.txt"
    labels = np.loadtxt(path, dtype=int).ravel()
    # Convert 1-6 → 0-5
    return (labels - 1).astype(np.int64)


def _read_subjects(base: Path, split: str) -> np.ndarray:
    # Try both naming conventions: subject_id_<split>.txt (fixture) and subject_<split>.txt (real UCI HAR)
    candidates = [
        base / f"subject_id_{split}.txt",
        base / f"subject_{split}.txt",
    ]
    for path in candidates:
        if path.exists():
            return np.loadtxt(path, dtype=int).ravel().astype(np.int64)
    raise FileNotFoundError(
        f"Subject file not found for split '{split}'. "
        f"Checked: {[str(p) for p in candidates]}"
    )


def parse_uci_har(root: Path) -> Dict[str, np.ndarray]:
    """Parse UCI HAR format from a root directory.

    Auto-detects common directory layouts:
      - train/Inertial Signals/ + test/Inertial Signals/ (standard)
      - UCI HAR Dataset/train/... (common when extracted from zip)

    Expected layout under ``root``:
        train/
            Inertial Signals/  (9 files: body_acc_{x,y,z}_{train,test}.txt, body_gyro_{x,y,z}_{train,test}.txt)
            y_train.txt
            subject_id_train.txt
        test/
            Inertial Signals/  (same 9 files, test variant)
            y_test.txt
            subject_id_test.txt

    Returns a dict with fields conforming to the windowed contract:
        X        : (N, 128, 9) float32  -- accel+gyro
        y        : (N,) int64            -- label 0-5
        subject_id: (N,) int64
        node_id  : (N,) int64            -- zeros (single-node baseline)
        sensor_name: (N,) str            -- "imu"
        timestamp: (N,) int64           -- window index × 1280 ms (stride at 50Hz)
        window_id: (N,) int64
        split    : (N,) str               -- "train" or "test"
    """
    # Try standard layout first, then auto-detect common variations
    train_base = root / "train" / "Inertial Signals"
    test_base = root / "test" / "Inertial Signals"

    if not (train_base.exists() and test_base.exists()):
        # Try "UCI HAR Dataset" prefix (common zip extraction artifact)
        subdirs = list(root.glob("*"))
        for sub in subdirs:
            if sub.is_dir() and sub.name.lower() in (
                "uci har dataset", "uci_har_dataset", "ucihar",
            ):
                train_candidate = sub / "train" / "Inertial Signals"
                test_candidate = sub / "test" / "Inertial Signals"
                if train_candidate.exists() and test_candidate.exists():
                    root = sub
                    train_base = train_candidate
                    test_base = test_candidate
                    break

    if not train_base.exists() and not test_base.exists():
        raise FileNotFoundError(
            f"UCI HAR format not found at {root}. "
            "Expected train/Inertial Signals/ and test/Inertial Signals/ subdirs. "
            "If extracted from zip, ensure the 'UCI HAR Dataset/' subdirectory is not nested. "
            "Use --input pointing to a UCI HAR fixture directory or manually downloaded UCI HAR data."
        )

    parts: List[Tuple[str, Path, Path]] = [
        ("train", train_base, root / "train"),
        ("test", test_base, root / "test"),
    ]

    X_list, y_list, subj_list, split_list = [], [], [], []
    window_id = 0
    sample_rate = 50.0
    window_size = 128

    for split_name, sig_base, split_base in parts:
        if not sig_base.exists():
            continue
        X = _read_inertial_signals(sig_base, split_name).astype(np.float32)
        y = _read_labels(split_base, split_name)
        subj = _read_subjects(split_base, split_name)
        n = X.shape[0]
        X_list.append(X)
        y_list.append(y)
        subj_list.append(subj)
        split_list.append(np.full(n, split_name, dtype="U10"))

        timestamps = (np.arange(n) * int(round(window_size / sample_rate * 1000))).astype(np.int64)
        window_ids = np.arange(window_id, window_id + n, dtype=np.int64)
        window_id += n

    X = np.concatenate(X_list, axis=0)
    y = np.concatenate(y_list, axis=0)
    subject_id = np.concatenate(subj_list, axis=0)
    split_arr = np.concatenate(split_list, axis=0)
    n = X.shape[0]

    node_id = np.zeros(n, dtype=np.int64)
    sensor_name = np.full(n, "imu", dtype="U16")
    timestamp = (np.arange(n) * int(round(window_size / sample_rate * 1000)) * 4).astype(np.int64)
    window_id_arr = np.arange(n, dtype=np.int64)

    return {
        "X": X,
        "y": y,
        "subject_id": subject_id,
        "node_id": node_id,
        "sensor_name": sensor_name,
        "timestamp": timestamp,
        "window_id": window_id_arr,
        "split": split_arr,
    }
