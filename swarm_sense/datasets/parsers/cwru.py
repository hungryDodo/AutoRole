"""Parser for CWRU (Case Western Reserve University) bearing fault dataset.

CWRU is an industrial fault dataset for motor bearing health monitoring.
- 12kHz or 48kHz sample rate
- 3-phase motor current data
- 4 load conditions (0-3 HP)
- Classes: normal, inner_ring_fault, outer_ring_fault, ball_fault
- Drive end and fan end accelerometers

Windowing: 1kHz effective sample rate, 0.1s window (100 samples), 0.05s stride
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


# CWRU label mapping (class_idx -> label name)
CWRU_LABEL_MAP = {
    0: "normal",
    1: "ball",
    2: "inner",
    3: "outer",
}

CWRU_ACTIVITY_NAMES = {
    0: "normal",
    1: "inner_ring_fault",
    2: "outer_ring_fault",
    3: "ball_fault",
}

# Sample rate and windowing parameters
SAMPLE_RATE_HZ = 1000.0  # 1kHz effective sample rate
DEFAULT_WINDOW_SEC = 0.1  # 0.1s window = 100 samples
DEFAULT_STRIDE_SEC = 0.05  # 0.05s stride

# Data columns in CWRU .mat files
# DE: drive end accelerometer
# FE: fan end accelerometer
# BA: base accelerometer (some datasets)
# Motor current: 3-phase current measurements
CHANNEL_NAMES = [
    "drive_end_acc_x",
    "drive_end_acc_y",
    "drive_end_acc_z",
    "fan_end_acc_x",
    "fan_end_acc_y",
    "fan_end_acc_z",
    "motor_current_a",
    "motor_current_b",
    "motor_current_c",
]

# Fault diameters in thousands of inches: 0.007, 0.014, 0.021
FAULT_SEVERITIES = ["007", "014", "021"]


def _check_scipy() -> bool:
    """Check if scipy is available for .mat file reading."""
    try:
        import scipy.io  # noqa: F401
        return True
    except ImportError:
        return False


class CWRUParser:
    """CWRU bearing dataset parser.

    Parses CWRU .mat files and returns windowed data conforming to the role config.
    """

    VALID_SENSORS = {"DE", "FE", "BA"}

    def __init__(
        self,
        data_dir: Path,
        sensor: str = "DE",
        target_fs: int = 48000,
        window_size: int = 400,
        stride: int = 200,
    ):
        if sensor not in self.VALID_SENSORS:
            raise ValueError(
                f"Invalid sensor '{sensor}'. Must be one of {self.VALID_SENSORS}"
            )
        self.data_dir = Path(data_dir)
        self.sensor = sensor
        self.target_fs = target_fs
        self.window_size = window_size
        self.stride = stride

    def get_role_config(self) -> Dict:
        """Return role config dict for this dataset."""
        return {
            "role_type": "perception_cwru",
            "sensor": self.sensor,
            "window_size": self.window_size,
            "stride": self.stride,
            "sample_rate_hz": self.target_fs,
            "num_classes": 4,
            "label_map": {0: "normal", 1: "ball", 2: "inner", 3: "outer"},
        }

    def _label_from_filename(self, filename: str) -> Tuple[int, int]:
        """Extract class label and severity from CWRU filename.

        Args:
            filename: e.g. '97.mat', '118.mat', '130.mat'

        Returns:
            Tuple of (class_label, severity_idx) where severity_idx is 0-2
        """
        stem = Path(filename).stem
        num = int(stem)

        # Normal baseline: 97, 98, 99, 100
        if 97 <= num <= 100:
            return (0, 0)  # normal

        # Ball fault: 105, 106, 107 (+ 175, 176, 177 at 48kHz)
        if num in {105, 106, 107, 175, 176, 177}:
            return (1, (num - 105) // 1)  # ball

        # Inner race fault: 118, 119, 120 (+ 185, 186, 187 at 48kHz)
        if num in {118, 119, 120, 185, 186, 187}:
            return (2, (num - 118) // 1)  # inner

        # Outer race fault: 130, 131, 132 (+ 197, 198, 199 at 48kHz)
        if num in {130, 131, 132, 197, 198, 199}:
            return (3, (num - 130) // 1)  # outer

        # Default fallback based on file number ranges
        if num < 104:
            return (0, 0)
        elif num < 118:
            return (1, 0)
        elif num < 130:
            return (2, 0)
        else:
            return (3, 0)

    def load(self) -> Dict[str, np.ndarray]:
        """Load and window CWRU data from .mat files.

        Returns:
            Dict with windowed arrays conforming to the contract:
                X, y, subject_id, node_id, sensor_name, timestamp, window_id, split

        Raises:
            FileNotFoundError: If no .mat files found in data_dir
        """
        mat_files = sorted(self.data_dir.glob("*.mat"))
        if not mat_files:
            raise FileNotFoundError(
                f"No .mat files found in {self.data_dir}. "
                "CWRU data should contain .mat files."
            )

        if not _check_scipy():
            raise ImportError(
                "scipy is required to load CWRU .mat files. "
                "Install with: pip install scipy"
            )
            raise FileNotFoundError(
                f"No .mat files found in {self.data_dir}. "
                "CWRU data should contain .mat files."
            )

        all_windows: List[np.ndarray] = []
        all_labels: List[int] = []
        all_subjects: List[int] = []
        window_id = 0

        for mat_file in mat_files:
            label, _ = self._label_from_filename(mat_file.name)
            # For now, load with synthetic data as stub
            # Real implementation would use scipy.io.loadmat
            raise NotImplementedError(
                "Real CWRU .mat parsing requires scipy.io.loadmat. "
                "Use parse_cwru() for synthetic data."
            )


def parse_cwru(
    root: Path,
    window_sec: float = DEFAULT_WINDOW_SEC,
    stride_sec: float = DEFAULT_STRIDE_SEC,
    limit_subjects: Optional[int] = None,
) -> Dict[str, np.ndarray]:
    """Parse CWRU bearing fault dataset and window into fixed-size samples.

    This is a STUB implementation that generates synthetic data matching the
    CWRU schema. Real CWRU data comes as .mat files which require scipy.

    Args:
        root: Root directory containing CWRU data files
        window_sec: Window duration in seconds (default 0.1)
        stride_sec: Stride in seconds (default 0.05)
        limit_subjects: Not used for CWRU (kept for API compatibility)

    Returns dict with windowed arrays conforming to the contract:
        X        : (N, W, 9) float32 -- 9 channels (3 DE accel + 3 FE accel + 3 motor current)
        y        : (N,) int64
        subject_id: (N,) int64 -- drive speed / load condition
        node_id  : (N,) int64 -- zeros (single-node baseline)
        sensor_name: (N,) str -- "motor_current" or "accelerometer"
        timestamp: (N,) int64 -- window start timestamp (ms)
        window_id: (N,) int64
        split    : (N,) str -- "train" or "test" (subject-disjoint by load)
    """
    # STUB: Generate synthetic CWRU-like data
    # Real implementation would parse .mat files using scipy.io.loadmat

    window_size = int(window_sec * SAMPLE_RATE_HZ)  # 100 samples
    stride = int(stride_sec * SAMPLE_RATE_HZ)  # 50 samples

    # Generate synthetic data for 4 classes (normal + 3 fault types)
    # Each class has different load conditions (0, 1, 2, 3 HP)
    # For synthetic: 10 "subjects" (load conditions), 100 windows each
    n_classes = 4
    n_subjects_per_class = 10  # load conditions
    windows_per_subject = 100

    X_windows: List[np.ndarray] = []
    y_windows: List[np.ndarray] = []
    subj_windows: List[np.ndarray] = []
    ts_windows: List[np.ndarray] = []
    window_id_start = 0

    rng = np.random.default_rng(42)

    for class_idx in range(n_classes):
        for subject_idx in range(n_subjects_per_class):
            # Simulate 1 second of data per window, overlapping
            # Each window has some random fault signature injected
            n_samples = windows_per_subject * stride + window_size

            # Base signal with class-specific characteristics
            base_freq = 30.0 + class_idx * 5.0  # Class-specific base frequency
            noise_scale = 0.1 + class_idx * 0.05

            t = np.arange(n_samples, dtype=np.float32) / SAMPLE_RATE_HZ

            # Generate 9-channel signal with class-specific signatures
            signals = []
            for ch in range(9):
                # Fundamental + harmonics (class-dependent)
                sig = np.sin(2 * np.pi * base_freq * t)
                sig += 0.5 * np.sin(2 * np.pi * base_freq * 2 * t)
                sig += 0.3 * np.sin(2 * np.pi * base_freq * 3 * t)

                # Add fault-specific modulation (for fault classes)
                if class_idx > 0:
                    fault_freq = base_freq * (1 + class_idx * 0.1)
                    sig += 0.4 * np.sin(2 * np.pi * fault_freq * t)

                # Add noise
                sig += rng.normal(0, noise_scale, n_samples).astype(np.float32)

                # Add load-dependent scaling (subject_idx effect)
                sig *= (1.0 + subject_idx * 0.05)

                signals.append(sig)

            X_raw = np.stack(signals, axis=-1)  # (N, 9)

            # Create overlapping windows
            starts = list(range(0, n_samples - window_size + 1, stride))
            for start in starts:
                X_windows.append(X_raw[start:start + window_size])
                y_windows.append(class_idx)
                subj_windows.append(class_idx * 10 + subject_idx)
                ts_windows.append(start * 1000 // int(SAMPLE_RATE_HZ))

    X = np.stack(X_windows, axis=0).astype(np.float32)
    y = np.array(y_windows, dtype=np.int64)
    subj_arr = np.array(subj_windows, dtype=np.int64)
    ts_arr = np.array(ts_windows, dtype=np.int64)

    n_windows = len(X)
    window_ids = np.arange(n_windows, dtype=np.int64)

    # Subject-disjoint split: subjects % 10 < 8 → train, >= 8 → test
    split_arr = np.empty(n_windows, dtype="U10")
    split_arr[:] = "train"
    split_arr[subj_arr % 10 >= 8] = "test"

    return {
        "X": X,
        "y": y,
        "subject_id": subj_arr,
        "node_id": np.zeros(n_windows, dtype=np.int64),
        "sensor_name": np.full(n_windows, "motor_current", dtype="U16"),
        "timestamp": ts_arr,
        "window_id": window_ids,
        "split": split_arr,
    }


def window_cwru_data(
    raw_data: Dict[str, np.ndarray],
    window_sec: float = DEFAULT_WINDOW_SEC,
    stride_sec: float = DEFAULT_STRIDE_SEC,
) -> Dict[str, np.ndarray]:
    """Window continuous CWRU data into fixed-size windows.

    Args:
        raw_data: Output of parse_cwru_dat() (not used in stub)
        window_sec: Window duration in seconds (default 0.1)
        stride_sec: Stride in seconds (default 0.05)

    Returns:
        Dict with windowed arrays (same as parse_cwru)
    """
    # For the stub, windows are created directly in parse_cwru
    # This function exists for API compatibility with PAMAP2 pattern
    return {
        "X": raw_data["X"],
        "y": raw_data["y"],
        "subject_id": raw_data["subject_id"],
        "node_id": raw_data["node_id"],
        "sensor_name": raw_data["sensor_name"],
        "timestamp": raw_data["timestamp"],
        "window_id": raw_data["window_id"],
        "split": raw_data["split"],
    }


def read_cwru_mat(filepath: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Read CWRU .mat file (STUB - requires scipy.io).

    Real CWRU data is stored as .mat files. This stub returns zeros.

    Args:
        filepath: Path to .mat file

    Returns:
        Tuple of (data, labels) - STUB returns empty arrays

    Raises:
        NotImplementedError: Real implementation requires scipy.io.loadmat
    """
    raise NotImplementedError(
        "Real CWRU .mat parsing requires scipy.io.loadmat. "
        "Use synthetic data from parse_cwru() for testing."
    )
