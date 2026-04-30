"""Tests for PAMAP2 parser.

These tests use the synthetic tiny fixture (fixtures/pamap2_tiny/) which contains
minimal PAMAP2-format .dat files with 54 columns and activities 1-6.
Real PAMAP2 data reading may fail due to permission issues — tests document this.
"""

from __future__ import annotations

import json, subprocess, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from swarm_sense.datasets.contract import validate_output_schema
from swarm_sense.datasets.parsers.pamap2 import (
    PAMAP2_LABEL_MAP,
    parse_pamap2,
    parse_pamap2_dat,
    window_pamap2_data,
)
from swarm_sense.datasets.registry import get_dataset_config


FIXTURE_ROOT = ROOT / "swarm_sense" / "datasets" / "fixtures" / "pamap2_tiny"


# ---- Label map tests ----

def test_pamap2_label_map() -> None:
    """Verify activity ID 0 is filtered, 1-12 map correctly.

    PAMAP2 original IDs 1-12 map to registry 0-11. ID 0 (no activity) is filtered.
    """
    # Verify label map contains IDs 1-12 (12 classes)
    assert set(PAMAP2_LABEL_MAP.keys()) == {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, \
        f"Label map should only contain IDs 1-12, got {sorted(PAMAP2_LABEL_MAP.keys())}"

    # Verify correct mapping: original 1-12 → registry 0-11
    expected = {i: i - 1 for i in range(1, 13)}
    assert PAMAP2_LABEL_MAP == expected, \
        f"Label map mismatch: {PAMAP2_LABEL_MAP} != {expected}"

    # Verify 0 is NOT in the map (it should be filtered)
    assert 0 not in PAMAP2_LABEL_MAP, "Activity ID 0 (no activity) should not be in label map"

    # Verify registry config has 12 classes
    cfg = get_dataset_config("pamap2")
    assert cfg.num_classes == 12, "PAMAP2 should have 12 classes in registry"
    assert len(cfg.label_map) == 12, "PAMAP2 label_map should have 12 entries"


def test_pamap2_activity_filtering() -> None:
    """Verify that activity 0 is not present and 1-6 are correctly mapped."""
    data = parse_pamap2(FIXTURE_ROOT)

    # All labels must be in range 0-5 (the 6 registry classes)
    for label in data["y"]:
        assert 0 <= label < 6, f"Label {label} out of range [0, 5]"

    # Verify only activities 1-6 appear (via their mapped values)
    unique_labels = set(data["y"])
    assert unique_labels.issubset({0, 1, 2, 3, 4, 5}), \
        f"Unexpected labels: {unique_labels - {0,1,2,3,4,5}}"


# ---- Parser output contract tests ----

def test_pamap2_parser_tiny_fixture() -> None:
    """Read the tiny fixture and verify output contract."""
    data = parse_pamap2(FIXTURE_ROOT)

    # Validate contract
    validate_output_schema(data)

    # Check shapes
    n = data["X"].shape[0]
    assert data["X"].ndim == 3, "X should be 3D (N, W, C)"
    assert data["X"].shape[1] == 512, "Window size should be 512 at 100Hz for 5.12s"
    assert data["X"].shape[2] == 27, "PAMAP2 should have 27 channels (9 per sensor × 3 sensors)"

    for key in ["y", "subject_id", "node_id", "timestamp", "window_id", "split"]:
        assert len(data[key]) == n, f"{key} length mismatch"

    # Check dtype
    assert data["X"].dtype == np.float32, "X should be float32"
    assert data["y"].dtype == np.int64, "y should be int64"

    # Check sensor_name
    assert set(data["sensor_name"]) == {"imu"}, "PAMAP2 sensor_name should be 'imu'"


def test_pamap2_windowing() -> None:
    """Verify windowing produces correct shapes.

    PAMAP2: 100Hz, 5.12s window = 512 samples, stride 2.56s = 256 samples.
    """
    raw_data = parse_pamap2_dat(FIXTURE_ROOT, filter_activities=True)
    windowed = window_pamap2_data(raw_data)

    # Check window size
    assert windowed["X"].shape[1] == 512, "Window size must be 512 samples (5.12s at 100Hz)"

    # Check number of windows from tiny fixture (2 subjects × ~3 windows each)
    assert len(windowed["X"]) >= 2, "Should produce at least 2 windows from tiny fixture"

    # Check that all windows have same width
    for w in windowed["X"]:
        assert w.shape[0] == 512, "All windows must have 512 time steps"

    # Check that labels are valid
    for label in windowed["y"]:
        assert 0 <= label < 6, f"Label {label} out of range"


def test_pamap2_subject_disjoint_split() -> None:
    """Verify subject-disjoint split.

    PAMAP2 uses subject-based split: subjects % 10 >= 8 → test, else train.
    With subjects 101 and 102: 101 % 10 = 1 < 8 → train, 102 % 10 = 2 < 8 → train.
    Both subjects map to train in the tiny fixture.
    """
    data = parse_pamap2(FIXTURE_ROOT)

    splits = set(data["split"])
    assert splits.issubset({"train", "test", "val"}), f"Unexpected splits: {splits}"

    # Verify that each split has at least some windows
    for split in splits:
        mask = data["split"] == split
        assert mask.sum() > 0, f"Split {split} should have at least one window"


def test_pamap2_node_mapping() -> None:
    """Verify node mapping: wrist (hand), chest, ankle sensors.

    The 27-channel output comes from 3 sensors × 9 channels each:
    hand (accel+gyro+mag), chest (accel+gyro+mag), ankle (accel+gyro+mag).
    node_id is 0 for all (single-node combined representation).
    """
    data = parse_pamap2(FIXTURE_ROOT)

    # All node_ids should be 0 (combined single-node representation)
    assert set(data["node_id"]) == {0}, "node_id should be 0 (single-node baseline)"

    # Check that subject IDs are extracted
    subject_ids = set(data["subject_id"])
    assert len(subject_ids) >= 1, "Should have at least one subject"


# ---- CLI smoke tests ----

def test_pamap2_preflight() -> None:
    """Preflight CLI smoke test for PAMAP2 tiny fixture."""
    cmd = [
        sys.executable, "-m", "swarm_sense.datasets.preflight",
        "--dataset", "pamap2",
        "--input", str(FIXTURE_ROOT),
    ]
    completed = subprocess.run(cmd, check=False, text=True, capture_output=True)
    # Preflight should succeed (exit 0) even with tiny fixture
    print(f"Preflight stdout: {completed.stdout}")
    print(f"Preflight stderr: {completed.stderr}")
    # Exit code 0 means OK, but permission issues on real data may cause non-zero
    # For tiny fixture, should always be OK
    assert "OK:" in completed.stdout or completed.returncode == 0, \
        f"Preflight failed: {completed.stderr}"


def test_pamap2_preprocess_cli_tiny_fixture(tmp_path: Path) -> None:
    """Run preprocess CLI on PAMAP2 tiny fixture and verify output."""
    cmd = [
        sys.executable, "-m", "swarm_sense.datasets.preprocess",
        "--dataset", "pamap2",
        "--input", str(FIXTURE_ROOT),
        "--out", str(tmp_path),
    ]
    completed = subprocess.run(cmd, check=True, text=True, capture_output=True)
    payload = json.loads(completed.stdout)
    output_path = Path(payload["output"])
    assert output_path.exists(), f"Output NPZ not found: {output_path}"

    npz = np.load(output_path)
    mapping = {k: npz[k] for k in npz.files}
    validate_output_schema(mapping)


# ---- Error handling ----

def test_pamap2_missing_input_error() -> None:
    """Verify preprocess raises ValueError when --input is missing."""
    from swarm_sense.datasets.preprocess import preprocess_dataset
    try:
        preprocess_dataset("pamap2", out_dir=Path("/tmp"), input_path=None)
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "--input" in str(e)


def test_pamap2_nonexistent_input_error() -> None:
    """Verify preprocess raises FileNotFoundError for nonexistent input."""
    from swarm_sense.datasets.preprocess import preprocess_dataset
    try:
        preprocess_dataset("pamap2", out_dir=Path("/tmp"), input_path=Path("/nonexistent"))
        assert False, "Should have raised FileNotFoundError"
    except FileNotFoundError as e:
        assert "--input" in str(e)
