from __future__ import annotations

import json, subprocess, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from swarm_sense.datasets.contract import validate_output_schema
from swarm_sense.datasets.parsers import parse_uci_har, parse_wisdm
from swarm_sense.datasets.registry import get_dataset_config


FIXTURE_ROOT = ROOT / "swarm_sense" / "datasets" / "fixtures"
UCI_HAR_FIXTURE = FIXTURE_ROOT / "uci_har_tiny"
WISDM_FIXTURE = FIXTURE_ROOT / "wisdm_tiny"


# ---- UCI HAR ----

def test_uci_har_parse_produces_contract_fields(tmp_path: Path) -> None:
    data = parse_uci_har(UCI_HAR_FIXTURE)
    validate_output_schema(data)

    required_lengths = {"X": 3, "y": 1, "subject_id": 1, "node_id": 1,
                        "sensor_name": 1, "timestamp": 1, "window_id": 1, "split": 1}
    n = data["X"].shape[0]
    for key, ndim in required_lengths.items():
        assert data[key].ndim == ndim, f"{key} should be {ndim}D"
        assert len(data[key]) == n, f"{key} length mismatch"

    assert data["X"].shape[-1] == 9, "UCI HAR should have 9 channels (accel+gyro xyz)"
    assert data["split"].dtype == np.dtype("U10")


def test_uci_har_labels_in_valid_range() -> None:
    data = parse_uci_har(UCI_HAR_FIXTURE)
    cfg = get_dataset_config("uci_har")
    for label in data["y"]:
        assert 0 <= label < cfg.num_classes, f"label {label} out of range"


def test_uci_har_subject_disjoint_splits() -> None:
    data = parse_uci_har(UCI_HAR_FIXTURE)
    splits = set(data["split"])
    assert splits.issubset({"train", "test", "val"}), f"Unexpected splits: {splits}"
    # Each split should have at least one window
    for split in splits:
        mask = data["split"] == split
        assert mask.sum() > 0, f"Split {split} is empty"


def test_uci_har_preprocess_cli_tiny_fixture(tmp_path: Path) -> None:
    cmd = [
        sys.executable, "-m", "swarm_sense.datasets.preprocess",
        "--dataset", "uci_har",
        "--input", str(UCI_HAR_FIXTURE),
        "--out", str(tmp_path),
    ]
    completed = subprocess.run(cmd, check=True, text=True, capture_output=True)
    payload = json.loads(completed.stdout)
    output_path = Path(payload["output"])
    assert output_path.exists(), f"Output NPZ not found: {output_path}"

    npz = np.load(output_path)
    mapping = {k: npz[k] for k in npz.files}
    validate_output_schema(mapping)


# ---- WISDM ----

def test_wisdm_parse_produces_contract_fields() -> None:
    data = parse_wisdm(WISDM_FIXTURE)
    validate_output_schema(data)

    n = data["X"].shape[0]
    for key in ["y", "subject_id", "node_id", "timestamp", "window_id", "split"]:
        assert len(data[key]) == n, f"{key} length mismatch"

    assert data["X"].shape[-1] == 3, "WISDM should have 3 channels (x,y,z accel)"
    assert data["sensor_name"][0] == "accel", "WISDM sensor should be accel"


def test_wisdm_labels_in_valid_range() -> None:
    data = parse_wisdm(WISDM_FIXTURE)
    cfg = get_dataset_config("wisdm")
    for label in data["y"]:
        assert 0 <= label < cfg.num_classes, f"label {label} out of range"


def test_wisdm_subject_disjoint_splits() -> None:
    data = parse_wisdm(WISDM_FIXTURE)
    splits = set(data["split"])
    assert splits.issubset({"train", "test", "val"}), f"Unexpected splits: {splits}"


def test_wisdm_preprocess_cli_tiny_fixture(tmp_path: Path) -> None:
    cmd = [
        sys.executable, "-m", "swarm_sense.datasets.preprocess",
        "--dataset", "wisdm",
        "--input", str(WISDM_FIXTURE),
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

def test_uci_har_missing_input_error() -> None:
    from swarm_sense.datasets.preprocess import preprocess_dataset
    try:
        preprocess_dataset("uci_har", out_dir=Path("/tmp"), input_path=None)
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "--input" in str(e)


def test_uci_har_nonexistent_input_error() -> None:
    from swarm_sense.datasets.preprocess import preprocess_dataset
    try:
        preprocess_dataset("uci_har", out_dir=Path("/tmp"), input_path=Path("/nonexistent"))
        assert False, "Should have raised FileNotFoundError"
    except FileNotFoundError as e:
        assert "--input" in str(e)
