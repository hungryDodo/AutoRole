"""Tests for preprocess sample limit flags (Phase 2.2)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from swarm_sense.datasets.contract import validate_output_schema
from swarm_sense.datasets.preprocess import preprocess_dataset

FIXTURE_ROOT = ROOT / "swarm_sense" / "datasets" / "fixtures"
UCI_HAR_FIXTURE = FIXTURE_ROOT / "uci_har_tiny"


def test_limit_train_samples(tmp_path: Path) -> None:
    out = tmp_path / "uci_limited"
    out.mkdir()
    result = preprocess_dataset(
        "uci_har",
        out_dir=out,
        input_path=UCI_HAR_FIXTURE,
        limit_train=1,
        limit_test=1,
    )
    npz = np.load(result)
    assert npz["X"].shape[0] <= 3  # 1 train + val + 1 test
    meta = json.loads((out / "uci_har_metadata.json").read_text())
    assert meta["sample_limits"]["limit_train"] == 1
    assert meta["sample_limits"]["limit_test"] == 1


def test_limit_total_samples(tmp_path: Path) -> None:
    out = tmp_path / "uci_total_limit"
    out.mkdir()
    result = preprocess_dataset(
        "uci_har",
        out_dir=out,
        input_path=UCI_HAR_FIXTURE,
        limit_total=2,
    )
    npz = np.load(result)
    assert npz["X"].shape[0] == 2
    meta = json.loads((out / "uci_har_metadata.json").read_text())
    assert meta["sample_limits"]["limit_total"] == 2


def test_limit_backward_compat_synthetic(tmp_path: Path) -> None:
    # Synthetic path should not be affected by limit params
    out = tmp_path / "syn"
    out.mkdir()
    result = preprocess_dataset(
        "synthetic",
        out_dir=out,
        limit_train=5,  # should be ignored for synthetic
        limit_test=5,
    )
    npz = np.load(result)
    # Synthetic still produces 96 samples (not affected)
    assert npz["X"].shape[0] == 96
    meta = json.loads((out / "synthetic_metadata.json").read_text())
    # For synthetic, limits are recorded but not applied (synthetic generates fresh data)
    assert meta["sample_limits"]["limit_train"] == 5


def test_limit_cli_uci_har(tmp_path: Path) -> None:
    cmd = [
        sys.executable, "-m", "swarm_sense.datasets.preprocess",
        "--dataset", "uci_har",
        "--input", str(UCI_HAR_FIXTURE),
        "--out", str(tmp_path / "uci_cli"),
        "--limit-train", "1",
        "--limit-test", "1",
    ]
    completed = subprocess.run(cmd, check=True, text=True, capture_output=True)
    payload = json.loads(completed.stdout)
    npz_path = Path(payload["output"])
    assert npz_path.exists()
    npz = np.load(npz_path)
    meta = json.loads((npz_path.parent / "uci_har_metadata.json").read_text())
    assert meta["sample_limits"]["limit_train"] == 1


def test_limit_cli_total(tmp_path: Path) -> None:
    cmd = [
        sys.executable, "-m", "swarm_sense.datasets.preprocess",
        "--dataset", "uci_har",
        "--input", str(UCI_HAR_FIXTURE),
        "--out", str(tmp_path / "uci_cli_total"),
        "--limit-samples", "2",
    ]
    completed = subprocess.run(cmd, check=True, text=True, capture_output=True)
    payload = json.loads(completed.stdout)
    npz_path = Path(payload["output"])
    npz = np.load(npz_path)
    assert npz["X"].shape[0] == 2
    meta = json.loads((npz_path.parent / "uci_har_metadata.json").read_text())
    assert meta["sample_limits"]["limit_total"] == 2


def test_no_limit_all_samples_present(tmp_path: Path) -> None:
    # Without limits, all fixture samples should be present
    out = tmp_path / "uci_full"
    out.mkdir()
    result = preprocess_dataset(
        "uci_har",
        out_dir=out,
        input_path=UCI_HAR_FIXTURE,
    )
    npz = np.load(result)
    # Fixture has 3 windows (2 train, 1 test based on fixture content)
    assert npz["X"].shape[0] >= 3
    meta = json.loads((out / "uci_har_metadata.json").read_text())
    assert meta["sample_limits"]["limit_train"] is None
    assert meta["sample_limits"]["limit_test"] is None
    assert meta["sample_limits"]["limit_total"] is None


def test_contract_fields_preserved_with_limit(tmp_path: Path) -> None:
    out = tmp_path / "uci_contract"
    out.mkdir()
    result = preprocess_dataset(
        "uci_har",
        out_dir=out,
        input_path=UCI_HAR_FIXTURE,
        limit_train=1,
        limit_test=1,
    )
    npz = np.load(result)
    mapping = {k: npz[k] for k in npz.files}
    validate_output_schema(mapping)
