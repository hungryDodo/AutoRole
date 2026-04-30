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
from swarm_sense.datasets.download import plan_download
from swarm_sense.datasets.preprocess import preprocess_dataset
from swarm_sense.datasets.registry import list_datasets


def test_registry_contains_phase1_datasets() -> None:
    datasets = list_datasets()
    assert "synthetic" in datasets
    assert "uci_har" in datasets
    assert "wisdm" in datasets
    assert "pamap2" in datasets


def test_download_dry_run_plan(tmp_path: Path) -> None:
    result = plan_download(dataset_id="uci_har", out_dir=tmp_path, dry_run=True)
    assert result["dataset"] == "uci_har"
    assert result["download_mode"] == "dry_run"
    assert (tmp_path / "uci_har_download_plan.json").exists()


def test_preprocess_synthetic_output_schema(tmp_path: Path) -> None:
    output = preprocess_dataset(dataset_id="synthetic", out_dir=tmp_path, seed=7, synthetic_only=True)
    assert output.exists()

    data = np.load(output)
    mapping = {k: data[k] for k in data.files}
    validate_output_schema(mapping)

    assert mapping["X"].ndim == 3
    assert mapping["y"].ndim == 1
    assert mapping["X"].shape[0] == mapping["y"].shape[0]


def test_preprocess_cli_smoke(tmp_path: Path) -> None:
    cmd = [
        sys.executable,
        "-m",
        "swarm_sense.datasets.preprocess",
        "--dataset",
        "synthetic",
        "--out",
        str(tmp_path),
    ]
    completed = subprocess.run(cmd, check=True, text=True, capture_output=True)
    payload = json.loads(completed.stdout)
    output_path = Path(payload["output"])
    assert output_path.exists()
