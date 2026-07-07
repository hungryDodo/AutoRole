from pathlib import Path

import pytest

from autorole.data.intel import load_intel_dataset
from autorole.data.types import save_sensor_graph
from autorole.train.smoke import train_smoke
from autorole.utils.config import load_config


def test_train_smoke_real_intel_subset(tmp_path):
    root = Path("/home/appuser/projects/datasets/intel_lab_data")
    if not root.exists():
        pytest.skip("Intel Lab data not available")
    data = load_intel_dataset(root.parent, max_rows=2000, max_steps=8, max_nodes=4)
    processed = tmp_path / "intel"
    save_sensor_graph(data, processed)
    cfg = load_config("configs/experiments/intel_masked_reconstruction.yaml")
    rows = train_smoke("student", cfg, str(processed), str(tmp_path / "smoke_run"), max_batches=1)
    assert len(rows) == 1
    assert (tmp_path / "smoke_run" / "student.pt").exists()
    assert (tmp_path / "smoke_run" / "run_manifest.json").exists()


def test_train_smoke_rejects_official_output_path(tmp_path):
    cfg = load_config("configs/experiments/intel_masked_reconstruction.yaml")
    with pytest.raises(ValueError, match="smoke run output"):
        train_smoke("student", cfg, str(tmp_path / "missing_processed"), str(tmp_path / "official_run"), max_batches=1)
