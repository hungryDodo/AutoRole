from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

from autorole.data.beijing_pm25_loss_replication import load_loss_replication_config


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/beijing_pm25_loss_replication.yaml"


def test_loss_replication_config_freezes_selected_mechanism_and_closed_reserve() -> None:
    config = load_loss_replication_config(CONFIG)
    json.dumps(config, allow_nan=False)
    assert config["matrix"]["selected_candidate"] == "shared_r25_naive_silence"
    assert config["loss"]["max_retries"] == 1
    assert len(config["loss"]["transport_seeds"]) == 8
    assert config["matrix"]["expected_rows"] == 32
    assert config["limits"]["no_reselection_or_tuning_on_consumed_audit"] is True
    assert config["source"]["reserved_evaluation_opened"] is False


@pytest.mark.parametrize(
    "section,field",
    [
        ("selection_parent", "sha256"),
        ("loss", "max_retries"),
        ("loss", "transport_seeds"),
        ("matrix", "selected_candidate"),
        ("source", "reserved_evaluation_opened"),
    ],
)
def test_loss_replication_config_rejects_reselection(
    tmp_path: Path, section: str, field: str,
) -> None:
    value = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    current = value[section][field]
    if isinstance(current, bool):
        value[section][field] = not current
    elif isinstance(current, list):
        value[section][field] = current[:-1]
    elif isinstance(current, int):
        value[section][field] = current - 1
    else:
        value[section][field] = f"changed-{current}"
    path = tmp_path / "changed.yaml"
    path.write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")
    with pytest.raises(ValueError, match="boundary"):
        load_loss_replication_config(path)


def test_loss_replication_runner_dry_run_is_source_and_write_free() -> None:
    output = ROOT / "outputs/p1r_beijing/beijing_pm25_loss_replication_v1.json"
    before = output.read_bytes() if output.exists() else None
    completed = subprocess.run(
        [sys.executable, "scripts/data/run_beijing_pm25_loss_replication.py"],
        cwd=ROOT, text=True, capture_output=True, check=True,
    )
    assert json.loads(completed.stdout) == {
        "consumed_audit": False,
        "hardware": False,
        "matrix_rows": 32,
        "ready": True,
        "reserved_evaluation_opened": False,
        "scientific_run": False,
        "training": False,
        "writes_output": False,
    }
    assert (output.read_bytes() if output.exists() else None) == before
