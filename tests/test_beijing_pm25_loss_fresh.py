from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

from autorole.data.beijing_pm25_loss_fresh import load_loss_fresh_config


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/beijing_pm25_loss_fresh.yaml"


def test_fresh_config_freezes_one_shot_unopened_boundary() -> None:
    config = load_loss_fresh_config(CONFIG)
    json.dumps(config, allow_nan=False)
    assert config["source"]["fresh_evaluation"] == [
        "2016-03-01T00:00:00", "2017-03-01T00:00:00",
    ]
    assert config["source"]["fresh_evaluation_opened_before_this_run"] is False
    assert config["matrix"]["selected_candidate"] == "shared_r25_naive_silence"
    assert config["loss"]["max_retries"] == 1
    assert config["limits"]["no_fit_selection_tuning_or_rerun_on_fresh_values"] is True


@pytest.mark.parametrize(
    "section,field",
    [
        ("selection_parent", "sha256"),
        ("source", "fresh_evaluation"),
        ("source", "fresh_evaluation_opened_before_this_run"),
        ("loss", "transport_seeds"),
        ("matrix", "selected_candidate"),
    ],
)
def test_fresh_config_rejects_boundary_mutation(
    tmp_path: Path, section: str, field: str,
) -> None:
    value = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    current = value[section][field]
    if isinstance(current, bool):
        value[section][field] = not current
    elif isinstance(current, list):
        value[section][field] = current[:-1]
    else:
        value[section][field] = f"changed-{current}"
    path = tmp_path / "changed.yaml"
    path.write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")
    with pytest.raises(ValueError, match="boundary"):
        load_loss_fresh_config(path)


def test_fresh_runner_default_is_source_and_write_free() -> None:
    output = ROOT / "outputs/p1r_beijing/beijing_pm25_loss_fresh_v1.json"
    before = output.read_bytes() if output.exists() else None
    completed = subprocess.run(
        [sys.executable, "scripts/data/run_beijing_pm25_loss_fresh.py"],
        cwd=ROOT, text=True, capture_output=True, check=True,
    )
    assert json.loads(completed.stdout) == {
        "fresh_evaluation": False,
        "hardware": False,
        "matrix_rows": 32,
        "ready": True,
        "scientific_run": False,
        "training": False,
        "writes_output": False,
    }
    assert (output.read_bytes() if output.exists() else None) == before
