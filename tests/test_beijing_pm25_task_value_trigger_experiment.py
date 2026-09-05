from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

from autorole.data.beijing_pm25_task_value_trigger_experiment import (
    ACTION_FAMILIES,
    CANDIDATES,
    load_task_value_trigger_config,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/beijing_pm25_task_value_trigger.yaml"


def test_config_freezes_parallel_value_factorial_and_closed_ranges(tmp_path: Path) -> None:
    config = load_task_value_trigger_config(CONFIG)
    assert tuple(config["matrix"]["action_families"]) == ACTION_FAMILIES
    assert CANDIDATES == ("contextual_report_wake", "task_value_weighted_wake")
    assert config["matrix"]["expected_rows"] == 20
    assert config["source"]["consumed_audit_reopened"] is False
    assert config["source"]["fresh_evaluation_reopened"] is False
    assert config["limits"]["future_next_report_oracle_admission_eligible"] is False

    poisoned = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    poisoned["calibration"]["sensing_ratio_cap_per_block"] = 0.86
    path = tmp_path / "poisoned.yaml"
    path.write_text(yaml.safe_dump(poisoned), encoding="utf-8")
    with pytest.raises(ValueError, match="boundary"):
        load_task_value_trigger_config(path)


def test_default_cli_is_source_and_write_free(tmp_path: Path) -> None:
    script = ROOT / "scripts/data/run_beijing_pm25_task_value_trigger.py"
    result = subprocess.run(
        [sys.executable, str(script), "--data-root", str(tmp_path / "missing")],
        cwd=ROOT, text=True, capture_output=True, check=True,
    )
    assert json.loads(result.stdout) == {
        "consumed_audit_reopened": False,
        "fresh_year_reopened": False,
        "hardware": False,
        "ready": True,
        "rows": 20,
        "scientific_run": False,
        "training": False,
        "writes_output": False,
    }
    assert not (tmp_path / "missing").exists()
