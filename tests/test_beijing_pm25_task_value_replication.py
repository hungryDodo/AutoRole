from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

from autorole.data.beijing_pm25_task_value_replication import (
    ACTIONS, DECODERS, EXPECTED_SEEDS, RANGES, _candidate_passes,
    load_task_value_replication_config,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/beijing_pm25_task_value_replication.yaml"


def _check() -> dict[str, object]:
    return {
        "retains_task_gain": True, "reduces_sensing": True,
        "work_not_above_fixed_burst": True,
        "every_seed_work_not_above_fixed_burst": True,
    }


def _comparison() -> dict[str, object]:
    return {
        "positive_transport_seeds": 6,
        "paired_seed_bootstrap_95": [0.01, 0.2],
        "paired_daily_bootstrap_95": [0.01, 0.2],
        "positive_days": 244, "day_count": 366,
    }


def test_config_freezes_parent_matrix_and_consumed_only_boundary(tmp_path: Path) -> None:
    config = load_task_value_replication_config(CONFIG)
    assert tuple(config["matrix"]["ranges"]) == RANGES
    assert tuple(config["matrix"]["action_families"]) == ACTIONS
    assert tuple(config["matrix"]["decoders"]) == DECODERS
    assert tuple(config["transport"]["transport_seeds"]) == EXPECTED_SEEDS
    assert config["matrix"]["expected_rows_total"] == 128
    assert config["source"]["consumed_audit_reopened"] is True
    assert config["source"]["fresh_evaluation_reopened"] is False
    poisoned = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    poisoned["wake_models"]["selection_or_audit_refit"] = True
    path = tmp_path / "poisoned.yaml"
    path.write_text(yaml.safe_dump(poisoned), encoding="utf-8")
    with pytest.raises(ValueError, match="boundary"):
        load_task_value_replication_config(path)


def test_candidate_gate_requires_every_statistical_and_work_guard() -> None:
    config = load_task_value_replication_config(CONFIG)
    assert _candidate_passes(_check(), _comparison(), config)
    for key in (
        "retains_task_gain", "reduces_sensing", "work_not_above_fixed_burst",
        "every_seed_work_not_above_fixed_burst",
    ):
        check = _check()
        check[key] = False
        assert not _candidate_passes(check, _comparison(), config)
    comparison = _comparison()
    comparison["positive_transport_seeds"] = 5
    assert not _candidate_passes(_check(), comparison, config)
    comparison = _comparison()
    comparison["paired_daily_bootstrap_95"] = [-0.01, 0.2]
    assert not _candidate_passes(_check(), comparison, config)


def test_default_cli_is_source_and_write_free(tmp_path: Path) -> None:
    script = ROOT / "scripts/data/run_beijing_pm25_task_value_replication.py"
    result = subprocess.run(
        [sys.executable, str(script), "--data-root", str(tmp_path / "missing")],
        cwd=ROOT, text=True, capture_output=True, check=True,
    )
    assert json.loads(result.stdout) == {
        "consumed_audit_reopened": True, "fresh_year_reopened": False,
        "hardware": False, "ready": True, "rows_per_range": 64,
        "rows_total": 128, "scientific_run": False, "training": False,
        "writes_output": False,
    }
    assert not (tmp_path / "missing").exists()
