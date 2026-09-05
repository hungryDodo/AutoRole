from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

from autorole.data.beijing_pm25_context_fresh import (
    ACTIONS, TRUE_WORK_FIELDS, _fresh_candidate_passes, load_context_fresh_config,
)
from autorole.data.beijing_pm25_task_value_replication import EXPECTED_SEEDS


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/beijing_pm25_context_fresh_confirmation.yaml"


def _check() -> dict[str, bool]:
    return {
        "retains_task_gain": True, "reduces_sensing": True,
        "aggregate_true_work_not_above_fixed_burst": True,
        "every_seed_true_work_not_above_fixed_burst": True,
    }


def _comparison() -> dict[str, object]:
    return {
        "positive_transport_seeds": 6,
        "paired_seed_bootstrap_95": [0.01, 0.2],
        "paired_daily_bootstrap_95": [0.01, 0.2],
        "positive_days": 244, "day_count": 366,
    }


def test_config_freezes_one_fresh_open_without_fresh_fitting(tmp_path: Path) -> None:
    config = load_context_fresh_config(CONFIG)
    assert tuple(config["matrix"]["action_families"]) == ACTIONS
    assert tuple(config["transport"]["transport_seeds"]) == EXPECTED_SEEDS
    assert config["source"]["fresh_evaluation_reopened"] is True
    assert config["source"]["consumed_audit_opened_by_this_run"] is False
    assert config["frozen_candidates"]["fresh_fit_recalibration_or_selection"] is False
    assert "failed_frames" not in TRUE_WORK_FIELDS
    poisoned = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    poisoned["decision"]["failed_frames_are_reliability_not_work"] = False
    path = tmp_path / "poisoned.yaml"
    path.write_text(yaml.safe_dump(poisoned), encoding="utf-8")
    with pytest.raises(ValueError, match="boundary"):
        load_context_fresh_config(path)


def test_fresh_gate_requires_task_sensing_work_seed_and_day_guards() -> None:
    config = load_context_fresh_config(CONFIG)
    assert _fresh_candidate_passes(_check(), _comparison(), config)
    for key in _check():
        check = _check()
        check[key] = False
        assert not _fresh_candidate_passes(check, _comparison(), config)
    comparison = _comparison()
    comparison["positive_transport_seeds"] = 5
    assert not _fresh_candidate_passes(_check(), comparison, config)
    comparison = _comparison()
    comparison["paired_seed_bootstrap_95"] = [-0.01, 0.2]
    assert not _fresh_candidate_passes(_check(), comparison, config)


def test_default_cli_does_not_open_fresh_source_or_write(tmp_path: Path) -> None:
    script = ROOT / "scripts/data/run_beijing_pm25_context_fresh_confirmation.py"
    result = subprocess.run(
        [sys.executable, str(script), "--data-root", str(tmp_path / "missing")],
        cwd=ROOT, text=True, capture_output=True, check=True,
    )
    assert json.loads(result.stdout) == {
        "fresh_evaluation_opened": False, "fresh_evaluation_will_open_on_actual": True,
        "hardware": False, "ready": True, "rows": 64,
        "scientific_run": False, "training": False, "writes_output": False,
    }
    assert not (tmp_path / "missing").exists()
