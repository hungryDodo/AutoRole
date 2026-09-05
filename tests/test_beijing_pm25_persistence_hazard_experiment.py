from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

from autorole.data.beijing_pm25_persistence_hazard_experiment import (
    _candidate_check,
    load_persistence_hazard_config,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/beijing_pm25_persistence_hazard.yaml"


def _row(mse: float, sensing: float, work: float = 100.0) -> dict[str, float]:
    return {
        "full_field_mse": mse,
        "steady_sensing_attempts": sensing,
        "total_tx_bytes": work,
        "total_rx_bytes": work,
        "total_listener_slot_node_units": work,
        "maximum_endpoint_tx_bytes": work,
        "maximum_endpoint_rx_bytes": work,
    }


def test_config_freezes_two_seed_fit_only_boundary(tmp_path: Path) -> None:
    config = load_persistence_hazard_config(CONFIG)
    assert config["transport"]["transport_seeds"] == [2026090501, 2026090502]
    assert config["source"]["consumed_audit_reopened"] is False
    assert config["source"]["fresh_evaluation_reopened"] is False
    assert config["hazard"]["probability_cutoff"] == 0.5
    assert config["hazard"]["cutoff_sweep"] is False

    poisoned = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    poisoned["hazard"]["probability_cutoff"] = 0.4
    path = tmp_path / "poisoned.yaml"
    path.write_text(yaml.safe_dump(poisoned), encoding="utf-8")
    with pytest.raises(ValueError, match="boundary"):
        load_persistence_hazard_config(path)


def test_candidate_gate_requires_gain_sensing_and_every_work_axis() -> None:
    config = load_persistence_hazard_config(CONFIG)
    no_burst, fixed = _row(1.0, 100.0), _row(0.5, 180.0)
    passed = _candidate_check(_row(0.6, 150.0), fixed, no_burst, config)
    assert passed["fraction_of_fixed_burst_gain"] == pytest.approx(0.8)
    assert passed["retains_task_gain"] and passed["reduces_sensing"]
    assert passed["work_not_above_fixed_burst"]
    assert not _candidate_check(_row(0.61, 150.0), fixed, no_burst, config)["retains_task_gain"]
    assert not _candidate_check(_row(0.6, 154.0), fixed, no_burst, config)["reduces_sensing"]
    assert not _candidate_check(_row(0.6, 150.0, 101.0), fixed, no_burst, config)[
        "work_not_above_fixed_burst"
    ]


def test_default_cli_is_source_and_write_free(tmp_path: Path) -> None:
    script = ROOT / "scripts/data/run_beijing_pm25_persistence_hazard.py"
    result = subprocess.run(
        [sys.executable, str(script), "--data-root", str(tmp_path / "missing")],
        cwd=ROOT, text=True, capture_output=True, check=True,
    )
    assert json.loads(result.stdout) == {
        "consumed_audit_reopened": False,
        "fresh_year_reopened": False,
        "hardware": False,
        "ready": True,
        "rows": 16,
        "scientific_run": False,
        "training": False,
        "writes_output": False,
    }
    assert not (tmp_path / "missing").exists()
