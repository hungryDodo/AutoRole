from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

from autorole.data.beijing_pm25_hybrid_sampling_experiment import (
    _candidate_check,
    load_hybrid_sampling_config,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/beijing_pm25_hybrid_sampling.yaml"


def _row(mse: float, sensing: float, work: float) -> dict[str, float]:
    return {
        "full_field_mse": mse,
        "steady_sensing_attempts": sensing,
        "total_tx_bytes": work,
        "total_rx_bytes": work,
        "total_listener_slot_node_units": work,
        "maximum_endpoint_tx_bytes": work,
        "maximum_endpoint_rx_bytes": work,
    }


def test_hybrid_sampling_config_freezes_source_graph_and_matrix(tmp_path: Path) -> None:
    config = load_hybrid_sampling_config(CONFIG)
    assert config["source"]["fresh_evaluation_reopened"] is False
    assert config["matrix"]["expected_selection_rows"] == 64
    assert config["matrix"]["expected_audit_rows"] == 40
    assert config["sensing_graph"]["evidence_class"].endswith("not_G_radio")
    poisoned = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    poisoned["limits"]["sentinel_wake_control_accounted"] = True
    path = tmp_path / "poisoned.yaml"
    path.write_text(yaml.safe_dump(poisoned), encoding="utf-8")
    with pytest.raises(ValueError, match="boundary"):
        load_hybrid_sampling_config(path)
    poisoned = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    poisoned["selection"][
        "require_total_tx_rx_listener_and_endpoint_peaks_not_above_rotate8"
    ] = False
    path = tmp_path / "unaccounted-work.yaml"
    path.write_text(yaml.safe_dump(poisoned), encoding="utf-8")
    with pytest.raises(ValueError, match="boundary"):
        load_hybrid_sampling_config(path)


def test_candidate_gate_requires_retained_gain_sensing_and_whole_work() -> None:
    config = load_hybrid_sampling_config(CONFIG)
    periodic, rotate8 = _row(0.10, 100, 100), _row(0.07, 80, 90)
    passing = _candidate_check(_row(0.075, 60, 85), periodic, rotate8, config)
    assert passing["retains_task_gain"] is True
    assert passing["reduces_sensing"] is True
    assert passing["work_not_above_rotate8"] is True
    assert _candidate_check(_row(0.08, 60, 85), periodic, rotate8, config)[
        "retains_task_gain"
    ] is False
    assert _candidate_check(_row(0.075, 70, 85), periodic, rotate8, config)[
        "reduces_sensing"
    ] is False
    assert _candidate_check(_row(0.075, 60, 95), periodic, rotate8, config)[
        "work_not_above_rotate8"
    ] is False


def test_hybrid_sampling_default_cli_is_source_and_write_free(tmp_path: Path) -> None:
    script = ROOT / "scripts/data/run_beijing_pm25_hybrid_sampling.py"
    result = subprocess.run(
        [sys.executable, str(script), "--data-root", str(tmp_path / "missing")],
        cwd=ROOT, text=True, capture_output=True, check=True,
    )
    assert json.loads(result.stdout) == {
        "audit_rows": 40,
        "fresh_year_reopened": False,
        "hardware": False,
        "ready": True,
        "scientific_run": False,
        "selection_rows": 64,
        "training": False,
        "writes_output": False,
    }
    assert not (tmp_path / "missing").exists()
