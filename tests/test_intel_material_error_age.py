from __future__ import annotations

from pathlib import Path
import json
import subprocess
import sys

import numpy as np
import pytest
import yaml

from autorole.data.intel_event_attribution import DecodedTrace
from autorole.data.intel_event_model import IntelEventModel
from autorole.data.intel_material_error_age import (
    MaterialTolerance,
    fit_material_tolerances,
    material_error_age_metrics,
)
from autorole.data.intel_material_error_age_development import (
    CANDIDATE,
    MATCHED_REFERENCES,
    MECHANISMS,
    _aggregate,
    _diagnostic_mechanism,
    load_intel_material_error_age_config,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/intel_material_error_age_diagnostic.yaml"
RUNNER = ROOT / "scripts/data/run_intel_material_error_age_diagnostic.py"


def _model(nodes: int = 2) -> IntelEventModel:
    return IntelEventModel(
        "identity", 0.0, 1.0, 0.8, 0.0,
        np.eye(nodes), np.eye(nodes) * 0.1, np.ones(nodes) * 0.01,
        0.1, 100, (100, 100),
    )


def test_fit_tolerances_use_only_contiguous_fit_pairs() -> None:
    values = np.arange(80, dtype=np.float64).reshape(40, 2)
    observed = np.ones_like(values, dtype=bool)
    first = fit_material_tolerances(values, observed, range(0, 21), (0.75, 0.9))
    poisoned = values.copy()
    poisoned[21:] = 1.0e6
    second = fit_material_tolerances(poisoned, observed, range(0, 21), (0.75, 0.9))
    assert first == second
    assert [row.id for row in first] == ["fit_q75", "fit_q90"]
    assert all(row.fit_pairs == 40 for row in first)
    with pytest.raises(ValueError, match="contiguous"):
        fit_material_tolerances(values, observed, (0, 1, 3, 4), (0.9,))


def test_material_error_age_resets_on_recovery_and_missing_target() -> None:
    raw = np.zeros((7, 2), dtype=np.float64)
    observed = np.ones_like(raw, dtype=bool)
    observed[3, 0] = False
    prediction = np.asarray([
        [2.0, 0.0],
        [2.0, 0.0],
        [2.0, 0.0],
        [2.0, 0.0],
        [0.0, 0.0],
        [2.0, 0.0],
    ])
    decoded = DecodedTrace(
        "periodic_k4", "diagonal_received", {}, prediction,
        np.arange(1, 7, dtype=np.int64), np.zeros_like(prediction, dtype=bool),
    )
    result = material_error_age_metrics(
        decoded, raw, observed, _model(), (MaterialTolerance(0.9, 1.0, 100),),
        block_steps=3,
    )["thresholds"]["fit_q90"]
    node = result["per_node"][0]
    assert node["observed"] == 5
    assert node["material"] == 4
    assert node["age_sum"] == 5  # 1, 2, gap, 1, recovery, 1
    assert result["episode_count"] == 3
    assert result["maximum_material_age_steps"] == 2
    assert result["mean_age_weighted_excess_c_steps"] == pytest.approx(5 / 11)


def test_metric_rejects_nonconsecutive_target_roster() -> None:
    raw = np.zeros((6, 2))
    observed = np.ones_like(raw, dtype=bool)
    decoded = DecodedTrace(
        "periodic_k4", "diagonal_received", {}, np.ones((3, 2)),
        np.asarray((1, 3, 4)), np.zeros((3, 2), dtype=bool),
    )
    with pytest.raises(ValueError, match="input"):
        material_error_age_metrics(
            decoded, raw, observed, _model(), (MaterialTolerance(0.9, 0.5, 100),),
            block_steps=2,
        )


def test_config_and_mechanism_roles_are_frozen(tmp_path: Path) -> None:
    config = load_intel_material_error_age_config(CONFIG)
    assert tuple(config["matrix"]["mechanisms"]) == MECHANISMS
    assert tuple(config["matrix"]["matched_reference_candidates"]) == MATCHED_REFERENCES
    assert config["matrix"]["candidate"] == CANDIDATE
    assert _diagnostic_mechanism("age_available_k4__diagonal").admission_eligible is False
    assert _diagnostic_mechanism(CANDIDATE).admission_eligible is True

    changed = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    changed["metric"]["primary_tolerance_quantile"] = 0.95
    path = tmp_path / "changed.yaml"
    path.write_text(yaml.safe_dump(changed), encoding="utf-8")
    with pytest.raises(ValueError, match="metric or matrix"):
        load_intel_material_error_age_config(path)


def _row(seed: int, mechanism: str, cost: float, age: float, work: int) -> dict:
    network = {
        axis: work
        for axis in (
            "requested_network_reports", "logical_payload_bytes", "data_frame_bytes",
            "ack_frame_bytes", "tx_bytes", "rx_bytes", "hop_attempts", "retries",
            "listener_opportunity_units", "maximum_node_tx_bytes", "maximum_node_rx_bytes",
        )
    }
    threshold = {
        "tolerance_c": 0.5,
        "observed_cells": 100,
        "mean_age_weighted_excess_c_steps": cost,
        "mean_material_age_all_observed_steps": age,
        "blocks": [{
            "start_offset": 0,
            "stop_offset": 10,
            "observed": 100,
            "weighted_excess_sum_c_steps": cost * 100,
        }],
    }
    return {
        "transport_seed": seed,
        "mechanism": mechanism,
        "task_network": {
            "full_mse": cost, "full_denominator": 100, "sensing_ops": 100,
            "network": network,
        },
        "material": {"thresholds": {"fit_q90": threshold}},
    }


def test_aggregate_pairs_whole_rows_and_reports_work() -> None:
    config = load_intel_material_error_age_config(CONFIG)
    rows = []
    for seed in (1, 2):
        rows.extend((
            _row(seed, MATCHED_REFERENCES[0], 2.0, 1.0, 100),
            _row(seed, CANDIDATE, 1.0, 0.5, 80),
        ))
    result = _aggregate(
        rows, CANDIDATE, MATCHED_REFERENCES[0], (1, 2), "fit_q90", config
    )
    assert result["primary"]["relative_age_weighted_excess_gain"] == pytest.approx(0.5)
    assert result["primary"]["relative_mean_material_age_gain"] == pytest.approx(0.5)
    assert result["primary"]["positive_seed_gains"] == 2
    assert result["all_mean_work_axes_nonincrease"] is True
    assert result["primary_bootstrap_95"] == pytest.approx([0.5, 0.5])
    with pytest.raises(ValueError, match="incomplete or duplicated"):
        _aggregate(rows[:-1], CANDIDATE, MATCHED_REFERENCES[0], (1, 2), "fit_q90", config)


def test_runner_default_is_source_and_write_free() -> None:
    completed = subprocess.run(
        [sys.executable, str(RUNNER)], cwd=ROOT, text=True,
        capture_output=True, check=True,
    )
    assert json.loads(completed.stdout) == {
        "already_consumed_data_and_outcomes_only": True,
        "hardware": False,
        "matrix_rows": 160,
        "opens_source": False,
        "ready": True,
        "scientific_run": False,
        "training": False,
        "writes_output": False,
    }


def test_runner_captures_launch_state_before_project_imports() -> None:
    source = RUNNER.read_text(encoding="utf-8")
    assert source.index("LAUNCH_STATE = _repository_state()") < source.index(
        "from autorole.data.intel import"
    )
    assert source.index("result = run_intel_material_error_age_diagnostic(") < source.index(
        "state_after = _repository_state()"
    ) < source.index("_exclusive_json(output, retained)")


def test_new_handwritten_files_stay_below_review_limit() -> None:
    paths = (
        ROOT / "src/autorole/data/intel_material_error_age.py",
        ROOT / "src/autorole/data/intel_material_error_age_development.py",
        RUNNER,
        Path(__file__),
    )
    assert all(
        len(path.read_text(encoding="utf-8").splitlines()) < 600 for path in paths
    )
