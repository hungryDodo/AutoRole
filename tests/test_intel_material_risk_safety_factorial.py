from __future__ import annotations

import inspect
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import yaml

from autorole.data.intel_event_mechanisms import RATES, TriggerCalibration
from autorole.data.intel_event_model import IntelEventModel
from autorole.data.intel_freshness_health_scoring import RAW_VIEW
from autorole.data.intel_material_error_age import MaterialTolerance
from autorole.data.intel_material_error_age_development import PRIMARY_WORK_AXES
from autorole.data.intel_material_risk_factorial import MODE_BY_CANDIDATE
from autorole.data.intel_material_risk_policy import (
    build_material_risk_action,
    fit_material_risk_calibration,
    trace_static_path_work,
)
from autorole.data.intel_material_risk_safety_config import (
    CANDIDATES,
    CONTROLS,
    MECHANISMS,
    load_intel_material_risk_safety_config,
)
from autorole.data.intel_material_risk_scoring import evaluate_risk_phase


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/intel_material_risk_safety_factorial.yaml"
RUNNER = ROOT / "scripts/data/run_intel_material_risk_safety_factorial.py"


def _model(nodes: int) -> IntelEventModel:
    return IntelEventModel(
        "identity", 0.0, 1.0, 0.999, 0.0,
        np.eye(nodes), np.eye(nodes) * 0.01, np.ones(nodes) * 0.01,
        0.1, 200, (200, 200),
    )


def _calibration(threshold: float = 1.0e6) -> TriggerCalibration:
    return TriggerCalibration(
        {rate: threshold for rate in RATES},
        {rate: 0.2 for rate in RATES},
        100,
    )


def _tolerance() -> MaterialTolerance:
    return MaterialTolerance(0.9, 0.5, 100)


def test_contract_freezes_fit_only_parallel_matrix(tmp_path: Path) -> None:
    config = load_intel_material_risk_safety_config(CONFIG)
    assert tuple(config["matrix"]["mechanisms"]) == MECHANISMS
    assert tuple(config["matrix"]["candidates"]) == CANDIDATES
    assert tuple(config["matrix"]["controls"]) == CONTROLS
    assert tuple(MODE_BY_CANDIDATE) == CANDIDATES
    assert config["matrix"]["expected_rows"] == 256
    assert config["risk_fit"]["task_labels_used_for_threshold_fit"] is False
    assert "voltage" not in inspect.signature(build_material_risk_action).parameters

    changed = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    changed["risk_fit"]["threshold_grid_quantiles"] = 257
    path = tmp_path / "changed.yaml"
    path.write_text(yaml.safe_dump(changed), encoding="utf-8")
    with pytest.raises(ValueError, match="scientific configuration"):
        load_intel_material_risk_safety_config(path)


def test_age_risk_targets_persistent_small_error_not_magnitude_only() -> None:
    values = np.zeros((9, 2), dtype=np.float64)
    values[1:, 0] = 0.61
    observed = np.ones_like(values, dtype=bool)
    common = dict(
        normalized=values, observed=observed, indices=range(9), model=_model(2),
        calibration=_calibration(), tolerance=_tolerance(),
        joint_price=(1.0, 1.0), path_weights=(1.0, 1.0), threshold=0.25,
    )
    magnitude = build_material_risk_action(**common, mode="magnitude")
    age = build_material_risk_action(**common, mode="age")
    assert magnitude.safety_override_reports == 0
    assert age.safety_override_reports > 0
    assert any(0 in step.selected for step in age.trace.steps[3:])


def test_cost_normalized_risk_is_node_local_and_respects_static_cost() -> None:
    values = np.zeros((8, 2), dtype=np.float64)
    values[1:] = 0.75
    observed = np.ones_like(values, dtype=bool)
    action = build_material_risk_action(
        values, observed, range(8), _model(2), _calibration(), _tolerance(),
        joint_price=(1.0, 1.0), path_weights=(1.0, 4.0),
        mode="age_path_work", threshold=0.3,
    )
    assert any(0 in step.selected and 1 not in step.selected for step in action.trace.steps[1:])

    poisoned = values.copy()
    poisoned[2:, 1] = 1000.0
    clean_node_zero = [0 in step.selected for step in action.trace.steps]
    changed = build_material_risk_action(
        poisoned, observed, range(8), _model(2), _calibration(), _tolerance(),
        joint_price=(1.0, 1.0), path_weights=(1.0, 4.0),
        mode="age_path_work", threshold=0.3,
    )
    assert clean_node_zero == [0 in step.selected for step in changed.trace.steps]


def test_fit_uses_only_fit_interval_and_never_exceeds_periodic_budget() -> None:
    steps, nodes = 40, 6
    time = np.arange(steps, dtype=np.float64)[:, None]
    values = 0.7 * np.sin(time / 3.0 + np.arange(nodes)[None, :])
    observed = np.ones_like(values, dtype=bool)
    kwargs = dict(
        observed=observed, fit_indices=range(25), model=_model(nodes),
        calibration=_calibration(20.0), tolerance=_tolerance(),
        static_nodes=(0, 1, 2, 3), joint_price=np.ones(nodes) * 2.0,
        path_weights=(1.0, 1.0, 1.5, 2.0, 2.5, 3.0), mode="age",
        threshold_grid_quantiles=17,
    )
    first = fit_material_risk_calibration(normalized=values, **kwargs)
    poison = values.copy()
    poison[25:] = 1.0e6
    second = fit_material_risk_calibration(normalized=poison, **kwargs)
    assert first == second
    assert first.achieved_reports <= first.target_reports
    assert first.achieved_static_path_work <= first.target_static_path_work
    action = build_material_risk_action(
        values, observed, range(25), _model(nodes), _calibration(20.0),
        _tolerance(), joint_price=np.ones(nodes) * 2.0,
        path_weights=(1.0, 1.0, 1.5, 2.0, 2.5, 3.0), mode="age",
        threshold=first.threshold,
    )
    assert action.trace.reports == first.achieved_reports
    assert trace_static_path_work(action.trace, kwargs["path_weights"]) == pytest.approx(
        first.achieved_static_path_work
    )


def _row(seed: int, mechanism: str, cost: float, mse: float, work: int) -> dict:
    threshold = {
        "tolerance_c": 0.5,
        "observed_cells": 100,
        "mean_age_weighted_excess_c_steps": cost,
        "mean_material_age_all_observed_steps": cost,
        "blocks": [{
            "start_offset": 0, "stop_offset": 10, "observed": 100,
            "weighted_excess_sum_c_steps": cost * 100,
        }],
    }
    network = {axis: work for axis in PRIMARY_WORK_AXES}
    network.update({"deadline_failures": 0, "p95_censored_latency_us": 1000})
    task = {
        "denominator": 100, "normalized_sse": mse * 100,
        "normalized_mse": mse, "native_rmse_c": mse**0.5,
    }
    return {
        "transport_seed": seed, "mechanism": mechanism,
        "task_network": {
            "full_mse": mse, "native_rmse": mse**0.5,
            "full_denominator": 100, "sensing_ops": 100, "network": network,
        },
        "target_views": {RAW_VIEW: {
            "task": task, "material": {"thresholds": {"fit_q90": threshold}},
        }},
    }


def test_selection_is_whole_arm_and_audit_cannot_reselect() -> None:
    config = load_intel_material_risk_safety_config(CONFIG)
    values = {
        CONTROLS[0]: (10.0, 1.0, 100), CONTROLS[1]: (12.0, 0.8, 80),
        CONTROLS[2]: (9.0, 0.9, 95), CONTROLS[3]: (6.0, 0.7, 110),
        CONTROLS[4]: (4.0, 0.6, 150),
        CANDIDATES[0]: (8.0, 0.8, 99),
        CANDIDATES[1]: (7.0, 0.7, 101),
        CANDIDATES[2]: (9.0, 0.9, 98),
    }
    rows = [
        _row(seed, name, *values[name]) for seed in range(8) for name in MECHANISMS
    ]
    design = evaluate_risk_phase(rows, range(8), "fit_q90", config)
    assert design["frozen_selected_candidate"] == CANDIDATES[0]
    assert design["candidate_qualifications"][CANDIDATES[1]]["work_nonincrease"] is False
    assert design["candidate_qualifications"][CANDIDATES[2]]["primary_weighted_gain"] is False

    audit_values = dict(values)
    audit_values[CANDIDATES[2]] = (5.0, 0.5, 90)
    audit_rows = [
        _row(seed, name, *audit_values[name])
        for seed in range(8) for name in MECHANISMS
    ]
    audit = evaluate_risk_phase(
        audit_rows, range(8), "fit_q90", config,
        frozen_candidate=design["frozen_selected_candidate"],
    )
    assert audit["would_select_from_this_phase"] == CANDIDATES[2]
    assert audit["frozen_selected_candidate"] == CANDIDATES[0]
    assert audit["selection_source"] == "frozen_mechanism_select_result"


def test_runner_default_is_source_and_write_free() -> None:
    output = ROOT / load_intel_material_risk_safety_config(CONFIG)["output_json"]
    before = (
        (output.stat().st_size, output.stat().st_mtime_ns) if output.exists() else None
    )
    completed = subprocess.run(
        [sys.executable, str(RUNNER)], cwd=ROOT, text=True,
        capture_output=True, check=True,
    )
    result = json.loads(completed.stdout)
    assert result == {
        "already_consumed_data_and_outcomes_only": True,
        "hardware": False,
        "matrix_rows": 256,
        "opens_source": False,
        "ready": True,
        "scientific_run": False,
        "training": False,
        "writes_output": False,
    }
    after = (
        (output.stat().st_size, output.stat().st_mtime_ns) if output.exists() else None
    )
    assert after == before


def test_runner_captures_git_state_before_project_imports() -> None:
    source = RUNNER.read_text(encoding="utf-8")
    assert source.index("LAUNCH_STATE = _repository_state()") < source.index(
        "from autorole.data.intel import"
    )
    assert source.index("result = run_intel_material_risk_factorial(") < source.index(
        "_exclusive_json(output, retained)"
    )


def test_new_handwritten_files_stay_below_review_limit() -> None:
    paths = (
        CONFIG, RUNNER,
        ROOT / "src/autorole/data/intel_material_risk_safety_config.py",
        ROOT / "src/autorole/data/intel_material_risk_policy.py",
        ROOT / "src/autorole/data/intel_material_risk_scoring.py",
        ROOT / "src/autorole/data/intel_material_risk_factorial.py",
        Path(__file__),
    )
    assert {path.name: len(path.read_text(encoding="utf-8").splitlines()) for path in paths}
    assert all(len(path.read_text(encoding="utf-8").splitlines()) < 600 for path in paths)
