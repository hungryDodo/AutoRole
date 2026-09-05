from __future__ import annotations

import inspect
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import yaml

from autorole.data.intel_event_attribution import DecodedTrace
from autorole.data.intel_event_model import IntelEventModel
from autorole.data.intel_freshness_health_config import (
    MECHANISMS,
    PATH_PRICE_CANDIDATES,
    UNIFORM_CANDIDATES,
    load_intel_freshness_health_config,
)
from autorole.data.intel_freshness_health_factorial import _build_traces
from autorole.data.intel_freshness_health_scoring import (
    HEALTHY_VIEW,
    RAW_VIEW,
    build_target_masks,
    evaluate_phase,
    score_target_view,
)
from autorole.data.intel_material_error_age_development import PRIMARY_WORK_AXES


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/intel_freshness_health_factorial.yaml"
RUNNER = ROOT / "scripts/data/run_intel_freshness_health_factorial.py"


def _model(nodes: int = 2) -> IntelEventModel:
    return IntelEventModel(
        "identity", 0.0, 1.0, 0.8, 0.0,
        np.eye(nodes), np.eye(nodes) * 0.1, np.ones(nodes) * 0.01,
        0.1, 100, (100, 100),
    )


def test_contract_freezes_parallel_matrix_and_evaluator_only_health(tmp_path: Path) -> None:
    config = load_intel_freshness_health_config(CONFIG)
    assert tuple(config["matrix"]["mechanisms"]) == MECHANISMS
    assert tuple(config["matrix"]["uniform_freshness_candidates"]) == UNIFORM_CANDIDATES
    assert tuple(config["matrix"]["path_price_candidates"]) == PATH_PRICE_CANDIDATES
    assert config["matrix"]["expected_rows"] == 288
    assert config["target_views"]["health_mask_is_evaluator_only"] is True
    assert "voltage" not in inspect.signature(_build_traces).parameters

    changed = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    changed["matrix"]["freshness_cap_steps"] = [None, 4, 8, 16]
    path = tmp_path / "changed.yaml"
    path.write_text(yaml.safe_dump(changed), encoding="utf-8")
    with pytest.raises(ValueError, match="scientific contract"):
        load_intel_freshness_health_config(path)


def test_health_mask_is_common_and_never_changes_raw_target() -> None:
    temperature = np.asarray([[True, True], [True, False], [True, True]])
    voltage = np.asarray([[2.39, 2.40], [2.8, 2.9], [2.5, 0.0]])
    voltage_observed = np.asarray([[True, True], [True, True], [True, False]])
    masks = build_target_masks(
        temperature, voltage, voltage_observed, minimum_voltage=2.4
    )
    assert np.array_equal(masks[RAW_VIEW], temperature)
    assert masks[HEALTHY_VIEW].tolist() == [
        [False, True], [True, False], [True, False]
    ]
    voltage[0, 0] = 1.0e6
    assert np.array_equal(masks[RAW_VIEW], temperature)


def test_target_view_excludes_low_voltage_error_without_changing_prediction() -> None:
    raw = np.asarray([[0.0, 0.0], [10.0, 1.0], [1.0, 1.0], [1.0, 1.0]])
    observed = np.ones_like(raw, dtype=bool)
    prediction = np.zeros((3, 2), dtype=np.float64)
    decoded = DecodedTrace(
        "periodic_k4", "diagonal_received", {}, prediction,
        np.asarray((1, 2, 3)), np.zeros_like(prediction, dtype=bool),
    )
    healthy = observed.copy()
    healthy[1, 0] = False
    raw_score = score_target_view(
        decoded, raw, observed, observed, _model(), block_steps=2
    )
    health_score = score_target_view(
        decoded, raw, observed, healthy, _model(), block_steps=2
    )
    assert raw_score["denominator"] == 6
    assert health_score["denominator"] == 5
    assert raw_score["normalized_mse"] > 10 * health_score["normalized_mse"]
    assert np.array_equal(decoded.predictions, prediction)


def _matrix_row(seed: int, mechanism: str, cost: float, mse: float, work: int) -> dict:
    threshold = {
        "tolerance_c": 0.5,
        "observed_cells": 100,
        "mean_age_weighted_excess_c_steps": cost,
        "mean_material_age_all_observed_steps": cost,
        "blocks": [{
            "start_offset": 0,
            "stop_offset": 10,
            "observed": 100,
            "weighted_excess_sum_c_steps": cost * 100,
        }],
    }
    network = {axis: work for axis in PRIMARY_WORK_AXES}
    network.update({"deadline_failures": 0, "p95_censored_latency_us": 1000})
    task = {
        "denominator": 100,
        "normalized_sse": mse * 100,
        "normalized_mse": mse,
        "native_rmse_c": mse**0.5,
    }
    return {
        "transport_seed": seed,
        "mechanism": mechanism,
        "task_network": {
            "full_mse": mse,
            "native_rmse": mse**0.5,
            "full_denominator": 100,
            "sensing_ops": 200,
            "network": network,
        },
        "target_views": {
            RAW_VIEW: {
                "task": task,
                "material": {"thresholds": {"fit_q90": threshold}},
            }
        },
    }


def test_selection_uses_whole_arm_pareto_and_not_audit_reselection() -> None:
    config = load_intel_freshness_health_config(CONFIG)
    values = {
        MECHANISMS[0]: (10.0, 10.0, 100),
        MECHANISMS[1]: (11.0, 9.0, 60),
        MECHANISMS[2]: (3.0, 3.0, 150),
        MECHANISMS[3]: (6.0, 6.0, 120),
        MECHANISMS[4]: (8.0, 8.0, 90),
        MECHANISMS[5]: (12.0, 5.0, 70),
        MECHANISMS[6]: (2.0, 2.0, 140),
        MECHANISMS[7]: (7.0, 7.0, 80),
        MECHANISMS[8]: (9.0, 8.0, 60),
    }
    rows = [
        _matrix_row(seed, mechanism, *values[mechanism])
        for seed in range(8) for mechanism in MECHANISMS
    ]
    selected = evaluate_phase(rows, tuple(range(8)), "fit_q90", config)
    assert selected["selected_uniform_reference"] == MECHANISMS[2]
    assert selected["selected_path_price_candidate"] == MECHANISMS[7]
    assert selected["path_price_qualifications"][MECHANISMS[7]]["passes"] is True
    assert selected["path_price_qualifications"][MECHANISMS[6]]["work_nonincrease"] is False
    forced = evaluate_phase(
        rows, tuple(range(8)), "fit_q90", config,
        selected_uniform=MECHANISMS[4],
    )
    assert forced["selected_uniform_reference"] == MECHANISMS[4]


def test_runner_default_is_source_and_write_free() -> None:
    completed = subprocess.run(
        [sys.executable, str(RUNNER)], cwd=ROOT, text=True,
        capture_output=True, check=True,
    )
    assert json.loads(completed.stdout) == {
        "already_consumed_data_and_outcomes_only": True,
        "hardware": False,
        "matrix_rows": 288,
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
    assert source.index("result = run_intel_freshness_health_factorial(") < source.index(
        "state_after = _repository_state()"
    ) < source.index("_exclusive_json(output, retained)")


def test_new_handwritten_files_stay_below_review_limit() -> None:
    paths = (
        ROOT / "src/autorole/data/intel_freshness_health_config.py",
        ROOT / "src/autorole/data/intel_freshness_health_scoring.py",
        ROOT / "src/autorole/data/intel_freshness_health_factorial.py",
        RUNNER,
        Path(__file__),
    )
    assert all(
        len(path.read_text(encoding="utf-8").splitlines()) < 600 for path in paths
    )
