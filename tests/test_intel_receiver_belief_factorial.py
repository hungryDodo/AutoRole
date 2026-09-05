from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest
import numpy as np
import yaml

from autorole.data.intel_material_error_age_development import PRIMARY_WORK_AXES
from autorole.data.intel_receiver_belief_config import (
    AUDIT_SEEDS,
    CANDIDATES,
    CONTROLS,
    DESIGN_SEEDS,
    EXPECTED_CANONICAL_SHA256,
    MECHANISMS,
    canonical_config_sha256,
    load_intel_receiver_belief_config,
)
from autorole.data.intel_receiver_belief_factorial import (
    CANDIDATE_SPECS,
    _ensure_sink_local_trace,
)
from autorole.data.intel_event_attribution import ActionStep, ActionTrace
from autorole.data.intel_receiver_belief_scoring import evaluate_receiver_phase


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/intel_receiver_belief_feedback_factorial.yaml"
RUNNER = ROOT / "scripts/data/run_intel_receiver_belief_feedback_factorial.py"


def test_receiver_belief_config_freezes_parent_matrix_and_pilot_exclusions() -> None:
    config = load_intel_receiver_belief_config(CONFIG)

    assert canonical_config_sha256(config) == EXPECTED_CANONICAL_SHA256
    assert tuple(config["matrix"]["controls"]) == CONTROLS
    assert tuple(config["matrix"]["candidates"]) == CANDIDATES
    assert tuple(config["matrix"]["design_seeds"]) == DESIGN_SEEDS
    assert tuple(config["matrix"]["audit_seeds"]) == AUDIT_SEEDS
    assert config["matrix"]["expected_rows"] == 352
    assert CANDIDATE_SPECS[CANDIDATES[2]] == (
        "belief", "bounded_mixture", 8, None, None,
    )
    assert CANDIDATE_SPECS[CANDIDATES[3]] == (
        "belief", "bounded_mixture", 8, 16, None,
    )
    assert CANDIDATE_SPECS[CANDIDATES[5]] == (
        "hybrid", "bounded_mixture", None, None, 12,
    )
    assert set(config["excluded_after_bounded_pilot"]) == {
        "event_r20_receiver_mixture_b4_budgeted__diagonal",
        "event_r20_receiver_mixture_b8_h8_budgeted__diagonal",
        "event_r20_receiver_mixture_b8_h12_budgeted__diagonal",
    }


def test_receiver_belief_config_rejects_single_field_mutation(tmp_path: Path) -> None:
    raw = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    raw["calibration"]["block_feedback_period"] = 7
    path = tmp_path / "changed.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")

    with pytest.raises(ValueError, match="canonical config changed"):
        load_intel_receiver_belief_config(path)


def _row(seed: int, mechanism: str, cost: float, work: float) -> dict[str, object]:
    observed = 100
    material = {
        "fit_q90": {
            "tolerance_c": 0.2,
            "observed_cells": observed,
            "mean_age_weighted_excess_c_steps": cost,
            "mean_material_age_all_observed_steps": cost,
            "blocks": [{
                "start_offset": 0,
                "stop_offset": 8,
                "observed": observed,
                "material": 10,
                "age_sum": 10,
                "weighted_excess_sum_c_steps": cost * observed,
            }],
        }
    }
    network = {axis: work for axis in PRIMARY_WORK_AXES}
    network.update({"deadline_failures": work, "p95_censored_latency_us": work})
    task = {
        "denominator": observed,
        "normalized_sse": cost * observed,
        "normalized_mse": cost,
        "native_rmse_c": cost**0.5,
    }
    return {
        "phase": "mechanism_select",
        "transport_seed": seed,
        "mechanism": mechanism,
        "action_sha256": str(seed).zfill(64),
        "calibration": None,
        "task_network": {
            "full_mse": cost,
            "native_rmse": cost**0.5,
            "full_denominator": observed,
            "reports": 10,
            "sensing_ops": 20,
            "network": network,
        },
        "target_views": {
            "all_observed_temperature": {"task": task, "material": {"thresholds": material}}
        },
        "receiver_belief": None,
    }


def _scoring_rows() -> list[dict[str, object]]:
    costs = {
        CONTROLS[0]: (1.0, 1.0),
        CONTROLS[1]: (0.9, 0.9),
        CONTROLS[2]: (1.1, 0.8),
        CONTROLS[3]: (1.2, 0.7),
        CONTROLS[4]: (0.5, 1.2),
        CANDIDATES[0]: (0.7, 0.8),
        CANDIDATES[1]: (0.95, 0.8),
        CANDIDATES[2]: (1.0, 0.8),
        CANDIDATES[3]: (1.05, 0.8),
        CANDIDATES[4]: (1.06, 0.8),
        CANDIDATES[5]: (1.07, 0.8),
    }
    return [
        _row(seed, mechanism, *costs[mechanism])
        for seed in DESIGN_SEEDS for mechanism in MECHANISMS
    ]


def test_whole_arm_reference_and_candidate_are_selected_without_stitching() -> None:
    config = deepcopy(load_intel_receiver_belief_config(CONFIG))
    config["metric"]["bootstrap_replicates"] = 100
    result = evaluate_receiver_phase(
        _scoring_rows(), DESIGN_SEEDS, "fit_q90", config
    )

    assert result["strongest_whole_arm_reference"] == CONTROLS[1]
    assert CONTROLS[4] not in result["periodic_work_feasible_controls"]
    assert result["frozen_selected_candidate"] == CANDIDATES[0]
    assert result["candidate_qualifications"][CANDIDATES[0]]["passes"]
    comparison = result["candidate_comparisons_vs_reference"][CANDIDATES[0]]
    assert comparison["primary"]["relative_age_weighted_excess_gain"] == pytest.approx(
        1.0 - 0.7 / 0.9
    )
    assert comparison["all_mean_work_axes_nonincrease"]


def test_audit_cannot_select_when_design_froze_no_candidate() -> None:
    config = deepcopy(load_intel_receiver_belief_config(CONFIG))
    config["metric"]["bootstrap_replicates"] = 100
    result = evaluate_receiver_phase(
        _scoring_rows(), DESIGN_SEEDS, "fit_q90", config,
        frozen_reference=CONTROLS[1], frozen_candidate=None,
        selection_allowed=False,
    )

    assert result["would_select_from_this_phase"] == CANDIDATES[0]
    assert result["frozen_selected_candidate"] is None
    assert not result["frozen_candidate_passes_this_phase"]
    assert result["candidate_selection_source"] == "frozen_mechanism_select_candidate"


def test_scoring_fails_closed_on_missing_or_duplicate_matrix_row() -> None:
    config = deepcopy(load_intel_receiver_belief_config(CONFIG))
    config["metric"]["bootstrap_replicates"] = 100
    rows = _scoring_rows()

    with pytest.raises(ValueError, match="roster is incomplete"):
        evaluate_receiver_phase(rows[:-1], DESIGN_SEEDS, "fit_q90", config)
    with pytest.raises(ValueError, match="roster is incomplete"):
        evaluate_receiver_phase(rows + [rows[0]], DESIGN_SEEDS, "fit_q90", config)


def test_sink_local_fix_adds_only_observed_root_and_removes_fake_silence() -> None:
    steps = (
        ActionStep(0, 0, 1, (0, 1, 2), (), (), ()),
        ActionStep(1, 1, 2, (0,), (1, 2), (0.1, 0.2), (0.3, 0.4)),
    )
    trace = ActionTrace(
        "event_r20", steps, 4, 1, 6, 0, 0, hashlib.sha256(b"old").hexdigest()
    )
    observed = np.asarray([[True, True, True], [True, True, True]])

    corrected = _ensure_sink_local_trace(trace, observed, 2)

    assert corrected.steps[0].selected == (0, 1, 2)
    assert corrected.steps[1].selected == (0, 2)
    assert corrected.steps[1].silent == (1,)
    assert corrected.steps[1].silent_centers == (0.1,)
    assert corrected.steps[1].silent_noise == (0.3,)
    assert corrected.reports == 5
    assert corrected.steady_reports == 2
    assert corrected.sensing_ops == trace.sensing_ops
    assert corrected.action_sha256 != trace.action_sha256


def test_receiver_belief_cli_dry_run_is_source_and_output_free() -> None:
    output = ROOT / load_intel_receiver_belief_config(CONFIG)["output_json"]
    before = (
        (output.stat().st_size, output.stat().st_mtime_ns) if output.exists() else None
    )

    completed = subprocess.run(
        [sys.executable, str(RUNNER)], cwd=ROOT, text=True,
        capture_output=True, check=True,
    )
    manifest = json.loads(completed.stdout)

    assert manifest == {
        "already_consumed_data_and_outcomes_only": True,
        "hardware": False,
        "matrix_rows": 352,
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


def test_runner_captures_repository_state_before_project_imports() -> None:
    source = RUNNER.read_text(encoding="utf-8")

    assert source.index("LAUNCH_STATE = _repository_state()") < source.index(
        "sys.path.insert"
    )
    assert source.index("result = run_intel_receiver_belief_factorial(") < source.index(
        "_exclusive_json(output, retained)"
    )
