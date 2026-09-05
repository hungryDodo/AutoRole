from __future__ import annotations

import copy
import json
from pathlib import Path
import subprocess
import sys

import pytest

from autorole.data.intel_dynamic_receiver_teacher import TEACHER_MODES
from autorole.data.intel_dynamic_receiver_teacher_experiment import (
    CONTROL_IDS,
    WORK_AXES,
    _evaluate,
    canonical_config_sha256,
    load_dynamic_teacher_config,
    load_dynamic_teacher_config_bytes,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/intel_dynamic_receiver_teacher_v1.yaml"


def test_config_freezes_privileged_boundary_and_matrix() -> None:
    config = load_dynamic_teacher_config(CONFIG)

    assert config["matrix"]["teacher_modes"] == list(TEACHER_MODES)
    assert config["matrix"]["aggregate_iid_rows"] == 40
    assert config["teacher"]["admission_eligible"] is False
    assert config["teacher"]["same_ordinal_transport_outcome_visible_to_action"] is False
    assert config["teacher"]["same_cut_global_current_values_visible"] is True
    assert config["teacher"]["next_bin_or_future_values_visible"] is False
    assert config["inputs"]["scored_interval"] == "mechanism_select"
    assert config["inputs"]["forbidden_intervals"] == ["consumed_audit"]
    assert len(canonical_config_sha256(config)) == 64


@pytest.mark.parametrize(
    ("path", "value"),
    (
        (("matrix", "teacher_modes"), ["exact_receipt_dynamic"]),
        (("teacher", "admission_eligible"), True),
        (("teacher", "same_ordinal_transport_outcome_visible_to_action"), True),
        (("teacher", "next_bin_or_future_values_visible"), True),
        (("inputs", "scored_interval"), "consumed_audit"),
        (("decision", "minimum_primary_gain"), 0.01),
    ),
)
def test_config_mutations_fail_closed(path: tuple[str, str], value: object) -> None:
    import yaml

    config = copy.deepcopy(load_dynamic_teacher_config(CONFIG))
    config[path[0]][path[1]] = value
    raw = yaml.safe_dump(config, sort_keys=False).encode()
    with pytest.raises(ValueError, match="boundary"):
        load_dynamic_teacher_config_bytes(raw)


def _block(value: float, kind: str) -> dict[str, float | int]:
    if kind == "mse":
        return {"sse": value, "n": 1}
    return {
        "weighted_excess_sum_c_steps": value,
        "age_sum": value,
        "observed": 1,
    }


def _fake_row(arm: str, seed: int, value: float) -> dict[str, object]:
    work = {axis: 100.0 for axis in WORK_AXES}
    teacher = arm in TEACHER_MODES
    budget = None if not teacher else {
        "expected_path_work": 90.0,
        "envelope_expected_path_work": 100.0,
        "requested_network_reports": 10,
        "envelope_network_reports": 10,
        "every_step_count_and_work_within_envelope": True,
        "stepwise_delivery_sha256": "1" * 64,
        "stepwise_transport_sha256": "2" * 64,
        "prediction_replay_max_abs_error": (
            None if arm == "modeled_no_feedback_dynamic" else 0.0
        ),
        "exact_batch_replay_verified": True,
    }
    return {
        "arm_id": arm,
        "transport_seed": seed,
        "privileged": teacher,
        "admission_eligible": not teacher,
        "full_mse": value,
        "q90_age_weighted_excess_c_steps": value,
        "q90_mean_material_age_all_observed_steps": value,
        "mse_blocks": [_block(value, "mse") for _ in range(21)],
        "q90_blocks": [_block(value, "q90") for _ in range(21)],
        "work": work,
        "expected_budget": budget,
    }


def _passing_rows() -> list[dict[str, object]]:
    levels = {
        CONTROL_IDS[0]: 12.0,
        CONTROL_IDS[1]: 10.0,
        "modeled_no_feedback_dynamic": 8.0,
        "exact_receipt_dynamic": 5.0,
        "exact_receipt_coverage": 4.0,
    }
    return [
        _fake_row(arm, seed, value)
        for seed in range(2026090401, 2026090409)
        for arm, value in levels.items()
    ]


def test_evaluation_separates_teacher_opportunity_from_receipt_value() -> None:
    config = load_dynamic_teacher_config(CONFIG)
    evaluation = _evaluate(_passing_rows(), config)

    assert evaluation["exact_receiver_state_opportunity_supported"]
    assert evaluation["receipt_information_qualification"]["passes"]
    assert evaluation["paid_feedback_pilot_supported"]
    assert evaluation["decision"] == (
        "INTEL_EXACT_RECEIVER_STATE_CEILING_SUPPORTS_PAID_FEEDBACK_PILOT"
    )


def test_evaluation_rejects_receipt_claim_when_matched_comparison_fails() -> None:
    config = load_dynamic_teacher_config(CONFIG)
    rows = _passing_rows()
    for row in rows:
        if row["arm_id"] == "exact_receipt_dynamic":
            row["full_mse"] = 9.0
            row["q90_age_weighted_excess_c_steps"] = 9.0
            row["q90_mean_material_age_all_observed_steps"] = 9.0
            row["mse_blocks"] = [_block(9.0, "mse") for _ in range(21)]
            row["q90_blocks"] = [_block(9.0, "q90") for _ in range(21)]
    evaluation = _evaluate(rows, config)

    assert not evaluation["receipt_information_qualification"]["passes"]
    assert not evaluation["paid_feedback_pilot_supported"]
    assert evaluation["exact_receiver_state_opportunity_supported"]


def test_evaluation_rejects_duplicate_seed_and_budget_poison() -> None:
    config = load_dynamic_teacher_config(CONFIG)
    duplicated = _passing_rows()
    duplicated[-1] = copy.deepcopy(duplicated[-2])
    with pytest.raises(ValueError, match="roster"):
        _evaluate(duplicated, config)

    poisoned = _passing_rows()
    next(row for row in poisoned if row["arm_id"] == "exact_receipt_dynamic")[
        "expected_budget"
    ]["every_step_count_and_work_within_envelope"] = False
    with pytest.raises(ValueError, match="budget or replay"):
        _evaluate(poisoned, config)


def test_dry_run_does_not_open_source_or_write_output() -> None:
    output = ROOT / "outputs/p1r_intel/intel_dynamic_receiver_teacher_v1.json"
    before = output.exists()
    completed = subprocess.run(
        [sys.executable, "scripts/data/run_intel_dynamic_receiver_teacher.py", "--dry-run"],
        cwd=ROOT,
        check=True,
        text=True,
        capture_output=True,
    )
    row = json.loads(completed.stdout)

    assert row == {
        "design_only": True,
        "hardware": False,
        "opens_consumed_audit": False,
        "opens_source": False,
        "privileged_teacher": True,
        "ready": True,
        "scientific_run": False,
        "transport_rows": 40,
        "writes_output": False,
    }
    assert output.exists() is before
