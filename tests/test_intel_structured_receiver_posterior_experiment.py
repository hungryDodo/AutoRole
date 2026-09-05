from __future__ import annotations

import copy
import json
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

from autorole.data.intel_selector_decoder_attribution import WORK_AXES
from autorole.data.intel_structured_receiver_posterior_experiment import (
    ARM_IDS,
    CONTROL_ID,
    STRUCTURED_ARM_IDS,
    TEACHER_MODES,
    _evaluate,
    canonical_config_sha256,
    load_structured_posterior_config,
    load_structured_posterior_config_bytes,
    structured_arm_id,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/intel_structured_receiver_posterior_v1.yaml"


def test_config_freezes_structured_posterior_matrix_and_boundary() -> None:
    config = load_structured_posterior_config(CONFIG)

    assert config["matrix"]["posterior_component_counts"] == [1, 8]
    assert config["matrix"]["receipt_modes"] == [
        "paid_receipt_ignored", "paid_receipt_visible",
    ]
    assert config["matrix"]["aggregate_iid_rows"] == 56
    assert config["inputs"]["scored_interval"] == "mechanism_select"
    assert config["inputs"]["forbidden_intervals"] == ["consumed_audit"]
    assert config["boundaries"]["joint_posterior_is_bounded_approximation_not_exact_filter"]
    assert len(canonical_config_sha256(config)) == 64


@pytest.mark.parametrize(
    ("section", "field", "value"),
    (
        ("matrix", "posterior_component_counts", [1, 4, 8]),
        ("matrix", "receipt_modes", ["paid_receipt_visible"]),
        ("posterior", "reduction", "keep_top_only"),
        ("inputs", "scored_interval", "consumed_audit"),
        ("decision", "minimum_exact_gap_recovery_fraction", 0.25),
        ("boundaries", "same_step_transport_outcomes_never_change_current_actions", False),
    ),
)
def test_config_mutations_fail_closed(section: str, field: str, value: object) -> None:
    config = copy.deepcopy(load_structured_posterior_config(CONFIG))
    config[section][field] = value
    with pytest.raises(ValueError, match="boundary"):
        load_structured_posterior_config_bytes(
            yaml.safe_dump(config, sort_keys=False).encode(),
        )


def _block(value: float, kind: str) -> dict[str, float | int]:
    if kind == "mse":
        return {"sse": value, "n": 1}
    return {"weighted_excess_sum_c_steps": value, "age_sum": value, "observed": 1}


def _teacher_budget(arm: str) -> dict[str, object]:
    return {
        "kind": "privileged_teacher",
        "expected_path_work": 90.0,
        "envelope_expected_path_work": 100.0,
        "requested_network_reports": 10,
        "envelope_network_reports": 10,
        "every_step_count_and_work_within_envelope": True,
        "exact_batch_replay_verified": True,
        "stepwise_delivery_sha256": "1" * 64,
        "stepwise_transport_sha256": "2" * 64,
        "prediction_replay_max_abs_error": (
            None if arm == TEACHER_MODES[0] else 0.0
        ),
    }


def _structured_budget(arm: str) -> dict[str, object]:
    components = 1 if arm.startswith("joint_posterior_m1_") else 8
    mode = "paid_receipt_visible" if "visible" in arm else "paid_receipt_ignored"
    return {
        "kind": "structured_paid_receipt",
        "receipt_mode": mode,
        "maximum_components": components,
        "maximum_components_observed": components,
        "expected_path_work": 90.0,
        "envelope_expected_path_work": 100.0,
        "measurement_requested_network_reports": 10,
        "generated_receipts": 8,
        "source_visible_receipts": 4,
        "posterior_state_sha256": "3" * 64,
        "stepwise_transport_sha256": "4" * 64,
        "every_step_count_and_work_within_envelope": True,
        "exact_forward_replay_verified": True,
    }


def _fake_row(arm: str, seed: int, value: float, work: float) -> dict[str, object]:
    privileged = arm != CONTROL_ID
    if arm in TEACHER_MODES:
        budget = _teacher_budget(arm)
    elif arm in STRUCTURED_ARM_IDS:
        budget = _structured_budget(arm)
    else:
        budget = None
    return {
        "arm_id": arm,
        "transport_seed": seed,
        "privileged": privileged,
        "admission_eligible": not privileged,
        "full_mse": value,
        "q90_age_weighted_excess_c_steps": value,
        "q90_mean_material_age_all_observed_steps": value,
        "mse_blocks": [_block(value, "mse") for _ in range(21)],
        "q90_blocks": [_block(value, "q90") for _ in range(21)],
        "work": {axis: work for axis in WORK_AXES},
        "expected_budget": budget,
    }


def _rows(*, structured_work: float = 90.0) -> list[dict[str, object]]:
    values = {
        CONTROL_ID: 10.0,
        TEACHER_MODES[0]: 8.0,
        TEACHER_MODES[1]: 2.0,
        structured_arm_id(1, "paid_receipt_ignored"): 6.0,
        structured_arm_id(1, "paid_receipt_visible"): 5.5,
        structured_arm_id(8, "paid_receipt_ignored"): 5.0,
        structured_arm_id(8, "paid_receipt_visible"): 4.0,
    }
    return [
        _fake_row(
            arm, seed, value,
            100.0 if arm == CONTROL_ID else (
                structured_work if arm in STRUCTURED_ARM_IDS else 90.0
            ),
        )
        for seed in range(2026090401, 2026090409)
        for arm, value in values.items()
    ]


def test_evaluation_separates_representation_information_and_system_gates() -> None:
    evaluation = _evaluate(_rows(), load_structured_posterior_config(CONFIG))

    assert not evaluation["qualifications"]["1"]["passes"]
    assert evaluation["qualifications"]["8"]["passes"]
    assert evaluation["whole_system_candidate_supported"]
    assert evaluation["decision"] == "STRUCTURED_JOINT_POSTERIOR_SYSTEM_CANDIDATE_SUPPORTED"
    assert evaluation["eight_vs_one_visible_representation"]["metrics"][
        "q90_weighted"
    ]["relative_gain"] > 0.0


def test_dense_work_keeps_information_result_but_rejects_system_route() -> None:
    evaluation = _evaluate(
        _rows(structured_work=150.0), load_structured_posterior_config(CONFIG),
    )

    assert evaluation["qualifications"]["8"]["passes"]
    assert not evaluation["whole_system_candidate_supported"]
    assert evaluation["decision"] == (
        "STRUCTURED_JOINT_POSTERIOR_SUPPORTS_DISTILLATION_NOT_SYSTEM"
    )


def test_row_roster_and_replay_poison_fail_closed() -> None:
    config = load_structured_posterior_config(CONFIG)
    duplicated = _rows()
    duplicated[-1] = copy.deepcopy(duplicated[-2])
    with pytest.raises(ValueError, match="roster"):
        _evaluate(duplicated, config)

    poisoned = _rows()
    next(row for row in poisoned if row["arm_id"] in STRUCTURED_ARM_IDS)[
        "expected_budget"
    ]["exact_forward_replay_verified"] = False
    with pytest.raises(ValueError, match="receipt evidence"):
        _evaluate(poisoned, config)


def test_dry_run_is_source_and_write_free() -> None:
    output = ROOT / "outputs/p1r_intel/intel_structured_receiver_posterior_v1.json"
    before = output.exists()
    completed = subprocess.run(
        [
            sys.executable,
            "scripts/data/run_intel_structured_receiver_posterior.py",
            "--dry-run",
        ],
        cwd=ROOT, check=True, text=True, capture_output=True,
    )

    assert json.loads(completed.stdout) == {
        "component_counts": [1, 8],
        "design_only": True,
        "hardware": False,
        "opens_consumed_audit": False,
        "opens_source": False,
        "privileged_global_admission": True,
        "ready": True,
        "scientific_run": False,
        "transport_rows": 56,
        "writes_output": False,
    }
    assert output.exists() is before


def test_arm_roster_is_exact_and_unique() -> None:
    assert len(ARM_IDS) == 7
    assert len(set(ARM_IDS)) == len(ARM_IDS)

