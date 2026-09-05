from __future__ import annotations

import copy
import json
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

from autorole.data.intel_dynamic_receiver_teacher_experiment import CONTROL_IDS
from autorole.data.intel_paid_delivery_receipt import (
    PAID_RECEIPT_MODES,
    RECEIPT_SCORE_OBJECTIVES,
)
from autorole.data.intel_paid_delivery_receipt_experiment import (
    ARM_IDS,
    RECEIPT_ARM_IDS,
    _evaluate,
    canonical_config_sha256,
    load_paid_receipt_config,
    load_paid_receipt_config_bytes,
    receipt_arm_id,
)
from autorole.data.intel_selector_decoder_attribution import WORK_AXES


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/intel_paid_delivery_receipt_v1.yaml"


def test_config_freezes_paid_receipt_factorial_and_consumed_boundary() -> None:
    config = load_paid_receipt_config(CONFIG)

    assert config["matrix"]["receipt_modes"] == list(PAID_RECEIPT_MODES)
    assert config["matrix"]["score_objectives"] == list(RECEIPT_SCORE_OBJECTIVES)
    assert config["matrix"]["aggregate_iid_rows"] == 64
    assert config["protocol"]["receipt_payload_bytes"] == 4
    assert config["protocol"]["receipt_visibility"] == "next_ordinal_only"
    assert config["boundaries"]["mechanism_select_is_already_consumed_design_data"]
    assert config["inputs"]["forbidden_intervals"] == ["consumed_audit"]
    assert len(canonical_config_sha256(config)) == 64


@pytest.mark.parametrize(
    ("path", "value"),
    (
        (("matrix", "score_objectives"), ["material"]),
        (("protocol", "receipt_visibility"), "same_ordinal"),
        (("protocol", "receipt_generation"), "selected_only"),
        (("protocol", "no_stop_and_wait"), False),
        (("inputs", "scored_interval"), "consumed_audit"),
        (("decision", "minimum_exact_gap_recovery_fraction"), 0.1),
        (("boundaries", "per_hop_ack_never_updates_application_receiver_state"), False),
    ),
)
def test_config_mutations_fail_closed(path: tuple[str, str], value: object) -> None:
    config = copy.deepcopy(load_paid_receipt_config(CONFIG))
    config[path[0]][path[1]] = value
    with pytest.raises(ValueError, match="boundary"):
        load_paid_receipt_config_bytes(
            yaml.safe_dump(config, sort_keys=False).encode(),
        )


def _block(value: float, kind: str) -> dict[str, float | int]:
    if kind == "mse":
        return {"sse": value, "n": 1}
    return {
        "weighted_excess_sum_c_steps": value,
        "age_sum": value,
        "observed": 1,
    }


def _budget(objective: str, mode: str) -> dict[str, object]:
    return {
        "mode": mode,
        "score_objective": objective,
        "expected_path_work": 90.0,
        "envelope_expected_path_work": 100.0,
        "measurement_requested_network_reports": 10,
        "generated_receipts": 6,
        "source_visible_receipts": 3,
        "belief_state_sha256": "1" * 64,
        "stepwise_transport_sha256": "2" * 64,
        "every_step_count_and_work_within_envelope": True,
        "exact_forward_replay_verified": True,
    }


def _fake_row(
    arm: str, seed: int, value: float, work_value: float,
) -> dict[str, object]:
    receipt = arm in RECEIPT_ARM_IDS
    budget = None
    if receipt:
        objective = next(row for row in RECEIPT_SCORE_OBJECTIVES if f"_{row}_" in arm)
        mode = next(row for row in PAID_RECEIPT_MODES if row in arm)
        budget = _budget(objective, mode)
    return {
        "arm_id": arm,
        "transport_seed": seed,
        "privileged": receipt,
        "admission_eligible": not receipt,
        "full_mse": value,
        "q90_age_weighted_excess_c_steps": value,
        "q90_mean_material_age_all_observed_steps": value,
        "mse_blocks": [_block(value, "mse") for _ in range(21)],
        "q90_blocks": [_block(value, "q90") for _ in range(21)],
        "work": {axis: work_value for axis in WORK_AXES},
        "expected_budget": budget,
    }


def _rows(*, dense_work: float = 90.0, visible_value: float = 5.0):
    levels = {CONTROL_IDS[0]: 12.0, CONTROL_IDS[1]: 10.0}
    for objective in RECEIPT_SCORE_OBJECTIVES:
        levels[receipt_arm_id(objective, "paid_receipt_ignored")] = 8.0
        levels[receipt_arm_id(objective, "paid_receipt_visible")] = visible_value
    return [
        _fake_row(
            arm, seed, value,
            100.0 if arm == CONTROL_IDS[1] else (
                110.0 if arm == CONTROL_IDS[0] else dense_work
            ),
        )
        for seed in range(2026090401, 2026090409)
        for arm, value in levels.items()
    ]


def test_evaluation_requires_information_recovery_and_whole_system_work() -> None:
    evaluation = _evaluate(_rows(), load_paid_receipt_config(CONFIG))

    assert evaluation["core_receipt_information_signal"]
    assert evaluation["minimum_exact_gap_recovery_met"]
    assert evaluation["whole_system_candidate_supported"]
    assert all(
        row["passes"] for row in evaluation["information_qualifications"].values()
    )
    assert evaluation["decision"] == (
        "PAID_RECEIPT_SCALAR_ROUTE_SUPPORTS_DISTRIBUTED_SUCCESSOR"
    )


def test_dense_work_rejects_system_route_without_erasing_information_signal() -> None:
    evaluation = _evaluate(
        _rows(dense_work=150.0), load_paid_receipt_config(CONFIG),
    )

    assert evaluation["core_receipt_information_signal"]
    assert evaluation["minimum_exact_gap_recovery_met"]
    assert not evaluation["whole_system_candidate_supported"]
    assert evaluation["decision"] == (
        "RECEIPT_INFORMATION_SIGNAL_BUT_DENSE_SCALAR_ROUTE_REJECTED"
    )


def test_weak_receipt_effect_is_not_promoted() -> None:
    evaluation = _evaluate(
        _rows(visible_value=7.5), load_paid_receipt_config(CONFIG),
    )

    assert not evaluation["core_receipt_information_signal"]
    assert not evaluation["minimum_exact_gap_recovery_met"]
    assert not evaluation["whole_system_candidate_supported"]
    assert evaluation["decision"] == "PAID_RECEIPT_SCALAR_INFORMATION_ROUTE_NOT_SUPPORTED"


def test_row_roster_and_budget_poison_fail_closed() -> None:
    config = load_paid_receipt_config(CONFIG)
    duplicated = _rows()
    duplicated[-1] = copy.deepcopy(duplicated[-2])
    with pytest.raises(ValueError, match="roster"):
        _evaluate(duplicated, config)

    poisoned = _rows()
    next(row for row in poisoned if row["arm_id"] in RECEIPT_ARM_IDS)[
        "expected_budget"
    ]["exact_forward_replay_verified"] = False
    with pytest.raises(ValueError, match="budget"):
        _evaluate(poisoned, config)


def test_dry_run_is_source_and_write_free() -> None:
    output = ROOT / "outputs/p1r_intel/intel_paid_delivery_receipt_v1.json"
    before = output.exists()
    completed = subprocess.run(
        [sys.executable, "scripts/data/run_intel_paid_delivery_receipt.py", "--dry-run"],
        cwd=ROOT, check=True, text=True, capture_output=True,
    )

    assert json.loads(completed.stdout) == {
        "dense_paid_receipt": True,
        "design_only": True,
        "hardware": False,
        "opens_consumed_audit": False,
        "opens_source": False,
        "privileged_global_admission": True,
        "ready": True,
        "scientific_run": False,
        "transport_rows": 64,
        "writes_output": False,
    }
    assert output.exists() is before


def test_arm_roster_is_exact_and_unique() -> None:
    assert len(ARM_IDS) == 8
    assert len(set(ARM_IDS)) == len(ARM_IDS)
