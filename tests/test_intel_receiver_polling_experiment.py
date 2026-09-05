from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import pytest

from autorole.data.intel_dynamic_receiver_teacher_experiment import (
    CONTROL_IDS,
    PRIMARY_WORK_AXES,
)
from autorole.data.intel_receiver_polling_experiment import (
    _arm_specs,
    _evaluate,
    canonical_config_sha256,
    load_receiver_polling_config,
    load_receiver_polling_config_bytes,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/intel_receiver_polling_v1.yaml"


def test_receiver_polling_config_freezes_schedule_before_sense_matrix() -> None:
    config = load_receiver_polling_config(CONFIG)
    specs = _arm_specs(config)

    assert canonical_config_sha256(config) == (
        "186f8de7056c9e43ae2fdae2d3c9867f95ffa45600227905485481dee703ba89"
    )
    assert len(specs) == 8
    assert {row["budget_count"] for row in specs} == {3, 4}
    assert {row["lease_steps"] for row in specs} == {1, 2, 4}
    assert config["polling"]["schedule_cut"] == (
        "before_current_remote_sensing_and_availability"
    )
    assert not config["polling"]["current_remote_values_visible"]
    assert not config["polling"]["current_remote_availability_visible"]
    assert not config["polling"]["dynamic_grant_transported_and_charged"]
    assert not config["polling"]["admission_eligible"]
    assert config["boundaries"]["no_consumed_audit_or_indoor_lab2_values"]


@pytest.mark.parametrize(
    ("path", "value"),
    (
        (("polling", "current_remote_values_visible"), True),
        (("polling", "dynamic_grant_transported_and_charged"), True),
        (("matrix", "aggregate_iid_rows"), 79),
        (("decision", "maximum_sensing_ratio_vs_incumbent"), .31),
    ),
)
def test_receiver_polling_config_rejects_boundary_mutation(path, value) -> None:
    config = load_receiver_polling_config(CONFIG)
    changed = deepcopy(config)
    changed[path[0]][path[1]] = value

    with pytest.raises(ValueError, match="boundary changed"):
        load_receiver_polling_config_bytes(
            json.dumps(changed, sort_keys=True).encode()
        )


def _row(arm: str, seed: int, *, mse: float, q90: float, age: float) -> dict:
    polling = arm not in CONTROL_IDS
    return {
        "arm_id": arm,
        "transport_seed": seed,
        "privileged": polling,
        "admission_eligible": not polling,
        "polling": ({"grant_charged": False, "schedule_before_sense": True}
                    if polling else None),
        "full_mse": mse,
        "q90_age_weighted_excess_c_steps": q90,
        "q90_mean_material_age_all_observed_steps": age,
        "mse_blocks": [{"sse": mse, "n": 1} for _ in range(21)],
        "q90_blocks": [{"weighted_excess_sum_c_steps": q90, "age_sum": age,
                         "observed": 1} for _ in range(21)],
        "work": {axis: 100.0 for axis in PRIMARY_WORK_AXES},
        "sensing_attempts": 300.0 if polling else 1000.0,
        "role_updates": 50.0 if polling else 0.0,
        "role_transitions": 100.0 if polling else 0.0,
    }


def test_evaluator_requires_whole_polling_arm_and_separate_sensing_gate() -> None:
    config = load_receiver_polling_config(CONFIG)
    arms = CONTROL_IDS + tuple(row["id"] for row in _arm_specs(config))
    candidate = config["decision"]["candidate"]
    matched = config["decision"]["matched_sensing_reference"]
    incumbent = config["decision"]["incumbent_task_reference"]
    rows = []
    for seed in config["matrix"]["transport_seeds"]:
        for arm in arms:
            metrics = (1.0, 1.0, 1.0)
            if arm == matched:
                metrics = (1.2, 1.4, 1.3)
            elif arm == incumbent:
                metrics = (1.0, 1.3, 1.2)
            elif arm == candidate:
                metrics = (.98, .8, .9)
            rows.append(_row(arm, seed, mse=metrics[0], q90=metrics[1], age=metrics[2]))

    evaluation = _evaluate(rows, config)

    assert evaluation["passes"]
    assert evaluation["matched_sensing_qualification"]["passes"]
    assert evaluation["incumbent_qualification"]["passes"]
    assert evaluation["sensing_ratio_vs_incumbent"] == pytest.approx(.3)
    assert evaluation["decision"].endswith("SUPPORTS_PAID_GRANT_PILOT")

    poisoned = deepcopy(rows)
    next(row for row in poisoned if row["arm_id"] == candidate)["polling"][
        "grant_charged"
    ] = True
    with pytest.raises(ValueError, match="eligibility"):
        _evaluate(poisoned, config)


def test_receiver_polling_cli_dry_run_is_source_and_write_free() -> None:
    output = ROOT / "outputs/p1r_intel/intel_receiver_polling_v1.json"
    before = output.exists()
    completed = subprocess.run(
        [sys.executable, "scripts/data/run_intel_receiver_polling.py", "--dry-run"],
        cwd=ROOT, text=True, capture_output=True, check=True,
    )
    value = json.loads(completed.stdout)

    assert value == {
        "design_only": True,
        "downstream_grant_charged": False,
        "hardware": False,
        "opens_consumed_audit": False,
        "opens_source": False,
        "polling_rows": 80,
        "ready": True,
        "scientific_run": False,
        "writes_output": False,
    }
    assert output.exists() is before


def test_retained_result_if_present_matches_frozen_decision_boundary() -> None:
    output = ROOT / "outputs/p1r_intel/intel_receiver_polling_v1.json"
    if not output.exists():
        pytest.skip("bounded receiver-polling result has not been materialized")
    value = json.loads(output.read_text())

    assert value["schema"] == "autorole.intel_receiver_polling_result.v1"
    assert len(value["rows"]) == 80
    assert value["evaluation"]["all_polling_arms_remain_admission_ineligible"]
    assert all(
        row["polling"] is None or not row["polling"]["grant_charged"]
        for row in value["rows"]
    )
