from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest

from autorole.data import intel_dynamic_receiver_delay_experiment as delay_experiment
from autorole.data import intel_dynamic_receiver_teacher_experiment as teacher_experiment

from autorole.data.intel_dynamic_receiver_delay_experiment import (
    ARM_IDS,
    DELAY_ARM_IDS,
    MODELED_CONTROL,
    _evaluate,
    canonical_config_sha256,
    load_receiver_delay_config,
    load_receiver_delay_config_bytes,
)
from autorole.data.intel_dynamic_receiver_teacher_experiment import CONTROL_IDS, WORK_AXES


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/intel_dynamic_receiver_delay_v1.yaml"


def test_shared_qualification_identity_and_inclusive_boundaries() -> None:
    assert delay_experiment._qualifies is teacher_experiment._qualifies
    config = {"decision": {"minimum_primary_gain": 0.1, "minimum_positive_seeds_of_8": 4,
                           "minimum_positive_blocks_of_21": 7}}
    metrics = {"q90_weighted": {"relative_gain": 0.1, "positive_seeds": 4,
                               "seed_bootstrap_95": [0.01, 0.2], "positive_time_blocks": 7},
               "mean_age": {"relative_gain": 0.0}, "full_mse": {"relative_gain": 0.0}}
    assert delay_experiment._qualifies({"metrics": metrics}, config)["passes"]
    metrics["q90_weighted"]["seed_bootstrap_95"][0] = 0.0
    checks = delay_experiment._qualifies({"metrics": metrics}, config)
    assert not checks["positive_bootstrap_lower"] and not checks["passes"]


def test_config_freezes_delay_curve_and_parent_parity() -> None:
    config = load_receiver_delay_config(CONFIG)

    assert config["matrix"]["receipt_delay_steps"] == [1, 4, 8]
    assert config["matrix"]["aggregate_iid_rows"] == 48
    assert len(config["inputs"]["expected_delay_one_action_sha256"]) == 8
    assert config["delay_teacher"]["physical_feedback_modeled_or_charged"] is False
    assert config["boundaries"]["every_delay_is_a_separate_closed_loop_action_and_transport_arm"]
    assert config["inputs"]["scored_interval"] == "mechanism_select"
    assert config["inputs"]["forbidden_intervals"] == ["consumed_audit"]
    assert len(canonical_config_sha256(config)) == 64


@pytest.mark.parametrize(
    ("section", "field", "value"),
    (
        ("matrix", "receipt_delay_steps", [1, 2, 4]),
        ("matrix", "aggregate_iid_rows", 40),
        ("delay_teacher", "physical_feedback_modeled_or_charged", True),
        ("delay_teacher", "same_cut_global_current_values_visible", False),
        ("inputs", "scored_interval", "consumed_audit"),
        ("decision", "minimum_exact_gap_recovery_fraction", 0.10),
    ),
)
def test_config_mutations_fail_closed(section: str, field: str, value: object) -> None:
    import yaml

    config = copy.deepcopy(load_receiver_delay_config(CONFIG))
    config[section][field] = value
    with pytest.raises(ValueError, match="boundary"):
        load_receiver_delay_config_bytes(yaml.safe_dump(config, sort_keys=False).encode())


def _block(value: float, kind: str) -> dict[str, float | int]:
    if kind == "mse":
        return {"sse": value, "n": 1}
    return {"weighted_excess_sum_c_steps": value, "age_sum": value, "observed": 1}


def _fake_row(arm: str, seed: int, value: float) -> dict[str, object]:
    teacher = arm not in CONTROL_IDS
    delay = next((delay for delay, name in DELAY_ARM_IDS.items() if name == arm), None)
    prediction = None if arm == MODELED_CONTROL else 0.0
    budget = None if not teacher else {
        "receipt_delay_steps": delay,
        "physical_feedback_charged": False,
        "expected_path_work": 90.0,
        "envelope_expected_path_work": 100.0,
        "requested_network_reports": 10,
        "envelope_network_reports": 10,
        "every_step_count_and_work_within_envelope": True,
        "stepwise_delivery_sha256": "1" * 64,
        "stepwise_transport_sha256": "2" * 64,
        "prediction_replay_max_abs_error": prediction,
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
        "work": {axis: 100.0 for axis in WORK_AXES},
        "expected_budget": budget,
    }


def _passing_rows() -> list[dict[str, object]]:
    levels = {
        CONTROL_IDS[0]: 12.0,
        CONTROL_IDS[1]: 10.0,
        MODELED_CONTROL: 8.0,
        DELAY_ARM_IDS[1]: 4.0,
        DELAY_ARM_IDS[4]: 5.0,
        DELAY_ARM_IDS[8]: 9.0,
    }
    return [
        _fake_row(arm, seed, levels[arm])
        for seed in range(2026090401, 2026090409)
        for arm in ARM_IDS
    ]


def test_evaluation_selects_highest_robust_multi_step_delay() -> None:
    evaluation = _evaluate(_passing_rows(), load_receiver_delay_config(CONFIG))

    assert evaluation["decision"] == "INTEL_RECEIVER_STATE_VALUE_SURVIVES_MULTI_STEP_DELAY"
    assert evaluation["highest_supported_batched_delay_steps"] == 4
    assert evaluation["delay_qualifications"]["4"]["passes"]
    assert evaluation["q90_exact_gap_recovery"]["4"]["exact_gap_recovery_fraction"] == 0.75
    assert not evaluation["delay_qualifications"]["8"]["passes"]


def test_evaluation_distinguishes_low_delay_only_from_no_signal() -> None:
    config = load_receiver_delay_config(CONFIG)
    rows = _passing_rows()
    for row in rows:
        if row["arm_id"] in (DELAY_ARM_IDS[4], DELAY_ARM_IDS[8]):
            row["full_mse"] = 9.0
            row["q90_age_weighted_excess_c_steps"] = 9.0
            row["q90_mean_material_age_all_observed_steps"] = 9.0
            row["mse_blocks"] = [_block(9.0, "mse") for _ in range(21)]
            row["q90_blocks"] = [_block(9.0, "q90") for _ in range(21)]
    evaluation = _evaluate(rows, config)

    assert evaluation["decision"] == "INTEL_RECEIVER_STATE_VALUE_REQUIRES_LOW_DELAY_FEEDBACK"
    assert evaluation["highest_supported_batched_delay_steps"] is None


def test_evaluation_rejects_duplicate_rows_and_budget_poison() -> None:
    config = load_receiver_delay_config(CONFIG)
    duplicated = _passing_rows()
    duplicated[-1] = copy.deepcopy(duplicated[-2])
    with pytest.raises(ValueError, match="roster"):
        _evaluate(duplicated, config)

    poisoned = _passing_rows()
    next(row for row in poisoned if row["arm_id"] == DELAY_ARM_IDS[4])[
        "expected_budget"
    ]["physical_feedback_charged"] = True
    with pytest.raises(ValueError, match="budget or replay"):
        _evaluate(poisoned, config)


def test_dry_run_does_not_open_source_or_write_output() -> None:
    output = ROOT / "outputs/p1r_intel/intel_dynamic_receiver_delay_v1.json"
    before = output.exists()
    completed = subprocess.run(
        [sys.executable, "scripts/data/run_intel_dynamic_receiver_delay.py", "--dry-run"],
        cwd=ROOT, check=True, text=True, capture_output=True,
    )

    assert json.loads(completed.stdout) == {
        "design_only": True,
        "hardware": False,
        "opens_consumed_audit": False,
        "opens_source": False,
        "physical_feedback_charged": False,
        "privileged_delay_curve": True,
        "ready": True,
        "scientific_run": False,
        "transport_rows": 48,
        "writes_output": False,
    }
    assert output.exists() is before


def test_actual_entry_resolves_data_root_with_supported_interface(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    path = ROOT / "scripts/data/run_intel_dynamic_receiver_delay.py"
    spec = importlib.util.spec_from_file_location("receiver_delay_runner_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    seen = []

    def resolve(value):
        seen.append(value)
        return tmp_path

    monkeypatch.setattr(module, "resolve_data_root", resolve)
    monkeypatch.setattr(module, "run", lambda config, root: {"decision": "TEST", "rows": []})

    assert module.main(["--actual", "--data-root", str(tmp_path)]) == 0
    assert seen == [Path(tmp_path)]
    assert json.loads(capsys.readouterr().out)["decision"] == "TEST"
