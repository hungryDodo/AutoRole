from __future__ import annotations

import copy
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from autorole.data.exathlon import ExathlonCase, ExathlonData, ExathlonInterval
from autorole.data.exathlon_held_calibration import (
    _gate,
    run_exathlon_held_calibration_evaluation,
)
from autorole.data.exathlon_held_calibration_config import (
    ARM_IDS,
    CASE_IDS,
    CONFIG_SHA256,
    EXPECTED_BLOBS,
    TRACES,
    load_exathlon_held_calibration_config,
    load_exathlon_held_calibration_config_text,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/exathlon_cpu_contention_held_value_evaluation.yaml"


def _config() -> dict:
    return load_exathlon_held_calibration_config(CONFIG)


def _case(case_id: str, *, target_node: int, phase: float) -> ExathlonCase:
    timestamps = np.arange(1200, dtype=np.int64)
    cpu = np.empty((1200, 4), dtype=np.float64)
    for node in range(4):
        cpu[:, node] = 78.0 + node + 0.5 * np.sin(np.arange(1200) / (19.0 + node) + phase)
    cpu[500:650, target_node] -= 58.0
    cpu[850:950, (target_node + 1) % 4] -= 50.0
    commissioning = timestamps < 60
    target = ((timestamps >= 500) & (timestamps <= 649)) | (
        (timestamps >= 850) & (timestamps <= 949)
    )
    unknown = (timestamps >= 250) & (timestamps <= 260)
    evaluation = ~commissioning & ~unknown
    return ExathlonCase(
        case_id=case_id,
        trace_name=f"fixture_{case_id}",
        timestamps_s=timestamps,
        cpu_idle_percent=cpu,
        commissioning_mask=commissioning,
        target_mask=target,
        unknown_mask=unknown,
        evaluation_mask=evaluation,
        target_intervals=(
            ExathlonInterval("cpu_contention", 500, 649),
            ExathlonInterval("cpu_contention", 850, 949),
        ),
        archive_sha256=str(target_node) * 64,
        missing_sentinel_count=0,
        timestamp_gap_count=0,
    )


def _data() -> ExathlonData:
    return ExathlonData(
        tuple(
            _case(case_id, target_node=index % 4, phase=0.1 * index)
            for index, case_id in enumerate(CASE_IDS)
        ),
        {"source_page": "fixture"},
    )


def test_config_freezes_selected_pair_arms_and_unopened_blob_identities() -> None:
    config = _config()

    assert CONFIG_SHA256 == "4658d395053945cc80b406e00086696d07986ebbcbc402bd6028fa139010c587"
    assert tuple(row["case_id"] for row in config["cases"]) == CASE_IDS
    assert tuple(row["trace"] for row in config["cases"]) == TRACES
    assert tuple(
        (row["archive_bytes"], row["archive_git_blob_sha1"]) for row in config["cases"]
    ) == EXPECTED_BLOBS
    assert tuple(row["arm_id"] for row in config["arms"]) == ARM_IDS
    assert config["parent"]["selected_representation"] == "causal_ewma_low_idle_alpha010"
    assert config["parent"]["selected_mechanism"] == "stochastic_system_max_q99_eta005"
    assert config["boundaries"][
        "method_arms_parameters_cases_intervals_and_gate_were_frozen_before_archive_values"
    ]
    assert config["infrastructure_repair"]["labels_or_arm_outputs_used_to_choose_repair"] is False


def test_config_rejects_any_postfreeze_identity_or_gate_mutation() -> None:
    text = CONFIG.read_text(encoding="utf-8")
    for changed in (
        text.replace("81666949", "81666948", 1),
        text.replace("18a5bfc0", "28a5bfc0", 1),
        text.replace("minimum_candidate_casewise_whole_arm_wins: 3", "minimum_candidate_casewise_whole_arm_wins: 2", 1),
    ):
        with pytest.raises(ValueError, match="config bytes changed"):
            load_exathlon_held_calibration_config_text(changed)


def test_evaluation_retains_every_case_arm_interval_and_time_block() -> None:
    result = run_exathlon_held_calibration_evaluation(_data(), _config())

    assert len(result["case_profiles"]) == 4
    assert len(result["case_rows"]) == 4 * 9
    assert len(result["aggregate_rows"]) == 9
    assert len(result["time_block_rows"]) == 4 * 9 * 4
    assert len(result["mechanism_diagnostics"]) == 4 * 9
    assert {
        (row["case_id"], row["arm_id"]) for row in result["case_rows"]
    } == {(case_id, arm_id) for case_id in CASE_IDS for arm_id in ARM_IDS}
    assert all(profile["target_intervals"] == 2 for profile in result["case_profiles"])
    assert all("node_false_positive_rate" in row for row in result["case_rows"])


def test_gate_requires_whole_arm_reference_and_representation_checks() -> None:
    config = _config()
    result = run_exathlon_held_calibration_evaluation(_data(), config)
    rows = copy.deepcopy(result["case_rows"])
    aggregates = copy.deepcopy(result["aggregate_rows"])
    candidate_case = next(row for row in rows if row["arm_id"] == ARM_IDS[0])
    reference_case = next(
        row
        for row in rows
        if row["arm_id"] == "control_ewma_system_rolling"
        and row["case_id"] == candidate_case["case_id"]
    )
    candidate_case["system_auprc"] = reference_case["system_auprc"] - 1e-3
    rebuilt = _gate(rows, aggregates, config)

    poisoned = next(
        row for row in rebuilt["case_comparisons"] if row["case_id"] == candidate_case["case_id"]
    )
    assert not poisoned["whole_arm_win"]


def test_future_value_change_cannot_modify_prior_held_rows() -> None:
    config = _config()
    original = _data()
    changed_cases = list(original.cases)
    source = changed_cases[2]
    values = source.cpu_idle_percent.copy()
    values[1000:, 3] -= 40.0
    changed_cases[2] = ExathlonCase(
        case_id=source.case_id,
        trace_name=source.trace_name,
        timestamps_s=source.timestamps_s.copy(),
        cpu_idle_percent=values,
        commissioning_mask=source.commissioning_mask.copy(),
        target_mask=source.target_mask.copy(),
        unknown_mask=source.unknown_mask.copy(),
        evaluation_mask=source.evaluation_mask.copy(),
        target_intervals=source.target_intervals,
        archive_sha256=source.archive_sha256,
        missing_sentinel_count=0,
        timestamp_gap_count=0,
    )

    before = run_exathlon_held_calibration_evaluation(original, config)
    after = run_exathlon_held_calibration_evaluation(ExathlonData(tuple(changed_cases), {}), config)
    for arm_id in ARM_IDS[:7]:
        before_diag = next(
            row
            for row in before["mechanism_diagnostics"]
            if row["case_id"] == CASE_IDS[2] and row["arm_id"] == arm_id
        )
        after_diag = next(
            row
            for row in after["mechanism_diagnostics"]
            if row["case_id"] == CASE_IDS[2] and row["arm_id"] == arm_id
        )
        assert before_diag["threshold_at_first_target"] == after_diag["threshold_at_first_target"]
        assert before_diag["normalized_score_at_first_target"] == after_diag[
            "normalized_score_at_first_target"
        ]


def test_cli_dry_run_does_not_acquire_values_or_write_output() -> None:
    output = ROOT / "outputs/p1r_exathlon/exathlon_cpu_contention_held_value_evaluation_v2.json"
    before = output.read_bytes() if output.exists() else None
    completed = subprocess.run(
        [sys.executable, "scripts/data/run_exathlon_held_calibration.py"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )

    assert json.loads(completed.stdout) == {
        "arms": 9,
        "cases": 4,
        "fresh_confirmation": False,
        "hardware": False,
        "learner": False,
        "ready": True,
        "scientific_run": False,
        "value_held_transfer": True,
        "values_acquired_by_dry_run": False,
        "writes_output": False,
    }
    after = output.read_bytes() if output.exists() else None
    assert after == before
