from __future__ import annotations

import copy
import json
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

from autorole.data.spatial_event_predictive_config import (
    ALL_ARMS,
    CANDIDATE_ARMS,
    validate_predictive_belief_config,
)
from autorole.data.spatial_event_predictive_evaluation import evaluate_predictive_matrix


ROOT = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((
    ROOT / "configs/tasks/spatial_event_predictive_belief_train.yaml"
).read_text())


def _row(arm: str, density: str, budget: str, phase: int, seed: int) -> dict:
    loss = 0.5
    if arm in CANDIDATE_ARMS:
        loss = 0.4
    elif arm in ("position_only_spatial_moment", "position_only_exact_topk"):
        loss = 0.48
    elif arm == "privileged_current_truth_center":
        loss = 0.25
    elif arm == "illegal_cadence_action_oracle":
        loss = 0.01
    return {
        "arm": arm,
        "density": density,
        "budget_id": budget,
        "phase_offset": phase,
        "event_seed": seed,
        "mean_loss": loss,
        "active_target_steps": 20,
        "mean_prediction_error_over_sigma": 0.4 if arm in CANDIDATE_ARMS else None,
        "action_change_rate": 0.1,
        "mean_requested_reporter_dwell_steps": 12.0,
        "work": {
            "tx_frame_bytes": 100,
            "rx_frame_bytes": 100,
            "scheduled_receive_window_us": 1000,
        },
    }


def _rows() -> list[dict]:
    values = []
    for density, budget in (
        ("native_full", "fixed_k_4"),
        ("native_full", "fixed_fraction_20pct"),
        ("geometry_farthest_half", "fixed_k_4"),
    ):
        for phase in range(8):
            for seed in (202609361, 202609369, 202609377, 202609389, 202609397):
                values.extend(_row(arm, density, budget, phase, seed) for arm in ALL_ARMS)
    return values


def test_config_freezes_parallel_mechanisms_fit_split_and_diagnostics() -> None:
    value = validate_predictive_belief_config(CONFIG)
    assert value["paired_matrix"]["expected_case_groups"] == 120
    assert value["paired_matrix"]["expected_arm_rows"] == 1560
    assert len(value["mechanisms"]["candidate_roster"]) == 4
    assert value["data_semantics"]["fit_and_tune_event_seeds_disjoint"] is True
    assert value["boundaries"]["validation_or_test_used"] is False
    assert value["boundaries"]["diagnostics_admission_eligible"] is False

    changed = copy.deepcopy(value)
    changed["mechanisms"]["information_gain_weights"] = [0.0]
    with pytest.raises(ValueError, match="mechanism grid"):
        validate_predictive_belief_config(changed)
    changed = copy.deepcopy(value)
    changed["gate"]["minimum_mean_task_gain"] = 0.0
    with pytest.raises(ValueError, match="gate changed"):
        validate_predictive_belief_config(changed)


def test_whole_arm_gate_pairs_every_mechanism_and_reports_opportunity() -> None:
    result = evaluate_predictive_matrix(_rows(), CONFIG["gate"])
    assert len(result["paired_comparisons"]) == 120 * len(CANDIDATE_ARMS)
    assert len(result["opportunity_rows"]) == 120
    assert result["selected_mechanism"] in CANDIDATE_ARMS
    assert result["decision"] == "SELECT_PREDICTIVE_BELIEF_FOR_CONSUMED_VALIDATION_REPLAY"
    assert result["opportunity_summary"]["privileged_positive_case_count"] == 120
    assert result["opportunity_summary"]["oracle_positive_case_count"] == 120
    assert all(row["passed"] for row in result["mechanism_summaries"])

    incomplete = _rows()[:-1]
    with pytest.raises(ValueError, match="missing"):
        evaluate_predictive_matrix(incomplete, CONFIG["gate"])


def test_work_regression_or_weak_phase_fails_candidate_gate() -> None:
    rows = _rows()
    for row in rows:
        if row["arm"] == "alpha_beta_exact_topk":
            row["work"]["tx_frame_bytes"] = 1000
            if row["phase_offset"] == 0:
                row["mean_loss"] = 0.6
    result = evaluate_predictive_matrix(rows, CONFIG["gate"])
    alpha = next(
        row for row in result["mechanism_summaries"]
        if row["mechanism"] == "alpha_beta_exact_topk"
    )
    assert alpha["passed"] is False
    assert alpha["phase_zero_gain"] < 0.0
    assert alpha["pooled_frame_byte_reduction"] < 0.0


def test_cli_is_nonwriting_without_actual() -> None:
    completed = subprocess.run(
        [sys.executable, "scripts/data/run_spatial_event_predictive_belief_train.py"],
        cwd=ROOT,
        check=True,
        text=True,
        capture_output=True,
    )
    row = json.loads(completed.stdout)
    assert row["ready"] is True
    assert row["scientific_run"] is False
    assert row["writes_output"] is False
    assert row["case_groups"] == 120
    assert row["arm_rows"] == 1560
    assert row["validation_or_test_used"] is False
