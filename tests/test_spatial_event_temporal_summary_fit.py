from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

from autorole.data.spatial_event_censored_fit import CELLS, FIT_SEEDS, PHASES
from autorole.data.spatial_event_temporal_summary_contract import (
    validate_temporal_summary_config,
)
from autorole.data.spatial_event_temporal_summary_fit import _summarize_pair


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs/tasks/spatial_event_temporal_summary_fit_rework.yaml"
CONFIG = yaml.safe_load(CONFIG_PATH.read_text())
PAIR = "ewma_a3_4:temporal_spatial_moment_tree_cadence8"


def test_contract_locks_parallel_mechanism_protocol_cross_product_and_boundaries() -> None:
    parsed = validate_temporal_summary_config(CONFIG)
    assert parsed["fit_matrix"]["expected_candidate_rows"] == 72 * 6 * 3
    assert len(parsed["temporal_mechanisms"]["variants"]) == 6
    assert len(parsed["parallel_protocols"]["variants"]) == 3
    assert parsed["boundaries"]["native_validation_values_used"] is False
    changed = yaml.safe_load(CONFIG_PATH.read_text())
    changed["parallel_protocols"]["cadence_steps"] = 4
    with pytest.raises(ValueError, match="protocol roster"):
        validate_temporal_summary_config(changed)
    changed = yaml.safe_load(CONFIG_PATH.read_text())
    changed["parents"]["temporal_result"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="parent result"):
        validate_temporal_summary_config(changed)
    changed = yaml.safe_load(CONFIG_PATH.read_text())
    changed["information_cut"]["forbidden"].remove("native_validation_value")
    with pytest.raises(ValueError, match="information cut"):
        validate_temporal_summary_config(changed)


def _rows(
    *, gain: float = 0.20, change: float = 0.10,
    frame_reduction: float = 0.10, listen_reduction: float = 0.10,
) -> list[dict[str, object]]:
    rows = []
    for phase in PHASES:
        for seed in FIT_SEEDS:
            for density, budget, _ in CELLS:
                rows.append({
                    "pair_id": PAIR, "phase_offset": phase, "event_seed": seed,
                    "density": density, "budget_id": budget,
                    "task_gain_vs_raw_cadence8": gain, "task_gain_vs_static": gain + 0.1,
                    "task_loss": 0.4, "fast_teacher_loss": 0.2,
                    "dwell_teacher_loss": 0.25, "parent_per_step_paid_loss": 0.26,
                    "candidate_reporter_set_change_rate": change,
                    "raw_reporter_set_change_rate": 0.1,
                    "candidate_element_turnover_rate": change,
                    "raw_element_turnover_rate": 0.1,
                    "candidate_active_step_element_turnover_rate": change,
                    "raw_active_step_element_turnover_rate": 0.1,
                    "sensing_request_difference": 0.0,
                    "sensing_realized_difference": 0.0,
                    "temporal_filter_operations_per_realized_sample": 4.0,
                    "candidate_protocol_operation_proxy": 200.0,
                    "raw_protocol_operation_proxy": 100.0,
                    "candidate_frame_bytes": 90.0, "raw_frame_bytes": 100.0,
                    "frame_byte_reduction": frame_reduction,
                    "candidate_actual_listen_us": 90.0, "raw_actual_listen_us": 100.0,
                    "actual_listen_reduction": listen_reduction,
                    "candidate_potential_listen_us": 100.0,
                    "raw_potential_listen_us": 100.0,
                    "potential_listen_reduction": 0.0,
                    "teacher_to_candidate_loss_increase": 1.0,
                    "dwell_to_candidate_loss_increase": 0.6,
                })
    return rows


def test_pair_summary_requires_complete_phase_cell_and_whole_work_gates() -> None:
    result = _summarize_pair(PAIR, _rows(), CONFIG["gate"])
    assert result["task_passed"] is True
    assert result["work_passed"] is True
    assert result["system_passed"] is True
    assert result["passing_task_phases"] == 8
    assert result["passing_task_cells"] == 3
    task_only = _summarize_pair(
        PAIR, _rows(frame_reduction=-0.01), CONFIG["gate"]
    )
    assert task_only["task_passed"] is True
    assert task_only["work_passed"] is False
    assert task_only["system_passed"] is False
    mismatched = _rows()
    mismatched[0]["sensing_realized_difference"] = -1.0
    assert _summarize_pair(PAIR, mismatched, CONFIG["gate"])["work_passed"] is False
    excessive_compute = _rows()
    for row in excessive_compute:
        row["temporal_filter_operations_per_realized_sample"] = 6.1
    assert _summarize_pair(PAIR, excessive_compute, CONFIG["gate"])["work_passed"] is False
    with pytest.raises(ValueError, match="complete phase matrix"):
        _summarize_pair(PAIR, _rows()[:-1], CONFIG["gate"])


def test_pair_summary_rejects_high_churn_and_cell_specific_task_failure() -> None:
    churn = _summarize_pair(PAIR, _rows(change=0.13), CONFIG["gate"])
    assert churn["task_passed"] is False
    rows = _rows()
    for row in rows:
        if row["density"] == "geometry_farthest_half":
            row["task_gain_vs_raw_cadence8"] = -0.01
    failed_cell = _summarize_pair(PAIR, rows, CONFIG["gate"])
    assert failed_cell["passing_task_cells"] == 2
    assert failed_cell["task_passed"] is False


def test_runner_dry_run_exposes_full_parallel_matrix_without_writing() -> None:
    output = ROOT / CONFIG["output_json"]
    before = output.read_bytes() if output.exists() else None
    completed = subprocess.run(
        [sys.executable, "scripts/data/run_spatial_event_temporal_summary_fit.py"],
        cwd=ROOT, check=True, capture_output=True, text=True,
    )
    payload = json.loads(completed.stdout)
    assert payload["ready"] is True
    assert payload["scientific_run"] is False and payload["writes_output"] is False
    assert payload["fit_cases"] == 72 and payload["candidate_rows"] == 1296
    assert len(payload["mechanisms"]) == 6 and len(payload["parallel_protocols"]) == 3
    assert payload["native_validation_values_used"] is False
    assert payload["validation_event_seeds_used"] is False
    assert payload["test_partition_used"] is False
    after = output.read_bytes() if output.exists() else None
    assert after == before
