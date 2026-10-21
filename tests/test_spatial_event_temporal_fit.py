from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import pytest
import yaml

from autorole.data.spatial_event_temporal_fit import _summarize, validate_temporal_fit_config
from autorole.data import spatial_event_censored_fit, spatial_event_temporal_fit, spatial_event_temporal_summary_contract


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs/tasks/spatial_event_temporal_evidence_fit_matrix.yaml"
CONFIG = yaml.safe_load(CONFIG_PATH.read_text())


def test_cell_parsers_share_contract_and_preserve_malformed_rows() -> None:
    original = spatial_event_censored_fit._cells
    assert spatial_event_temporal_fit._cells is original
    assert spatial_event_temporal_summary_contract._cells is original
    assert original([{"density": 2, "budget_id": "b", "expected_k": "4"}]) == (("2", "b", 4),)
    for rows in (None, (), [{}], [None], [{"density": "a", "budget_id": "b", "expected_k": "bad"}]):
        assert original(rows) == ()
    with pytest.raises(OverflowError):
        original([{"density": "a", "budget_id": "b", "expected_k": float("inf")}])


def test_temporal_fit_config_locks_parallel_roster_and_post_fit_boundary() -> None:
    parsed = validate_temporal_fit_config(CONFIG)
    assert parsed["fit_matrix"]["expected_cases"] == 72
    assert parsed["fit_matrix"]["prototype_observed_before_freeze"] is True
    assert len(parsed["mechanisms"]["variants"]) == 6
    assert parsed["boundaries"]["native_validation_values_used"] is False
    changed = yaml.safe_load(CONFIG_PATH.read_text())
    changed["information_cut"]["forbidden"].remove("native_validation_value")
    with pytest.raises(ValueError, match="information cut"):
        validate_temporal_fit_config(changed)
    changed = yaml.safe_load(CONFIG_PATH.read_text())
    changed["mechanisms"]["variants"][0]["window_steps"] = 5
    with pytest.raises(ValueError, match="mechanism roster"):
        validate_temporal_fit_config(changed)


def _rows(*, failed_phases: int = 0, work_passes: bool = False) -> list[dict[str, object]]:
    rows = []
    for phase in range(8):
        for seed in (202609201, 202609211, 202609219):
            for density, budget in (
                ("native_full", "fixed_k_4"),
                ("native_full", "fixed_fraction_20pct"),
                ("geometry_farthest_half", "fixed_k_4"),
            ):
                paid_gain = 0.05 if phase < failed_phases else 0.30
                rows.append({
                    "mechanism": "fir_mean_w4", "phase_offset": phase,
                    "event_seed": seed, "density": density, "budget_id": budget,
                    "fast_teacher_gain": 0.40, "dwell_teacher_gain": 0.35,
                    "paid_task_gain": paid_gain,
                    "paid_gain_vs_strong_cadence8": 0.20,
                    "paid_gain_retained_vs_dwell_teacher": paid_gain / 0.35,
                    "paid_reporter_set_change_rate": 0.20,
                    "paid_element_turnover_rate": 0.10,
                    "background_false_activation_rate": 0.05,
                    "background_lag_one_correlation": 0.50,
                    "event_region_score_gap": 2.0,
                    "paid_frame_bytes": 80.0 if work_passes else 120.0,
                    "strong_cadence8_frame_bytes": 100.0,
                    "frame_byte_reduction_vs_strong_cadence8": 0.20 if work_passes else -0.20,
                    "paid_potential_slot_listen_us": 800.0 if work_passes else 8000.0,
                    "cadence8_potential_slot_listen_us": 1000.0,
                    "potential_slot_listen_reduction_vs_cadence8": 0.20 if work_passes else -7.0,
                })
    return rows


def test_summary_separates_task_signal_from_system_work_failure() -> None:
    task_only = _summarize("fir_mean_w4", _rows(), CONFIG["gate"])
    assert task_only["task_passed"] is True
    assert task_only["passing_task_phases"] == 8
    assert task_only["system_passed"] is False
    complete = _summarize("fir_mean_w4", _rows(work_passes=True), CONFIG["gate"])
    assert complete["task_passed"] is True and complete["system_passed"] is True


def test_summary_fails_closed_on_two_bad_phases_without_dropping_rows() -> None:
    result = _summarize("fir_mean_w4", _rows(failed_phases=2), CONFIG["gate"])
    assert result["passing_task_phases"] == 6
    assert result["task_passed"] is False
    incomplete = _rows()[:-1]
    with pytest.raises(ValueError, match="complete phase matrix"):
        _summarize("fir_mean_w4", incomplete, CONFIG["gate"])


def test_temporal_fit_runner_dry_run_lists_all_parallel_views_without_execution() -> None:
    completed = subprocess.run(
        [sys.executable, "scripts/data/run_spatial_event_temporal_evidence_fit.py"],
        cwd=ROOT, check=True, capture_output=True, text=True,
    )
    payload = yaml.safe_load(completed.stdout)
    assert payload["ready"] is True
    assert payload["scientific_run"] is False and payload["writes_output"] is False
    assert payload["fit_cases"] == 72 and len(payload["mechanisms"]) == 6
    assert payload["parallel_views"] == [
        "fast_teacher", "dwell4_teacher", "paid_transition_dwell4",
    ]
    assert payload["native_validation_values_used"] is False
    assert payload["validation_event_seeds_used"] is False
    assert payload["test_partition_used"] is False
