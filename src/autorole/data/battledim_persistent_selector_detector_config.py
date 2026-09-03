"""Configuration parser for the BattLeDIM persistent-selector matrix."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from autorole.data.battledim_persistent_selector_detector_models import (
    CURRENT,
    DETECTOR_ROSTER,
    LAGGED,
    PERSISTENT,
    ROUND_ROBIN,
    STATIC,
)


SCHEMA = "autorole.battledim-persistent-selector-detector-matrix.v1"


def load_persistent_matrix_config_text(text: str) -> dict[str, Any]:
    value = yaml.safe_load(text)
    if not isinstance(value, dict) or value.get("schema") != SCHEMA:
        raise ValueError("BattLeDIM persistent-matrix schema is unsupported")
    if value.get("parent") != {
        "root_cause_config": "configs/tasks/battledim_continuous_false_alarm_root_cause.yaml",
        "root_cause_config_sha256": "2423b5657219958d42947ff66b953b73f56845a0157c76eb5c6ff70d48421fd3",
        "root_cause_result": "outputs/p1r_battledim/battledim_continuous_false_alarm_root_cause_v1.json",
        "root_cause_result_sha256": "ac86cdffcc00f5150b8f4006f9543e765e0f4bdf3b829d20ffd7bb9a9ddb1087",
        "root_cause_evidence_id": "autorole-p1r-battledim-continuous-false-alarm-root-cause-v1-20260903",
        "continuous_matrix_config": "configs/tasks/battledim_continuous_mechanism_matrix.yaml",
        "continuous_matrix_config_sha256": "36a8bc54b69a40fb00b2092827c26dccc144e0d37fcd5d03838f20a48a0f30d8",
    }:
        raise ValueError("BattLeDIM persistent-matrix parent changed")
    if value.get("selectors") != {
        "reports_per_step": 4,
        "controls": [STATIC, ROUND_ROBIN],
        "diagnostic": [CURRENT, LAGGED],
        "causal_candidates": list(PERSISTENT),
        "persistent_initial_subset": [9, 11, 19, 32],
        "update_cut": "proposal_at_step_t_uses_local_tail_scores_through_t_minus_1",
    }:
        raise ValueError("BattLeDIM persistent-matrix selectors changed")
    if value.get("detectors") != {
        "roster": list(DETECTOR_ROSTER),
        "normalization": "fit_background_median_and_q95_minus_median",
        "state_reset": "independently_at_fit_and_validation_partition_start",
    }:
        raise ValueError("BattLeDIM persistent-matrix detectors changed")
    if value.get("alarm_grid") != {
        "threshold_background_quantiles": [0.99, 0.995, 0.9975, 0.999],
        "persistence_steps": [1, 3, 6],
        "rearm_below_steps": [72, 288],
        "fit_nuisance_alarm_budgets_per_event": [1, 2, 4, 8],
    }:
        raise ValueError("BattLeDIM persistent-matrix alarm grid changed")
    if value.get("selection") != {
        "primary_fit_nuisance_budget_per_event": 2,
        "reference_pool": "all_control_selector_by_detector_cells",
        "candidate_pool": "all_persistent_candidate_selector_by_detector_cells",
        "fit_only_order": "minimum_fit_censored_delay_then_false_negatives_then_nuisance_then_switches_then_declared_order",
        "validation_cannot_change_selected_reference_or_candidate": True,
    }:
        raise ValueError("BattLeDIM persistent-matrix selection changed")
    if value.get("decision") != {
        "minimum_mean_delay_gain": 0.15,
        "required_event_wins": 5,
        "require_no_more_false_alarms": True,
        "require_no_more_redundant_alarms": True,
        "require_no_more_false_negatives": True,
        "require_no_worse_censored_localization": True,
        "require_candidate_switch_rate_below_current_dynamic": True,
        "task_signal_does_not_establish_deployment_or_role": True,
        "if_pass": "PROMOTE_PERSISTENT_CONTROLLED_SENSING_TASK_SIGNAL",
        "if_delay_only": "RETAIN_DELAY_SIGNAL_REWORK_ALARM_CONTROL",
        "otherwise": "QUANTIFY_NATIVE_FAULT_RECOVERY_AND_ADJACENT_CONTROLLED_SENSING",
    }:
        raise ValueError("BattLeDIM persistent-matrix decision changed")
    if value.get("work_accounting") != {
        "all_33_nodes_sense_each_step": True,
        "exact_reports_per_step": 4,
        "payload_bytes_per_report": 4,
        "local_score_compute_units_per_node_step": 1,
        "assignment_payload_bytes_per_changed_reporter": 1,
        "detector_compute_units_per_step": {
            "fixed_point_hysteresis": 1,
            "causal_windowed_positive_evidence_w12": 4,
            "causal_window_limited_cusum_w72_drift0_5": 8,
        },
    }:
        raise ValueError("BattLeDIM persistent-matrix work accounting changed")
    if value.get("research_basis") != {
        "switching_cost_qcd": "https://arxiv.org/abs/1912.11693",
        "observation_scheduling_cusum": "https://doi.org/10.1109/TAC.2016.2609998",
        "adaptive_threshold_context": "https://proceedings.mlr.press/v235/sun24h.html",
    }:
        raise ValueError("BattLeDIM persistent-matrix research basis changed")
    if value.get("boundaries") != {
        "consumed_development_2018_only": True,
        "evaluation_2019_opened": False,
        "every_selector_detector_alarm_grid_row_retained": True,
        "no_post_validation_arm_selection": True,
        "analytic_work_proxy_not_measured_energy_or_radio": True,
        "no_learner_simulator_firmware_ble_ppk2_or_hardware": True,
    }:
        raise ValueError("BattLeDIM persistent-matrix boundary changed")
    if value.get("output_json") != (
        "outputs/p1r_battledim/battledim_persistent_selector_detector_matrix_v1.json"
    ):
        raise ValueError("BattLeDIM persistent-matrix output changed")
    return value


def load_persistent_matrix_config(path: str | Path) -> dict[str, Any]:
    return load_persistent_matrix_config_text(Path(path).read_text(encoding="utf-8"))


__all__ = ["load_persistent_matrix_config", "load_persistent_matrix_config_text"]
