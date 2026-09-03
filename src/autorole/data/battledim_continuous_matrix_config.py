"""Frozen configuration parser for the BattLeDIM continuous mechanism matrix."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


SCHEMA = "autorole.battledim-continuous-mechanism-matrix.v1"
SELECTORS = (
    "fit_detection_static_k4",
    "deterministic_round_robin_k4",
    "causal_current_local_tail_top4",
)
LEGAL_STATISTICS = (
    "local_seasonal_tail_max",
    "selected_pairwise_mre",
    "selected_correlated_hotelling",
)
PRIVILEGED_STATISTICS = (
    "all_node_pairwise_mre",
    "all_node_correlated_hotelling",
)


def _validate_config(value: object) -> dict[str, Any]:
    if not isinstance(value, dict) or value.get("schema") != SCHEMA:
        raise ValueError("BattLeDIM continuous-matrix schema is unsupported")
    if value.get("source") != {
        "dataset_id": "battledim",
        "pressure_sha256": "7782d890a7195699be94ddc01cba392da7ca285908afff619065a9616e04dcae",
        "leakage_sha256": "e1abd9d549a18880d8ae704dc90c06c8a3d5aecbd2541fa091548ef392084ba6",
        "network_sha256": "a7551b86745f4cc3433c78e60023077fa1386947d4d35372ffd3a0405622b436",
        "task_semantics_config": "configs/tasks/battledim_task_semantics_root_cause.yaml",
        "task_semantics_config_sha256": "9b70d742ab75208fb6a07efb521c583e13867bb42654b1266fec198158a842bc",
        "task_semantics_evidence_id": "autorole-p1r-battledim-task-semantics-root-cause-v1-20260903",
        "task_semantics_result": "outputs/p1r_battledim/battledim_task_semantics_root_cause_v1.json",
        "task_semantics_result_sha256": "238b52144477f8361178dbec23396083e3b13e7eba12b8629589ae75bfab919b",
        "matched_detection_result": "outputs/p1r_battledim/battledim_matched_detection_pilot_v1.json",
        "matched_detection_result_sha256": "140977437a867a2d5d9e95143018a408b822b4258b59c909e345f467c70adc00",
    }:
        raise ValueError("BattLeDIM continuous-matrix source identity changed")
    if value.get("split") != {
        "clean_model_fit_start_step": 0,
        "clean_model_fit_stop_step": 2310,
        "fit_evaluation_start_step": 2017,
        "fit_evaluation_stop_step": 51571,
        "validation_evaluation_start_step": 51571,
        "validation_evaluation_stop_step": 105120,
        "response_horizon_steps": 2016,
        "fit_event_ids": ["p257", "p461", "p232", "p427", "p673", "p628", "p538", "p866"],
        "validation_event_ids": ["p31", "p654", "p810", "p183", "p158", "p369"],
        "evaluation_2019_opened": False,
    }:
        raise ValueError("BattLeDIM continuous-matrix split changed")
    if value.get("features") != {
        "season_steps": 2016,
        "local_innovation_alpha": 0.01,
        "local_tail_history_steps": 2016,
        "minimum_scale_m": 0.01,
        "covariance_shrinkage": 0.20,
        "pairwise_regression": "pressure_i_equals_intercept_ij_plus_slope_ij_times_pressure_j",
        "pairwise_location": "argmax_over_j_sum_i_sign_standardized_mre_ij",
        "pairwise_statistic": "l2_norm_of_selected_mre_column_for_location_j",
        "hotelling_statistic": "shrinkage_mahalanobis_of_selected_signed_seasonal_drop",
    }:
        raise ValueError("BattLeDIM continuous-matrix feature model changed")
    if value.get("selectors") != {
        "reports_per_step": 4,
        "roster": list(SELECTORS),
        "fit_detection_static_subset": [9, 11, 19, 32],
        "current_local_information_cut": "each_node_current_value_then_ideal_collision_free_score_order",
    }:
        raise ValueError("BattLeDIM continuous-matrix selector roster changed")
    if value.get("statistics") != {
        "legal_roster": list(LEGAL_STATISTICS),
        "privileged_roster": list(PRIVILEGED_STATISTICS),
        "privileged_rows_are_not_controls_or_deployable": True,
    }:
        raise ValueError("BattLeDIM continuous-matrix statistic roster changed")
    if value.get("alarm_grid") != {
        "threshold_background_quantiles": [0.99, 0.995, 0.9975, 0.999],
        "persistence_steps": [1, 3, 6],
        "rearm_below_steps": [72, 288],
        "fit_nuisance_alarm_budgets_per_event": [1, 2, 4, 8],
        "nuisance_alarm_definition": "false_positive_plus_redundant_alarm",
        "fit_selection": (
            "within_budget_minimum_mean_censored_delay_then_false_negatives_then_nuisance_then_fixed_grid_order; "
            "if_no_row_meets_budget_minimum_nuisance_then_mean_censored_delay_then_fixed_grid_order"
        ),
    }:
        raise ValueError("BattLeDIM continuous-matrix alarm grid changed")
    if value.get("work_accounting") != {
        "source_nodes_sensing_per_step": 33,
        "reports_per_step": 4,
        "payload_bytes_per_report": 4,
        "local_tail_score_compute_units": 1,
        "selected_pairwise_compute_units_per_step": 16,
        "selected_hotelling_compute_units_per_step": 80,
        "privileged_rows_excluded_from_work_comparison": True,
    }:
        raise ValueError("BattLeDIM continuous-matrix work accounting changed")
    if value.get("decision") != {
        "diagnostic_minimum_delay_gain": 0.15,
        "diagnostic_required_event_wins": 5,
        "require_no_more_false_alarms": True,
        "require_no_more_redundant_alarms": True,
        "require_no_more_false_negatives": True,
        "require_no_worse_censored_localization": True,
        "require_same_reports": True,
        "deployment_promotion_allowed": False,
        "reason_no_deployment_promotion": "ideal_collision_free_dynamic_selector_has_unmatched_all_node_current_compute",
        "if_privileged_fails": "pressure_only_continuous_task_or_statistic_is_not_separable",
        "if_privileged_succeeds_but_selected_fails": "finite_report_information_bottleneck",
        "if_statistic_changes_result": "statistic_or_decoder_mismatch",
        "if_dynamic_loses_with_same_statistic": "selector_mismatch",
    }:
        raise ValueError("BattLeDIM continuous-matrix decision rule changed")
    if value.get("research_basis") != {
        "official_scorer": "https://github.com/KIOS-Research/BattLeDIM",
        "pairwise_regression_mre_source": "https://doi.org/10.1061/(ASCE)WR.1943-5452.0001535",
        "lila_limit": "published_implementation_manually_selects_per_leak_mre_combinations_and_may_recalibrate",
    }:
        raise ValueError("BattLeDIM continuous-matrix research basis changed")
    if value.get("boundaries") != {
        "validation_is_consumed_development_evidence": True,
        "evaluation_2019_opened": False,
        "no_learner_simulator_firmware_radio_energy_or_hardware": True,
        "hydraulic_graph_is_not_a_radio_graph": True,
        "no_post_validation_hyperparameter_or_arm_selection": True,
        "every_grid_row_retained": True,
    }:
        raise ValueError("BattLeDIM continuous-matrix boundary changed")
    if value.get("output_json") != (
        "outputs/p1r_battledim/battledim_continuous_mechanism_matrix_v1.json"
    ):
        raise ValueError("BattLeDIM continuous-matrix output changed")
    return value


def load_continuous_matrix_config_text(text: str) -> dict[str, Any]:
    return _validate_config(yaml.safe_load(text))


def load_continuous_matrix_config(path: str | Path) -> dict[str, Any]:
    return load_continuous_matrix_config_text(Path(path).read_text(encoding="utf-8"))


__all__ = [
    "LEGAL_STATISTICS",
    "PRIVILEGED_STATISTICS",
    "SELECTORS",
    "load_continuous_matrix_config",
    "load_continuous_matrix_config_text",
]
