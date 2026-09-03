"""Frozen bounded contract for the exploratory FoG-STAR raw-pooling diagnostic."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from autorole.data.fog_star import FIT_SUBJECTS, NODE_NAMES


SCHEMA = "autorole.fogstar-robust-raw-pooling-diagnostic.v1"
PARENT_CONFIG_SHA256 = "f2624e607ef0e9a7a53c4f9e5e006bbf79a3b2611a96e99d2cdb8927633a46f3"
PARENT_RAW_SHA256 = "c9e35172dcbc3a4271238655c3ca468df73c13ea8dbdf078a9b7eeb1814affc7"


def validate_config(value: object) -> dict[str, Any]:
    expected_keys = {
        "schema", "task_id", "purpose", "source", "parent", "evaluation",
        "node_models", "arms", "diagnostics", "work", "gate",
        "research_sources", "boundaries", "output_json",
    }
    if not isinstance(value, dict) or set(value) != expected_keys:
        raise ValueError("FoG-STAR robust-pooling document changed")
    if value["schema"] != SCHEMA or value["task_id"] != (
        "fogstar-fit-only-diversity-preserving-robust-pooling-diagnostic-v1"
    ) or not isinstance(value["purpose"], str):
        raise ValueError("FoG-STAR robust-pooling identity changed")
    if value["source"] != {
        "dataset_id": "fog_star", "sensor_file": "_downloads/sensor_data.csv",
        "sensor_sha256": "888875133fef386affddd0a5864f122d527d8d7bc588a69905cc0871bef53477",
        "expected_rows": 329027, "nodes": list(NODE_NAMES),
    }:
        raise ValueError("FoG-STAR robust-pooling source changed")
    if value["parent"] != {
        "config_path": "configs/tasks/fogstar_calibrated_late_fusion_pilot.yaml",
        "config_sha256": PARENT_CONFIG_SHA256,
        "raw_result": "outputs/p1r_fogstar/fogstar_calibrated_late_fusion_pilot_v1.json",
        "raw_result_sha256": PARENT_RAW_SHA256,
        "required_decision": "CLOSE_FOGSTAR_LATE_FUSION_ADAPTATION_AND_PIVOT_REAL_TASK",
        "required_reference": "calibrated_fixed_ankleR",
        "required_raw_mean": "uncalibrated_probability_mean",
    }:
        raise ValueError("FoG-STAR robust-pooling parent changed")
    if value["evaluation"] != {
        "outer_subjects": list(FIT_SUBJECTS),
        "outer_method": "strict_outer_subject_loso",
        "inner_method": "strict_inner_subject_loso_on_each_outer_train_roster",
        "inner_folds_per_outer": 10, "tune_subjects_used": False,
        "test_subjects_used": False, "post_outcome_exploratory": True,
        "threshold_fit": "inner_oof_subject_balanced_macro_error",
        "threshold_grid": [0.05, 0.95, 0.01],
        "zero_positive_subjects_retained_for_primary_metrics": [8, 6, 18],
        "onset_denominator": "all_and_only_8_predeclared_event_bearing_fit_subjects",
        "paired_interval": "subject_level_student_t_95_df10",
    }:
        raise ValueError("FoG-STAR robust-pooling evaluation changed")
    if value["node_models"] != {
        "input": "own_rich_features_plus_own_availability",
        "family": "node_specific_equal_subject_ridge_logistic", "ridge": 1.0,
        "solver": "damped_newton_armijo_backtracking", "armijo": 1e-4,
        "minimum_step": 2.0 ** -30, "maximum_iterations": 40,
        "convergence_tolerance": 1e-8, "probability_clip": [1e-6, 0.999999],
    }:
        raise ValueError("FoG-STAR robust-pooling node model changed")
    if value["arms"] != {
        "controls": ["parent_whole_fixed_reference", "uncalibrated_probability_mean"],
        "probability_median": {"input": "available_raw_node_probabilities"},
        "logit_mean": {"input": "available_clipped_raw_node_logits"},
        "raw_safe_convex_shrinkage": {
            "endpoints": ["inner_selected_raw_fixed", "uncalibrated_probability_mean"],
            "alpha_grid": [0.0, 0.25, 0.5, 0.75, 1.0],
            "selection": "lowest_worst_inner_subject_macro_then_mean_macro_then_smaller_alpha",
        },
        "disagreement_gated_fixed_fallback": {
            "disagreement": "available_raw_probability_range",
            "behavior": "use_raw_mean_at_or_below_threshold_else_inner_selected_raw_fixed",
            "threshold_quantile_grid": [0.0, 0.5, 0.75, 0.9, 1.0],
            "selection": "lowest_worst_inner_subject_macro_then_mean_macro_then_lower_quantile",
        },
        "all_candidate_arms_admission_eligible": False,
    }:
        raise ValueError("FoG-STAR robust-pooling arms changed")
    if value["diagnostics"] != {
        "same_cut_observables": [
            "available_probability_range", "available_probability_std",
            "available_node_count",
        ],
        "report_subject_level_disagreement_gain_correlation": True,
        "report_per_subject_fallback_fraction": True,
        "labels_used_only_after_predictions_are_frozen": True,
    }:
        raise ValueError("FoG-STAR robust-pooling diagnostics changed")
    if value["work"] != {
        "probability_encoding_bytes": 2,
        "availability_encoding_bytes_per_node": 1,
        "accounting": "analytic_bytes_features_and_scalar_ops_not_energy_or_measured_latency",
        "identical_all_node_sensing_and_payload_across_candidate_arms": True,
    }:
        raise ValueError("FoG-STAR robust-pooling work changed")
    if value["gate"] != {
        "minimum_relative_macro_error_gain_vs_reference": 0.10,
        "minimum_subject_wins_vs_reference": 8,
        "require_paired_macro_interval_lower_above_zero": True,
        "require_macro_not_worse_than_raw_mean": True,
        "require_maximum_subject_regret_below_raw_mean": True,
        "maximum_brier_increase_vs_reference": 0.02,
        "maximum_event_bearing_onset_delay_increase_seconds": 0.50,
        "maximum_false_alarms_per_non_fog_minute_increase": 0.10,
        "if_any_candidate_passes": "freeze_smallest_rule_for_independent_source_validation",
        "if_all_candidates_fail": "close_fogstar_main_route_and_rank_independent_real_tasks",
    }:
        raise ValueError("FoG-STAR robust-pooling gate changed")
    if value["research_sources"] != [
        "https://proceedings.mlr.press/v151/ortega22a.html",
        "https://openaccess.thecvf.com/content/WACV2025/html/"
        "Deregnaucourt_A_Conflict-Guided_Evidential_Multimodal_Fusion_for_"
        "Semantic_Segmentation_WACV_2025_paper.html",
        "https://proceedings.mlr.press/v267/to25a.html",
    ]:
        raise ValueError("FoG-STAR robust-pooling research sources changed")
    if value["boundaries"] != {
        "fit_subjects_only": True,
        "all_fogstar_outcomes_consumed_for_method_development": True,
        "no_fresh_fogstar_confirmation_claim": True,
        "nonfit_outcomes_decoded_by_runner": False,
        "all_candidate_arms_admission_eligible": False,
        "communication_and_compute_are_analytic_proxies": True,
        "measured_energy_or_latency": False, "clinical_claim": False,
        "role_claim": False, "spatial_deployment_claim": False,
        "simulator_firmware_or_hardware_used": False,
    } or value["output_json"] != (
        "outputs/p1r_fogstar/fogstar_robust_raw_pooling_diagnostic_v1.json"
    ):
        raise ValueError("FoG-STAR robust-pooling boundary or output changed")
    return value


def load_config_text(text: str) -> dict[str, Any]:
    return validate_config(yaml.safe_load(text))


def load_config(path: str | Path) -> dict[str, Any]:
    return load_config_text(Path(path).read_text(encoding="utf-8"))


__all__ = ["load_config", "load_config_text", "validate_config"]
