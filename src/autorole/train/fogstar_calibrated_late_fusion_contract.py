"""Frozen contract for the FoG-STAR calibrated late-fusion pilot."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from autorole.data.fog_star import FIT_SUBJECTS, NODE_NAMES


SCHEMA = "autorole.fogstar-calibrated-late-fusion-pilot.v1"
PARENT_SHA256 = "30397176c060d5b9155bb8fa70052053de9f2270f6f41d8c5b66acdf398d627c"
PARENT_RAW_SHA256 = "74aea3397d5667cb4571a3072ec051559e6d3f05b9b782562edd8de361960e27"


def validate_config(value: object) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != {
        "schema", "task_id", "purpose", "source", "parent", "evaluation",
        "node_models", "calibration", "arms", "controls", "work", "gate",
        "boundaries", "output_json",
    }:
        raise ValueError("FoG-STAR calibrated-fusion document changed")
    if value["schema"] != SCHEMA or value["task_id"] != (
        "fogstar-fit-only-cross-fitted-calibrated-late-fusion-v1"
    ) or not isinstance(value["purpose"], str):
        raise ValueError("FoG-STAR calibrated-fusion identity changed")
    if value["source"] != {
        "dataset_id": "fog_star", "sensor_file": "_downloads/sensor_data.csv",
        "sensor_sha256": "888875133fef386affddd0a5864f122d527d8d7bc588a69905cc0871bef53477",
        "expected_rows": 329027, "nodes": list(NODE_NAMES),
    }:
        raise ValueError("FoG-STAR calibrated-fusion source changed")
    if value["parent"] != {
        "config_path": "configs/tasks/fogstar_direct_task_fusion_pilot.yaml",
        "config_sha256": PARENT_SHA256,
        "raw_result": "outputs/p1r_fogstar/fogstar_direct_task_fusion_pilot_v1.json",
        "raw_result_sha256": PARENT_RAW_SHA256,
        "unchanged_window_features_labels_and_outer_subject_roster": True,
    }:
        raise ValueError("FoG-STAR calibrated-fusion parent changed")
    if value["evaluation"] != {
        "outer_subjects": list(FIT_SUBJECTS), "outer_method": "strict_outer_subject_loso",
        "inner_method": "strict_inner_subject_loso_on_each_outer_train_roster",
        "inner_folds_per_outer": 10, "tune_subjects_used": False,
        "test_subjects_used": False,
        "threshold_fit": "inner_oof_subject_balanced_macro_error",
        "threshold_grid": [0.05, 0.95, 0.01],
        "zero_positive_subjects_retained_for_primary_metrics": [8, 6, 18],
        "onset_denominator": "all_and_only_8_predeclared_event_bearing_fit_subjects",
        "paired_interval": "subject_level_student_t_95_df10",
        "calibration_metrics": [
            "subject_balanced_brier", "subject_balanced_log_loss",
            "subject_balanced_ece_10_equal_width",
        ],
    }:
        raise ValueError("FoG-STAR calibrated-fusion evaluation changed")
    if value["node_models"] != {
        "input": "own_rich_features_plus_own_availability",
        "family": "node_specific_equal_subject_ridge_logistic", "ridge": 1.0,
        "solver": "damped_newton_armijo_backtracking", "armijo": 1e-4,
        "minimum_step": 2.0 ** -30, "maximum_iterations": 40,
        "convergence_tolerance": 1e-8, "probability_clip": [1e-6, 0.999999],
    }:
        raise ValueError("FoG-STAR calibrated-fusion node model changed")
    if value["calibration"] != {
        "family": "platt_ridge_logistic",
        "input": "clipped_node_logit_plus_availability",
        "fitted_on": "inner_subject_oof_predictions_only", "ridge": 1.0,
        "no_outer_subject_feature_or_label_access": True,
    }:
        raise ValueError("FoG-STAR calibrated-fusion calibration changed")
    if value["arms"] != {
        "raw_fixed_nodes": 4, "calibrated_fixed_nodes": 4,
        "train_selected_raw_fixed": {"selection": "lowest_inner_oof_macro_error"},
        "train_selected_calibrated_fixed": {
            "selection": "lowest_inner_oof_macro_error"
        },
        "uncalibrated_probability_mean": {"admission_eligible": False},
        "calibrated_probability_mean": {"admission_eligible": False},
        "oof_logistic_stacker": {
            "input": "four_calibrated_probabilities_plus_four_availability_bits",
            "family": "ridge_logistic", "admission_eligible": False,
        },
        "minimax_safe_convex_shrinkage": {
            "endpoints": [
                "train_selected_calibrated_fixed", "calibrated_probability_mean"
            ],
            "alpha_grid": [0.0, 0.25, 0.5, 0.75, 1.0],
            "selection": (
                "lowest_worst_inner_subject_macro_then_mean_macro_then_smaller_alpha"
            ),
            "admission_eligible": False,
        },
    }:
        raise ValueError("FoG-STAR calibrated-fusion arms changed")
    if value["controls"] != {
        "conservative_reference": (
            "lowest_outer_oof_macro_error_whole_raw_or_calibrated_fixed_arm"
        ),
        "no_per_subject_or_metric_stitching": True,
        "candidate_meta_models_and_thresholds_use_inner_oof_rows_only": True,
        "all_node_sensing_identical": True,
    } or value["work"] != {
        "probability_encoding_bytes": 2, "availability_encoding_bytes_per_node": 1,
        "accounting": "analytic_bytes_features_and_macs_not_energy_or_measured_latency",
    }:
        raise ValueError("FoG-STAR calibrated-fusion controls or work changed")
    if value["gate"] != {
        "minimum_relative_macro_error_gain": 0.10, "minimum_subject_wins": 8,
        "require_paired_macro_error_interval_lower_above_zero": True,
        "maximum_brier_increase": 0.02,
        "maximum_event_bearing_onset_delay_increase_seconds": 0.50,
        "maximum_false_alarms_per_non_fog_minute_increase": 0.10,
        "safe_shrinkage_worst_subject_macro_not_above_reference": True,
        "if_stacker_or_shrinkage_passes": "open_quantized_paid_probability_fusion",
        "if_only_mean_passes": "open_fixed_late_fusion_compression",
        "if_all_fail": "close_fogstar_late_fusion_adaptation_and_pivot_real_task",
    }:
        raise ValueError("FoG-STAR calibrated-fusion gate changed")
    if value["boundaries"] != {
        "fit_subjects_only": True, "nonfit_outcomes_decoded_by_runner": False,
        "all_fogstar_nonfit_outcomes_already_consumed": True,
        "no_fresh_fogstar_confirmation_claim": True,
        "all_fusion_arms_admission_eligible": False,
        "communication_and_compute_are_analytic_proxies": True,
        "measured_energy_or_latency": False, "clinical_claim": False,
        "role_claim": False, "spatial_deployment_claim": False,
        "simulator_firmware_or_hardware_used": False,
    } or value["output_json"] != (
        "outputs/p1r_fogstar/fogstar_calibrated_late_fusion_pilot_v1.json"
    ):
        raise ValueError("FoG-STAR calibrated-fusion boundary or output changed")
    return value


def load_config_text(text: str) -> dict[str, Any]:
    return validate_config(yaml.safe_load(text))


def load_config(path: str | Path) -> dict[str, Any]:
    return load_config_text(Path(path).read_text(encoding="utf-8"))


__all__ = ["load_config", "load_config_text", "validate_config"]
