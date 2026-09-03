"""Configuration boundary for the Örebro spatial-likelihood root-cause matrix."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import yaml

from autorole.data.orebro_3dsen import ARCHIVE_SHA256


TRAIN_IDS = (1, 2, 3, 6, 8, 9)
VALIDATION_IDS = (5, 7)
TEST_IDS = (4, 10)
FEATURES = ("mean_concentration", "population_variance", "bout_frequency")
WINDOWS = (30, 300)
BUDGETS = (4, 5)
CALIBRATIONS = ("raw", "robust_z", "baseline_tail")
SPATIAL_MODELS = ("rank_distance_d2", "rank_distance_d2_node_bias")
EVIDENCE_STATES = ("current", "ema_0_9", "cumulative")
CONTROL_ARMS = (
    "exact_train_static_argmax_current",
    "round_robin_latest_cache_argmax",
    "round_robin_current_argmax",
    "round_robin_current_weighted_grid",
)


def validate_orebro_spatial_likelihood_config(value: object) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError("Örebro spatial-likelihood config must be a mapping")
    config = dict(value)
    required = (
        "parent", "source", "split", "matrix", "feature_extraction", "calibration", "spatial_fit",
        "information_cut", "selection", "gate", "work", "root_cause", "boundaries",
    )
    if (
        config.get("schema") != "autorole.orebro-spatial-likelihood-root-cause.v1"
        or config.get("task_id") != "orebro-native-spatial-likelihood-root-cause-v1"
        or any(not isinstance(config.get(name), Mapping) for name in required)
    ):
        raise ValueError("Örebro spatial-likelihood schema, task, or sections changed")
    if config["parent"] != {
        "path": "configs/tasks/orebro_native_event_feature_pilot.yaml",
        "sha256": "f8126f818fa314ad74df6976478ac4d4e514e982f985ed72c808c7be47eec443",
    }:
        raise ValueError("Örebro spatial-likelihood parent changed")
    if config["source"] != {
        "dataset": "orebro_3dsen",
        "archive_sha256": ARCHIVE_SHA256,
        "source_commit": "d5a55a0fc5e77b95456fbb7be62bc8154508dbee",
        "rights": "GNU GPL-3.0",
    }:
        raise ValueError("Örebro spatial-likelihood source identity changed")
    split = config["split"]
    if (
        tuple(split.get("train_experiments", ())) != TRAIN_IDS
        or tuple(split.get("consumed_validation_experiments", ())) != VALIDATION_IDS
        or tuple(split.get("unopened_test_experiments", ())) != TEST_IDS
        or split.get("cross_fit") != "leave_one_whole_train_experiment_out"
        or split.get("selection_aggregation") != "equal_source_cell_then_equal_experiment"
    ):
        raise ValueError("Örebro spatial-likelihood split changed")
    matrix = config["matrix"]
    if (
        tuple(matrix.get("feature_mechanisms", ())) != FEATURES
        or tuple(matrix.get("window_seconds", ())) != WINDOWS
        or tuple(matrix.get("reporter_budgets", ())) != BUDGETS
        or tuple(matrix.get("calibration_mechanisms", ())) != CALIBRATIONS
        or tuple(matrix.get("spatial_models", ())) != SPATIAL_MODELS
        or tuple(matrix.get("evidence_states", ())) != EVIDENCE_STATES
        or tuple(matrix.get("control_arms", ())) != CONTROL_ARMS
        or matrix.get("candidate_reporting_schedule")
        != "deterministic_round_robin_current_reports"
        or int(matrix.get("expected_candidate_specs", 0)) != 216
        or int(matrix.get("expected_control_specs", 0)) != 48
    ):
        raise ValueError("Örebro spatial-likelihood mechanism matrix changed")
    extraction = config["feature_extraction"]
    if extraction != {
        "minimum_sample_coverage": 0.98,
        "raw_ewma_half_life_s": 2.5,
        "derivative_ewma_half_life_s": 0.3,
        "bout_threshold_grid_ppm_per_s": [0.005, 0.01, 0.03, 0.045, 0.1, 0.2],
        "bout_threshold_selection": (
            "inner_fit_source_cell_balanced_full_map_error_then_lower_threshold"
        ),
        "prior_parent_selected_threshold_ppm_per_s_by_window": {30: 0.1, 300: 0.1},
        "parameter_source_evidence_id": (
            "autorole-p1r-orebro-native-event-feature-pilot-v1-20260903"
        ),
        "parameter_fit_partition": (
            "refit_inside_each_cross_fit_fold_and_full_train_for_validation"
        ),
    }:
        raise ValueError("Örebro spatial-likelihood feature extraction changed")
    calibration = config["calibration"]
    if (
        calibration.get("fit_partition") != "inner_train_baseline_blocks_only"
        or float(calibration.get("baseline_end_s", 0.0)) != 600.0
        or float(calibration.get("minimum_scale", 0.0)) != 1.0e-9
        or float(calibration.get("robust_z_clip", 0.0)) != 20.0
        or calibration.get("robust_z_semantics") != "positive_part_clipped_zero_to_20"
    ):
        raise ValueError("Örebro spatial-likelihood calibration changed")
    fit = config["spatial_fit"]
    if (
        fit.get("labels") != "inner_train_source_cell_evaluator_only"
        or fit.get("rows") != "release_blocks_only"
        or fit.get("row_weighting")
        != "equal_source_cell_then_equal_experiment_then_equal_block"
        or int(fit.get("polynomial_degree", 0)) != 2
        or fit.get("tie_ranks") != "average"
    ):
        raise ValueError("Örebro spatial-likelihood fit semantics changed")
    if config["information_cut"] != {
        "select_reports": "before_current_block_using_deterministic_schedule",
        "decode": "after_only_current_selected_reports_arrive",
        "evidence_reset": "every_experiment",
        "forbidden": [
            "current_unreported_values",
            "held_experiment_labels_during_cross_fit",
            "validation_outcomes_during_selection",
            "test_experiment_values",
        ],
    }:
        raise ValueError("Örebro spatial-likelihood information cut changed")
    if config["selection"] != {
        "candidate": (
            "highest_source_cell_balanced_cross_fit_gain_then_lowest_error_then_compute_then_id"
        ),
        "reference": (
            "lowest_source_cell_balanced_cross_fit_error_whole_control_same_window_and_budget"
        ),
        "validation_reference_is_single_train_selected_whole_arm": True,
        "per_case_hindsight_envelope_is_diagnostic_only": True,
    }:
        raise ValueError("Örebro spatial-likelihood selection changed")
    gate = config["gate"]
    if (
        float(gate.get("minimum_cross_fit_gain", -1.0)) != 0.15
        or float(gate.get("minimum_consumed_validation_mean_gain", -1.0)) != 0.15
        or int(gate.get("minimum_positive_validation_experiments", 0)) != 2
        or int(gate.get("validation_experiment_count", 0)) != 2
        or float(gate.get("maximum_compute_proxy_ratio", 0.0)) != 32.0
    ):
        raise ValueError("Örebro spatial-likelihood gate changed")
    if config["work"] != {
        "sensing": "all_27_nodes_continuous_equal_across_arms",
        "reporting": "exactly_k_four_byte_feature_reports_per_block",
        "compute": "deterministic_proxy_only_not_energy_or_latency",
    }:
        raise ValueError("Örebro spatial-likelihood work semantics changed")
    if config["root_cause"] != {
        "axes": [
            "mixed_sensor_scale_calibration",
            "spatial_decoder",
            "temporal_evidence_accumulation",
            "reporter_budget",
            "source_cell_coverage",
            "release_strength_and_airflow_condition_transfer",
        ],
        "if_no_mechanism_survives": (
            "pivot_to_native_release_arrival_or_recovery_task_before_any_learner"
        ),
    }:
        raise ValueError("Örebro spatial-likelihood root-cause matrix changed")
    boundaries = config["boundaries"]
    if boundaries != {
        "post_pilot_development": True,
        "consumed_validation": True,
        "test_experiments_opened": False,
        "active_sensing_reduction_claim": False,
        "nominal_grid_not_meter_metric": True,
        "mixed_sensor_models": True,
        "measured_radio_energy_latency": False,
        "role_necessity_claim": False,
        "simulator_learner_firmware_or_hardware": False,
    } or config.get("output_json") != (
        "outputs/p1r_orebro/orebro_spatial_likelihood_root_cause_v1.json"
    ):
        raise ValueError("Örebro spatial-likelihood evidence boundary changed")
    return config


def load_orebro_spatial_likelihood_config_text(text: str) -> dict[str, Any]:
    return validate_orebro_spatial_likelihood_config(yaml.safe_load(text))


def load_orebro_spatial_likelihood_config(path: str | Path) -> dict[str, Any]:
    return load_orebro_spatial_likelihood_config_text(Path(path).read_text(encoding="utf-8"))


__all__ = [
    "BUDGETS", "CALIBRATIONS", "CONTROL_ARMS", "EVIDENCE_STATES", "FEATURES",
    "SPATIAL_MODELS", "TEST_IDS", "TRAIN_IDS", "VALIDATION_IDS", "WINDOWS",
    "load_orebro_spatial_likelihood_config", "load_orebro_spatial_likelihood_config_text",
    "validate_orebro_spatial_likelihood_config",
]
