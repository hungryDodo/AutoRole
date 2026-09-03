"""Strict config boundary for the Orebro release-detection root-cause matrix."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from autorole.data.orebro_3dsen import ARCHIVE_SHA256


SCHEMA = "autorole.orebro-release-detection-root-cause.v1"
FEATURE_RECIPES = (
    ("mean_concentration", 0.0),
    ("population_variance", 0.0),
    ("bout_frequency", 0.005),
    ("bout_frequency", 0.01),
    ("bout_frequency", 0.03),
    ("bout_frequency", 0.045),
)
DETECTOR_RECIPES = (
    ("ewma_level", 0.5),
    ("ewma_level", 0.8),
    ("one_sided_cusum", 0.5),
    ("one_sided_cusum", 1.0),
    ("online_gaussian_glr", 4.0),
    ("online_gaussian_glr", 8.0),
    ("causal_exponential_trend", 0.5),
    ("bernoulli_posterior_kl", 0.8),
    ("bernoulli_posterior_kl", 0.9),
)


def _pairs(rows: object, left: str, right: str) -> tuple[tuple[object, object], ...]:
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        return ()
    return tuple((row.get(left), row.get(right)) for row in rows)


def validate_orebro_release_detection_config(value: object) -> dict[str, Any]:
    if not isinstance(value, dict) or value.get("schema") != SCHEMA:
        raise ValueError("Orebro release-detection schema changed")
    if value.get("source") != {
        "dataset": "orebro_3dsen",
        "archive_sha256": ARCHIVE_SHA256,
        "source_commit": "d5a55a0fc5e77b95456fbb7be62bc8154508dbee",
        "rights": "GNU GPL-3.0",
    }:
        raise ValueError("Orebro release-detection source changed")
    if value.get("split") != {
        "quality_checked_train_experiments": [1, 2, 3, 6, 8],
        "pre_release_value_hold_stress_experiments": [9],
        "consumed_validation_experiments": [5, 7],
        "unopened_test_experiments": [4, 10],
        "quality_rule_source": "configs/tasks/orebro_release_semantics_audit.yaml",
    }:
        raise ValueError("Orebro release-detection split changed")
    if value.get("episodes") != {
        "block_seconds": 30,
        "calibration_blocks": list(range(10)),
        "monitoring_start_blocks": [10, 12, 14, 16, 18],
        "release_start_block": 20,
        "evaluation_end_block": 60,
        "state_reset_at_monitoring_start": True,
        "detector_receives_absolute_time_or_native_block_index": False,
        "calibration_semantics": "known_clean_commissioning_prefix_shared_by_all_arms",
    }:
        raise ValueError("Orebro release-detection episode semantics changed")
    features = value.get("features", {})
    if _pairs(features.get("recipes"), "name", "bout_threshold_ppm_per_s") != FEATURE_RECIPES:
        raise ValueError("Orebro release feature roster changed")
    if features.get("calibration") != (
        "per_experiment_per_node_baseline_mean_and_sample_std"
    ) or features.get("zero_scale_fallback") != 1.0:
        raise ValueError("Orebro release feature calibration changed")
    detectors = value.get("detectors", {})
    if _pairs(detectors.get("mechanisms"), "name", "parameter") != DETECTOR_RECIPES:
        raise ValueError("Orebro release detector roster changed")
    if detectors != {
        "mechanisms": detectors.get("mechanisms"),
        "expected_parallel_spec_count": 54,
        "fixed_slow_ewma_retention": 0.9,
        "fixed_bernoulli_exceedance_z": 2.0,
        "threshold_fit": "nextafter_max_fit_pre_release_score",
    }:
        raise ValueError("Orebro release detector semantics changed")
    if value.get("selection") != {
        "detector_selection": "leave_one_whole_quality_checked_train_experiment_out",
        "primary_order": [
            "mean_decision_loss_s", "false_alarm_rate", "miss_rate", "compute_proxy_ops", "identity"
        ],
        "refit": "all_quality_checked_train_experiments_before_consumed_validation",
    }:
        raise ValueError("Orebro release selection changed")
    reporting = value.get("reporting", {})
    if reporting != {
        "reporter_budget_k": 4,
        "payload_bytes_per_report": 1,
        "candidate": "all_node_local_first_crossing_alarm",
        "controls": [
            "greedy_train_static_k_local_alarm",
            "deterministic_round_robin_k_current_score",
            "no_alarm",
        ],
        "static_search": "forward_greedy_joint_zero_false_threshold",
        "candidate_duplicate_semantics": (
            "all_nodes_crossing_in_first_alarm_block_are_counted"
        ),
        "no_collision_suppression_or_measured_radio_claim": True,
        "all_arms_sense_and_compute_all_27_nodes": True,
        "reference_selection": (
            "lowest_full_train_decision_loss_then_reports_then_control_order"
        ),
    }:
        raise ValueError("Orebro release reporting boundary changed")
    if value.get("metrics") != {
        "false_alarm": "first_alarm_strictly_before_native_release",
        "detection_delay": "first_nonfalse_alarm_block_end_minus_release_start",
        "miss_censor_s": 1230.0,
        "false_alarm_loss_s": 1230.0,
        "full_denominator": "every_experiment_times_every_monitoring_start",
        "report_work": "attempted_one_byte_reports_until_stopping_time",
    }:
        raise ValueError("Orebro release metrics changed")
    if value.get("gate") != {
        "minimum_consumed_validation_mean_task_gain": 0.15,
        "minimum_positive_validation_experiments": 2,
        "candidate_false_alarm_rate_not_above_reference": True,
        "candidate_miss_rate_not_above_reference": True,
        "candidate_report_bytes_not_above_reference": True,
        "task_and_report_gates_are_reported_separately": True,
    }:
        raise ValueError("Orebro release gate changed")
    if value.get("root_cause") != {
        "axes": [
            "data_continuity",
            "local_detector",
            "reporting_coverage",
            "duplicate_alarm_cost",
            "condition_transfer",
        ],
        "task_positive_but_work_negative_action": (
            "design_paid_duplicate_suppression_before_any_learner"
        ),
        "detector_negative_action": "research_or_pivot_without_changing_reporting_policy",
    }:
        raise ValueError("Orebro release root-cause actions changed")
    boundaries = value.get("boundaries", {})
    if boundaries != {
        "consumed_development_validation": True,
        "test_experiments_opened": False,
        "stress_experiment_used_for_selection_or_gate": False,
        "active_sensing_claim": False,
        "measured_radio_energy_latency_claim": False,
        "learner_role_simulator_firmware_or_hardware": False,
    }:
        raise ValueError("Orebro release boundary changed")
    if value.get("output_json") != (
        "outputs/p1r_orebro/orebro_release_detection_root_cause_v1.json"
    ):
        raise ValueError("Orebro release output changed")
    return value


def load_orebro_release_detection_config_text(text: str) -> dict[str, Any]:
    return validate_orebro_release_detection_config(yaml.safe_load(text))


def load_orebro_release_detection_config(path: str | Path) -> dict[str, Any]:
    return load_orebro_release_detection_config_text(Path(path).read_text(encoding="utf-8"))


__all__ = [
    "DETECTOR_RECIPES",
    "FEATURE_RECIPES",
    "SCHEMA",
    "load_orebro_release_detection_config",
    "load_orebro_release_detection_config_text",
    "validate_orebro_release_detection_config",
]
