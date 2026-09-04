"""Frozen configuration boundary for held-year common-mode fault monitoring."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import yaml


SCHEMA = "autorole.battledim-common-mode-fault-monitoring.v1"
MECHANISMS = (
    "raw_fixed_probe",
    "raw_ewma_fixed_probe",
    "common_ols_fixed_probe",
    "common_ols_ewma_fixed_probe",
    "common_ols_ewma_sparse_confirm",
    "common_ols_ewma_age_belief",
    "all_node_common_ols_ewma_current",
    "exact_current_fault_label",
)
REPORT_LIMITED = MECHANISMS[:6]
PRIVILEGED = MECHANISMS[6:]


def _exact(value: Mapping[str, Any], key: str, expected: object) -> None:
    if value.get(key) != expected:
        raise ValueError(f"BattLeDIM common-mode {key} changed")


def _cases(
    value: object,
    expected: tuple[tuple[str, int, float, int | None, int | None], ...],
) -> list[dict[str, Any]]:
    if not isinstance(value, list) or len(value) != len(expected):
        raise ValueError("BattLeDIM common-mode case roster changed")
    output: list[dict[str, Any]] = []
    for raw, row in zip(value, expected, strict=True):
        case_id, seed, severity, start, stop = row
        fields = {"case_id", "seed", "severity_train_scale"}
        if start is not None:
            fields |= {"start_step", "stop_step"}
        if not isinstance(raw, dict) or set(raw) != fields:
            raise ValueError("BattLeDIM common-mode case fields changed")
        if (
            raw["case_id"] != case_id
            or raw["seed"] != seed
            or float(raw["severity_train_scale"]) != severity
            or (start is not None and raw["start_step"] != start)
            or (stop is not None and raw["stop_step"] != stop)
        ):
            raise ValueError("BattLeDIM common-mode case value changed")
        output.append(dict(raw))
    return output


def validate_common_mode_config(value: object) -> dict[str, Any]:
    if not isinstance(value, dict) or value.get("schema") != SCHEMA:
        raise ValueError("BattLeDIM common-mode schema is unsupported")
    _exact(
        value,
        "source",
        {
            "dataset_id": "battledim",
            "development_pressure_sha256": "7782d890a7195699be94ddc01cba392da7ca285908afff619065a9616e04dcae",
            "development_leakage_sha256": "e1abd9d549a18880d8ae704dc90c06c8a3d5aecbd2541fa091548ef392084ba6",
            "evaluation_pressure_sha256": "a4af6616059cc9b366bbab76d880b2c772df544970c6ff4d4a29a58704ce05b1",
            "evaluation_leakage_sha256": "b2ffe56b6c2f3b6cdb6aae9aeb30b9c425ba911fff8e3716ae543a56ff7576cd",
            "network_sha256": "a7551b86745f4cc3433c78e60023077fa1386947d4d35372ffd3a0405622b436",
            "parent_evidence_id": "autorole-p1r-battledim-joint-fault-signal-matrix-v1-20260903",
            "parent_result": "outputs/p1r_battledim/battledim_joint_fault_signal_matrix_v1.json",
            "parent_result_sha256": "a3f12a9cf18d351622136d63bc54f660444061a7331ca1bb150c7d21f8054242",
        },
    )
    development = value.get("development")
    if not isinstance(development, dict):
        raise ValueError("BattLeDIM common-mode development section is absent")
    if development.get("base_spatial_fit") != {"start_step": 0, "stop_step": 2310}:
        raise ValueError("BattLeDIM common-mode base fit changed")
    if development.get("common_mode_fit") != {
        "start_step": 0,
        "stop_step": 105120,
        "source_sensor_faults": "none",
    }:
        raise ValueError("BattLeDIM common-mode common fit changed")
    _cases(
        development.get("controlled_tapes"),
        (
            ("development_0", 74101, 1.0, 2310, 51571),
            ("development_1", 74117, 1.5, 2310, 51571),
            ("development_2", 74201, 0.75, 51571, 105120),
            ("development_3", 74209, 0.75, 51571, 105120),
            ("development_4", 74219, 1.0, 51571, 105120),
            ("development_5", 74231, 1.0, 51571, 105120),
            ("development_6", 74243, 1.25, 51571, 105120),
            ("development_7", 74257, 1.25, 51571, 105120),
        ),
    )
    evaluation = value.get("evaluation")
    if not isinstance(evaluation, dict):
        raise ValueError("BattLeDIM common-mode evaluation section is absent")
    if evaluation.get("year") != 2019 or evaluation.get("expected_steps") != 105120:
        raise ValueError("BattLeDIM common-mode held year changed")
    if evaluation.get("first_open_only_after_committed_config") is not True:
        raise ValueError("BattLeDIM common-mode held-year cut changed")
    _cases(
        evaluation.get("controlled_tapes"),
        (
            ("evaluation_0", 85101, 0.75, None, None),
            ("evaluation_1", 85109, 0.75, None, None),
            ("evaluation_2", 85121, 1.0, None, None),
            ("evaluation_3", 85133, 1.0, None, None),
            ("evaluation_4", 85147, 1.25, None, None),
            ("evaluation_5", 85159, 1.25, None, None),
        ),
    )
    _exact(
        value,
        "fault_tapes",
        {
            "families": ["bias", "drift", "stuck"],
            "scale": "development_clean_weekly_residual_mad",
            "season_steps": 2016,
            "minimum_scale_m": 0.01,
            "interval_placement": "evenly_spaced_then_seeded_node_permutation_independent_of_leak_labels",
            "interval_prefix_steps": 500,
            "interval_suffix_steps": 500,
            "duration_steps": 288,
            "recovery_steps": 144,
        },
    )
    _exact(
        value,
        "mechanisms",
        {
            "reports_per_step": 4,
            "hydraulic_neighbors_per_target": 3,
            "roster": list(MECHANISMS),
            "report_limited": list(REPORT_LIMITED),
            "privileged_diagnostics": list(PRIVILEGED),
            "peer_common_definition": "median_peer_residual_using_only_the_other_two_paid_peers",
            "common_mode_model": "per_target_ols_target_residual_on_peer_common_fit_on_uncorrupted_2018",
            "common_mode_score": "positive_part_of_target_residual_minus_fitted_common_component",
            "ewma_current_weight": 0.75,
            "unobserved_score_state": "hold_last_observation",
            "fixed_probe_order": "ascending_target_id",
            "sparse_confirmation": {
                "trigger_healthy_quantile": 0.95,
                "one_slot_every_steps": 8,
                "at_most_one_pending_per_target": True,
            },
            "age_belief": {
                "trigger_healthy_quantile": 0.95,
                "forced_exploration_max_age_steps": 66,
                "maximum_consecutive_exploit_steps": 4,
            },
        },
    )
    _exact(
        value,
        "fit_grid",
        {
            "healthy_observation_quantiles": [0.99, 0.995, 0.999],
            "positive_observations_required": [1, 2, 3],
            "maximum_false_positive_observation_rate": 0.01,
            "selection": "maximum_interval_recall_then_minimum_censored_delay_then_false_positive_rate_then_grid_order",
        },
    )
    if set(value.get("metrics", {})) != {
        "full_node_step_score_auprc",
        "observed_sample_auprc",
        "interval_detection_and_recovery_full_denominator",
        "family_and_severity_breakdown",
        "native_leak_onset_confusion",
        "process_onset_window_steps",
        "report_peer_switch_and_dwell_work",
    } or value["metrics"]["process_onset_window_steps"] != 288 or not all(
        item is True
        for key, item in value["metrics"].items()
        if key != "process_onset_window_steps"
    ):
        raise ValueError("BattLeDIM common-mode metrics changed")
    decision = value.get("decision")
    if not isinstance(decision, dict) or decision != {
        "primary_candidate": "common_ols_ewma_fixed_probe",
        "primary_reference": "raw_fixed_probe",
        "minimum_case_relative_auprc_gain": 0.10,
        "minimum_absolute_auprc": 0.50,
        "minimum_interval_recall": 0.75,
        "minimum_evaluation_cases_passing": 5,
        "maximum_false_positive_observation_rate": 0.01,
        "require_delay_and_recall_noninferior_to_reference": True,
        "dynamic_candidate": "common_ols_ewma_sparse_confirm",
        "dynamic_reference": "common_ols_ewma_fixed_probe",
        "dynamic_minimum_case_relative_auprc_gain": 0.05,
        "dynamic_require_all_task_metrics_noninferior": True,
        "if_primary_and_dynamic_pass": "ADVANCE_CAUSAL_COMMON_MODE_AND_ADAPTIVE_SENSING",
        "if_only_primary_passes": "ADVANCE_CAUSAL_COMMON_MODE_FAULT_MONITORING_WITHOUT_ADAPTIVE_ROLE_CLAIM",
        "otherwise": "REWORK_OR_CLOSE_BATTLEDIM_CONTROLLED_SENSOR_FAULT_ROUTE",
    }:
        raise ValueError("BattLeDIM common-mode decision changed")
    if set(value.get("boundaries", {})) != {
        "all_2018_is_consumed_development",
        "evaluation_2019_is_held_until_this_config_is_committed",
        "sensor_faults_are_controlled_train_scaled_interventions_not_native_labels",
        "evaluation_native_process_year_is_real_battledim_2019",
        "hydraulic_graph_is_a_sensing_prior_not_a_radio_graph",
        "all_node_and_exact_label_rows_are_not_selectable",
        "no_learner_simulator_firmware_radio_energy_hardware_or_role_claim",
    } or not all(value["boundaries"].values()):
        raise ValueError("BattLeDIM common-mode boundaries changed")
    if value.get("output_json") != (
        "outputs/p1r_battledim/battledim_common_mode_fault_monitoring_2019_v1.json"
    ):
        raise ValueError("BattLeDIM common-mode output changed")
    return value


def load_common_mode_config_text(text: str) -> dict[str, Any]:
    return validate_common_mode_config(yaml.safe_load(text))


def load_common_mode_config(path: str | Path) -> dict[str, Any]:
    return load_common_mode_config_text(Path(path).read_text(encoding="utf-8"))


__all__ = [
    "MECHANISMS",
    "PRIVILEGED",
    "REPORT_LIMITED",
    "load_common_mode_config",
    "load_common_mode_config_text",
]
