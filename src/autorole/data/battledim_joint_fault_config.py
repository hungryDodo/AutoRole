"""Configuration boundary for the BattLeDIM joint fault-signal diagnostic."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import yaml


SCHEMA = "autorole.battledim-joint-fault-signal-matrix.v1"
MECHANISMS = (
    "static_k4",
    "hydraulic_probe_cycle_k4",
    "fit_predictive_probe_cycle_k4",
    "all_node_local_temporal",
    "all_node_lag1_hydraulic",
    "all_node_current_hydraulic",
    "exact_current_fault_label",
)
REPORT_LIMITED = MECHANISMS[:3]
CAUSAL_DIAGNOSTICS = MECHANISMS[3:5]
PRIVILEGED_DIAGNOSTICS = MECHANISMS[5:]
FAULT_FAMILIES = ("bias", "drift", "stuck")


def _cases(value: object, expected_ids: tuple[str, ...]) -> list[dict[str, Any]]:
    if not isinstance(value, list) or len(value) != len(expected_ids):
        raise ValueError("BattLeDIM joint-fault case roster changed")
    output: list[dict[str, Any]] = []
    seen_seeds: set[int] = set()
    for raw, expected_id in zip(value, expected_ids, strict=True):
        if not isinstance(raw, dict) or set(raw) != {
            "case_id",
            "seed",
            "severity_train_scale",
        }:
            raise ValueError("BattLeDIM joint-fault case fields changed")
        seed = raw["seed"]
        severity = raw["severity_train_scale"]
        if (
            raw["case_id"] != expected_id
            or not isinstance(seed, int)
            or isinstance(seed, bool)
            or seed in seen_seeds
            or not isinstance(severity, (int, float))
            or isinstance(severity, bool)
            or not 0.0 < float(severity) <= 2.0
        ):
            raise ValueError("BattLeDIM joint-fault case value changed")
        seen_seeds.add(seed)
        output.append(dict(raw))
    return output


def _expect_section(config: Mapping[str, Any], key: str, expected: object) -> None:
    if config.get(key) != expected:
        raise ValueError(f"BattLeDIM joint-fault {key} changed")


def validate_joint_fault_config(value: object) -> dict[str, Any]:
    if not isinstance(value, dict) or value.get("schema") != SCHEMA:
        raise ValueError("BattLeDIM joint-fault schema is unsupported")
    _expect_section(
        value,
        "source",
        {
            "dataset_id": "battledim",
            "pressure_sha256": "7782d890a7195699be94ddc01cba392da7ca285908afff619065a9616e04dcae",
            "leakage_sha256": "e1abd9d549a18880d8ae704dc90c06c8a3d5aecbd2541fa091548ef392084ba6",
            "network_sha256": "a7551b86745f4cc3433c78e60023077fa1386947d4d35372ffd3a0405622b436",
            "parent_evidence_id": "autorole-p1r-battledim-reporter-dropout-opportunity-v1-20260903",
            "parent_result": "outputs/p1r_battledim/battledim_reporter_dropout_opportunity_v1.json",
            "parent_result_sha256": "57c7cf0dff848891633a13a6d5783e624553a0008527bee221310d1cca9b4c45",
        },
    )
    _expect_section(
        value,
        "split",
        {
            "clean_model_fit_start_step": 0,
            "clean_model_fit_stop_step": 2310,
            "fit_start_step": 2310,
            "fit_stop_step": 51571,
            "validation_start_step": 51571,
            "validation_stop_step": 105120,
            "evaluation_2019_opened": False,
        },
    )
    fault = value.get("fault_tapes")
    if not isinstance(fault, dict):
        raise ValueError("BattLeDIM joint-fault tape section is absent")
    if tuple(fault.get("families", ())) != FAULT_FAMILIES:
        raise ValueError("BattLeDIM joint-fault families changed")
    expected_fault_scalars = {
        "scale": "clean_weekly_residual_mad",
        "season_steps": 2016,
        "minimum_scale_m": 0.01,
        "interval_placement": (
            "evenly_spaced_then_seeded_node_permutation_independent_of_leak_labels"
        ),
        "interval_prefix_steps": 500,
        "interval_suffix_steps": 500,
        "duration_steps": 288,
        "recovery_steps": 144,
    }
    for key, expected in expected_fault_scalars.items():
        if fault.get(key) != expected:
            raise ValueError(f"BattLeDIM joint-fault tape {key} changed")
    _cases(fault.get("fit_cases"), ("fit_0", "fit_1"))
    _cases(
        fault.get("validation_cases"),
        tuple(f"validation_{index}" for index in range(6)),
    )
    mechanism = value.get("mechanisms")
    if not isinstance(mechanism, dict):
        raise ValueError("BattLeDIM joint-fault mechanisms are absent")
    _expect_section(
        value,
        "mechanisms",
        {
            "reports_per_step": 4,
            "fit_static_reporters": [9, 11, 19, 32],
            "hydraulic_neighbors_per_target": 3,
            "roster": list(MECHANISMS),
            "report_limited": list(REPORT_LIMITED),
            "causal_diagnostics": list(CAUSAL_DIAGNOSTICS),
            "privileged_diagnostics": list(PRIVILEGED_DIAGNOSTICS),
            "unobserved_score_state": "hold_last_observation",
            "probe_action_cut": "deterministic_target_and_peers_fixed_before_current_values",
            "lag1_cut": "own_current_value_plus_neighbor_values_through_previous_step",
        },
    )
    _expect_section(
        value,
        "fit_grid",
        {
            "healthy_observation_quantiles": [0.99, 0.995, 0.999],
            "positive_observations_required": [1, 2, 3],
            "maximum_false_positive_observation_rate": 0.01,
            "selection": (
                "maximum_interval_recall_then_minimum_censored_delay_then_"
                "false_positive_rate_then_grid_order"
            ),
        },
    )
    _expect_section(
        value,
        "metrics",
        {
            "full_node_step_score_auprc": True,
            "observed_sample_auprc": True,
            "interval_detection_delay_with_duration_plus_one_censor": True,
            "recovery_delay_with_tail_plus_one_censor": True,
            "family_breakdown": True,
            "healthy_false_positive_observation_rate": True,
            "healthy_alarm_node_steps_during_native_leak_onsets": True,
            "process_onset_window_steps": 288,
            "report_and_neighbor_message_work": True,
        },
    )
    _expect_section(
        value,
        "decision",
        {
            "current_spatial_minimum_auprc": 0.75,
            "bounded_probe_minimum_auprc": 0.50,
            "bounded_probe_minimum_interval_recall": 0.75,
            "minimum_validation_cases_passing": 5,
            "require_false_positive_observation_rate_at_most": 0.01,
            "if_bounded_probe_passes": "DESIGN_JOINT_MODE_AWARE_CAUSAL_SAMPLER",
            "if_only_current_spatial_passes": "RESEARCH_CAUSAL_SPATIAL_STATE_OR_PHASED_MESSAGES",
            "otherwise": "CLOSE_BATTLEDIM_HIDDEN_SENSOR_CORRUPTION_ROUTE",
        },
    )
    _expect_section(
        value,
        "boundaries",
        {
            "development_2018_only": True,
            "validation_already_consumed": True,
            "evaluation_2019_opened": False,
            "faults_are_train_scaled_controlled_interventions_not_native_battledim_faults": True,
            "hydraulic_graph_is_a_sensing_prior_not_a_radio_graph": True,
            "current_all_node_and_exact_label_rows_are_not_selectable": True,
            "no_learner_simulator_firmware_radio_energy_hardware_or_role_claim": True,
        },
    )
    if value.get("output_json") != (
        "outputs/p1r_battledim/battledim_joint_fault_signal_matrix_v1.json"
    ):
        raise ValueError("BattLeDIM joint-fault output changed")
    return value


def load_joint_fault_config_text(text: str) -> dict[str, Any]:
    return validate_joint_fault_config(yaml.safe_load(text))


def load_joint_fault_config(path: str | Path) -> dict[str, Any]:
    return load_joint_fault_config_text(Path(path).read_text(encoding="utf-8"))


__all__ = [
    "CAUSAL_DIAGNOSTICS",
    "FAULT_FAMILIES",
    "MECHANISMS",
    "PRIVILEGED_DIAGNOSTICS",
    "REPORT_LIMITED",
    "load_joint_fault_config",
    "load_joint_fault_config_text",
]
