"""Strict configuration parser for the BattLeDIM reporter-dropout matrix."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


SCHEMA = "autorole.battledim-reporter-dropout-opportunity.v1"
ARM_ROSTER = (
    "no_replacement_k3",
    "hydraulic_nearest_spare",
    "clean_correlation_spare",
    "fit_task_spare",
    "fit_split_stable_spare",
    "deterministic_round_robin_skip",
    "causal_current_tail_skip",
    "validation_task_spare",
    "validation_strict_spare",
)
LEGAL_ARMS = ARM_ROSTER[1:6]
UNACCOUNTED_ARMS = (ARM_ROSTER[6],)
PRIVILEGED_ARMS = ARM_ROSTER[7:]


def _exact(value: dict[str, Any], key: str, expected: Any) -> None:
    if value.get(key) != expected:
        raise ValueError(f"BattLeDIM reporter-dropout {key} changed")


def load_reporter_dropout_config_text(text: str) -> dict[str, Any]:
    value = yaml.safe_load(text)
    if not isinstance(value, dict) or value.get("schema") != SCHEMA:
        raise ValueError("BattLeDIM reporter-dropout schema is unsupported")
    _exact(
        value,
        "parent",
        {
            "config": "configs/tasks/battledim_continuous_mechanism_matrix.yaml",
            "config_sha256": "36a8bc54b69a40fb00b2092827c26dccc144e0d37fcd5d03838f20a48a0f30d8",
            "result": "outputs/p1r_battledim/battledim_continuous_mechanism_matrix_v1.json",
            "result_sha256": "701e9ea5d4f16b11c4326b5b3e290e94a5e663507840ebe1b71429bbda8ad48b",
            "evidence_id": "autorole-p1r-battledim-continuous-mechanism-matrix-v1-20260903",
        },
    )
    _exact(
        value,
        "source",
        {
            "dataset_id": "battledim",
            "record": "10.5281/zenodo.4017659",
            "pressure_sha256": "7782d890a7195699be94ddc01cba392da7ca285908afff619065a9616e04dcae",
            "leakage_sha256": "e1abd9d549a18880d8ae704dc90c06c8a3d5aecbd2541fa091548ef392084ba6",
            "network_sha256": "a7551b86745f4cc3433c78e60023077fa1386947d4d35372ffd3a0405622b436",
        },
    )
    _exact(
        value,
        "fault",
        {
            "family": "obvious_permanent_reporter_dropout",
            "affected_reporter_indices": [9, 11, 19, 32],
            "affected_reporter_ids": ["n229", "n296", "n495", "n769"],
            "scope": "entire_fit_and_consumed_validation_stream",
            "identity_selection": "exhaustive_over_parent_fit_selected_static_k4",
            "independent_of_leak_labels": True,
            "current_availability_observable": True,
            "no_recovery_claim": True,
        },
    )
    _exact(
        value,
        "matrix",
        {
            "nuisance_budget_per_fit_event": 2,
            "arms": list(ARM_ROSTER),
            "legal_arms": list(LEGAL_ARMS),
            "unaccounted_diagnostic_arms": list(UNACCOUNTED_ARMS),
            "privileged_arms": list(PRIVILEGED_ARMS),
            "statistic": "selected_correlated_hotelling",
            "operating_point": "fit_only_alarm_grid",
            "fit_task_order": "delay_then_misses_then_nuisance_then_localization_then_node",
            "split_stable_order": "worst_fit_half_delay_then_half_gap_then_full_fit_order",
            "validation_oracle_is_post_outcome_and_never_selectable": True,
        },
    )
    _exact(
        value,
        "decision",
        {
            "minimum_aggregate_delay_gain": 0.15,
            "minimum_fault_cases_at_15_percent_gain": 3,
            "minimum_event_cases_at_15_percent_gain": 20,
            "require_no_more_pooled_false_positives": True,
            "require_no_more_pooled_redundant_alarms": True,
            "require_no_more_pooled_false_negatives": True,
            "require_no_worse_mean_censored_localization": True,
            "if_legal_passes": "DESIGN_PAID_CAUSAL_REPORTER_REPLACEMENT",
            "if_only_privileged_passes": "RESEARCH_TRANSFERABLE_REPORTER_VALUE_MODEL",
            "otherwise": "CLOSE_OBVIOUS_DROPOUT_REPLACEMENT_ON_BATTLEDIM",
        },
    )
    _exact(
        value,
        "research_basis",
        {
            "robust_water_sensor_placement": "https://doi.org/10.1061/(ASCE)WR.1943-5452.0001596",
            "controlled_quickest_detection": "https://doi.org/10.1109/JSAIT.2024.3362324",
            "value_of_information_placement": "https://doi.org/10.1061/(ASCE)WR.1943-5452.0001578",
        },
    )
    _exact(
        value,
        "boundaries",
        {
            "official_2018_consumed_development_only": True,
            "evaluation_2019_opened": False,
            "no_bias_stuck_or_intermittent_fault_in_this_matrix": True,
            "no_post_validation_legal_arm_selection": True,
            "no_learner_simulator_firmware_radio_energy_ble_ppk2_or_hardware": True,
            "replacement_k4_has_one_more_report_than_no_replacement_k3": True,
            "task_opportunity_does_not_establish_paid_resource_admission": True,
            "every_subset_alarm_grid_row_retained": True,
        },
    )
    _exact(
        value,
        "output_json",
        "outputs/p1r_battledim/battledim_reporter_dropout_opportunity_v1.json",
    )
    return value


def load_reporter_dropout_config(path: str | Path) -> dict[str, Any]:
    return load_reporter_dropout_config_text(Path(path).read_text(encoding="utf-8"))


__all__ = [
    "ARM_ROSTER",
    "LEGAL_ARMS",
    "PRIVILEGED_ARMS",
    "SCHEMA",
    "UNACCOUNTED_ARMS",
    "load_reporter_dropout_config",
    "load_reporter_dropout_config_text",
]
