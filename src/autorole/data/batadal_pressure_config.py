"""Immutable configuration boundary for the BATADAL pressure screen."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from autorole.data.batadal import (
    ATTACK_SOURCE_SHA256,
    DEVELOPMENT_SHA256,
    NETWORK_SHA256,
    TRAIN_SHA256,
)


SCHEMA = "autorole.batadal-pressure-suitability.v1"
LEGAL_K4_CONTROLS = ("graph_kcenter_fixed_k4", "deterministic_round_robin_k4")


def _validate_config(value: object) -> dict[str, Any]:
    if not isinstance(value, dict) or value.get("schema") != SCHEMA:
        raise ValueError("BATADAL pressure-suitability schema is unsupported")
    if value.get("id") != "batadal_pressure_suitability_v1":
        raise ValueError("BATADAL pressure-suitability identity changed")
    if value.get("source") != {
        "dataset_id": "batadal",
        "dataset03_sha256": TRAIN_SHA256,
        "dataset04_sha256": DEVELOPMENT_SHA256,
        "network_sha256": NETWORK_SHA256,
        "attack_schedule_sha256": ATTACK_SOURCE_SHA256,
        "official_rules_url": "https://www.batadal.net/images/rules.pdf",
    }:
        raise ValueError("BATADAL pressure-suitability source identity changed")
    if value.get("split") != {
        "dataset03_fit_fraction": 0.8,
        "dataset03_remainder": "normal_calibration",
        "dataset04_role": "consumed_continuous_development_once_after_freeze",
        "reset": "dataset_boundary_only",
        "sealed_test_opened": False,
    }:
        raise ValueError("BATADAL pressure-suitability split changed")
    if value.get("detector") != {
        "family": "local_hour_of_day_median_absolute_innovation",
        "hours_per_day": 24,
        "scale": "1.4826_times_hour_node_MAD",
        "scale_floor": "none_fail_closed",
        "current_local_pressure_available": True,
        "other_current_pressures_available": False,
    }:
        raise ValueError("BATADAL pressure-suitability detector changed")
    if value.get("alarm") != {
        "calibration_quantile": 0.99,
        "quantile_method": "higher",
        "arm_statistic": "maximum_reported_local_score",
        "persistence_hours": 2,
        "refractory_hours": 24,
    }:
        raise ValueError("BATADAL pressure-suitability alarm rule changed")
    if value.get("reporting") != {
        "nodes": 12,
        "reports_per_hour_k4": 4,
        "logical_bytes_per_score": 2,
        "control_messages_fixed_arms": 0,
    }:
        raise ValueError("BATADAL pressure-suitability reporting budget changed")
    if tuple(value.get("arms", ())) != (
        *LEGAL_K4_CONTROLS,
        "all12_pressure_ceiling",
        "per_attack_exact_hindsight_fixed_k4_oracle",
    ):
        raise ValueError("BATADAL pressure-suitability arm roster changed")
    oracle = value.get("oracle")
    if not isinstance(oracle, dict) or oracle.get("subsets") != 495 or oracle.get(
        "deployable"
    ) is not False:
        raise ValueError("BATADAL pressure-suitability oracle changed")
    if oracle.get("selection_key") != [
        "miss",
        "operational_censored_delay",
        "negative_active_hours_within_interval",
        "global_nonattack_emitted_alarms",
        "lexical_subset",
    ]:
        raise ValueError("BATADAL pressure-suitability oracle key changed")
    if oracle.get("global_fixed_selection_key") != [
        "misses",
        "mean_operational_censored_delay",
        "negative_total_active_hours_within_intervals",
        "global_nonattack_emitted_alarms",
        "lexical_subset",
    ]:
        raise ValueError("BATADAL pressure-suitability global oracle key changed")
    if value.get("metrics") != {
        "truth": "official_seven_inclusive_hour_intervals",
        "pointwise_alarm_state_for_confusion": "persisted_before_refractory",
        "emitted_event_for_episode_timing_and_false_alarm_rate": (
            "persisted_after_refractory"
        ),
        "score_names": [
            "operational_episode_recall",
            "operational_censored_delay_hours",
            "classification_S_TTD",
            "operational_S_TTD",
            "S_CM",
            "classification_combined_S",
            "operational_adapted_combined_S",
            "F1",
            "emitted_false_alarms_per_1000_nonattack_hours",
            "redundant_emitted_alarms",
        ],
    }:
        raise ValueError("BATADAL pressure-suitability metrics changed")
    if value.get("gate") != {
        "all12_required_episode_hits": 7,
        "all12_maximum_false_alarms_per_1000_nonattack_hours": 10.0,
        "oracle_maximum_relative_mean_delay": 0.8,
        "oracle_minimum_episode_wins_vs_each_comparator": 5,
        "oracle_requires_no_more_misses": True,
        "require_gap_over_hindsight_best_global_fixed": True,
        "required_reports_per_hour": 4,
    }:
        raise ValueError("BATADAL pressure-suitability gate changed")
    if value.get("cost") != {
        "projected_upper_seconds": 10.0,
        "maximum_pilot_seconds": 180.0,
        "numerical_threads": 1,
    }:
        raise ValueError("BATADAL pressure-suitability cost bound changed")
    if value.get("output_json") != (
        "outputs/p1r_batadal/batadal_pressure_suitability_v1.json"
    ):
        raise ValueError("BATADAL pressure-suitability output changed")
    if value.get("boundaries") != {
        "dataset04_is_consumed_development_not_confirmation": True,
        "partial_ATT_FLAG_is_reconciliation_only": True,
        "official_truth_never_enters_fit_threshold_or_legal_selection": True,
        "oracle_is_privileged_opportunity_only": True,
        "pressure_only_is_weaker_than_all_SCADA_prior_art": True,
        "hydraulic_graph_is_not_radio_or_energy_evidence": True,
        "no_role_learner_persistent_state_int8_hardware_or_deployment_claim": True,
    }:
        raise ValueError("BATADAL pressure-suitability boundaries changed")
    return value


def load_batadal_pressure_config_text(text: str) -> dict[str, Any]:
    return _validate_config(yaml.safe_load(text))


def load_batadal_pressure_config(path: str | Path) -> dict[str, Any]:
    return load_batadal_pressure_config_text(Path(path).read_text(encoding="utf-8"))


__all__ = [
    "LEGAL_K4_CONTROLS",
    "SCHEMA",
    "load_batadal_pressure_config",
    "load_batadal_pressure_config_text",
]
