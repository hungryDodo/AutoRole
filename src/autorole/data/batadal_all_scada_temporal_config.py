"""Fail-closed boundary for the frozen BATADAL temporal-accumulation route."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


SCHEMA = "autorole.batadal-all-scada-temporal-accumulation-rootcause.v1"

EXPECTED: dict[str, Any] = {
    "schema": SCHEMA,
    "id": "batadal_all_scada_temporal_accumulation_rootcause_v1",
    "source": {
        "dataset_id": "batadal",
        "dataset03_sha256": "8ca6cb851242254d2605b5a53ba3ba5009e2213a545d65396615f1ce0b426e1b",
        "dataset04_sha256": "4746beab2cfcdb5e68c7fa197a7522aecb70189d61dcc3eb1f870d2ce387068b",
        "ctown_sha256": "9198b0bb43f551b29bfb550e206ff95f1df220118fc0068c7f130cec78d58d9e",
        "attack_schedule_sha256": "18d21b6404e0384a8e7cb32389282e92c5cf67d9d7509491332a7dc3c4b7e1f3",
    },
    "parents": {
        "all_scada_modality_capacity": {
            "config": {"path": "configs/tasks/batadal_all_scada_modality_capacity_rootcause_v1.yaml", "sha256": "2c8b03c1ea8473001407b19adda81488c1ac54bb3ccd9a8c96be611662c0ba09"},
            "result": {"path": "outputs/p1r_batadal/batadal_all_scada_modality_capacity_rootcause_v1.json", "sha256": "e9eef90e9caa11de9b20ce11251eb1344869ebb273a38a08b98acd8bd678a7e3"},
            "execution_commit": "21d006aaeeee0689eceddfc61c0782f1971d0205",
            "expected_decision": "REJECT_ALL_SCADA_TASK_SIGNAL",
            "expected_all_scada_predictive": {"threshold": 1.5618822324426136, "episode_hits": [True, True, True, True, True, True, False], "evaluable_false_alarms_per_1000_safe_hours": 0.0},
        }
    },
    "split": {"normal_fit_rows": [0, 7008], "model_target_start": 24, "tail_reference_rows": [7008, 7884], "tail_reference_count": 876, "selector_rows": [7884, 8322], "selector_count": 438, "monitor_rows": [8322, 8761], "monitor_count": 439, "development_rows": 4177, "development_warmup_rows": 24, "development_role": "consumed_scoring_only", "sealed_test_opened": False},
    "statistic": {"score": "frozen_parent_all_scada_causal_predictive", "columns": 43, "detector": "causal_ridge_predictive", "aggregation": "mean_negative_natural_log_node_empirical_p", "base_threshold_source": "selector_q99", "base_threshold_quantile": 0.99, "base_threshold_quantile_method": "higher"},
    "alarm": {"comparison": "strict_greater_than", "direct_active": True, "refractory_hours": 24, "refractory_separation": "strictly_greater_than_24_hours", "first_24_hours": "forced_safe_for_full_official_metrics", "reset_each_split": True},
    "arms": {
        "exact_control": {"kind": "consecutive", "persistence_hours": 2, "diagnostic": False, "eligible": False},
        "split_consecutive2_control": {"kind": "consecutive", "threshold": "selector_q99_higher", "persistence_hours": 2, "diagnostic": False, "eligible": True},
        "persistence1_diagnostic": {"kind": "consecutive", "persistence_hours": 1, "diagnostic": True, "eligible": False},
        "count_2ofW": {"kind": "finite_window_count", "selector_base": "q99_higher", "comparison": "strict_greater_than", "candidates": [3, 4, 6, 8, 12, 24], "required_crossings": 2, "window_causality": "inclusive_causal_window", "selection": "largest_W_with_zero_selector_emissions", "direct_active": True, "refractory_hours": 24, "refractory_separation": "strictly_greater_than_24_hours", "fail_closed_if_none": True},
        "ewma_normalized_excess": {"kind": "ewma", "window_source": "count_2ofW", "normalized_excess": "max_0_score_over_base_threshold_minus_1", "lambda": "2_over_W_plus_1", "initial_value": 0.0, "reset_each_split": True, "update_before_compare": True, "selector_threshold": "q99_higher", "comparison": "strict_greater_than", "direct_active": True, "refractory_hours": 24, "refractory_separation": "strictly_greater_than_24_hours", "fail_closed_if_count_window_none": True},
    },
    "gate": {"successor_selector_maximum_false_alarms_per_1000_safe_hours": 10.0, "successor_monitor_maximum_false_alarms_per_1000_safe_hours": 10.0, "development_required_episode_hits": 7, "development_required_episode_total": 7, "development_maximum_evaluable_false_alarms_per_1000_safe_hours": 10.0, "requires_selector_and_monitor_false_rate": True, "selection_uses_dataset04": False, "temporal_specific_signal_requires_split_consecutive2_control_failure": True, "sealed_test_opened": False},
    "cost": {"maximum_seconds": 180.0, "maximum_memory_gib": 1.0, "numerical_threads": 1},
    "output_json": "outputs/p1r_batadal/batadal_all_scada_temporal_accumulation_rootcause_v1.json",
    "boundaries": {"dataset04_is_consumed_post_inspection_development_only": True, "temporal_parameters_use_dataset03_selector_and_monitor_only": True, "no_fresh_validation": True, "no_novelty_claim": True, "no_arl_claim": True, "no_eprocess": True, "no_role_claim": True, "no_topology_claim": True, "no_radio_claim": True, "no_energy_claim": True, "no_int8_claim": True, "no_hardware_claim": True, "no_deployment_claim": True, "no_sealed_test": True},
}


def _exact(actual: object, expected: object) -> bool:
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(_exact(actual[key], item) for key, item in expected.items())
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(_exact(item, reference) for item, reference in zip(actual, expected))
    return actual == expected


def validate(value: object) -> dict[str, Any]:
    """Return the exact frozen mapping or fail closed."""

    if not _exact(value, EXPECTED):
        raise ValueError("BATADAL temporal-accumulation config changed")
    return value


def load_text(text: str) -> dict[str, Any]:
    return validate(yaml.safe_load(text))


def load(path: str | Path) -> dict[str, Any]:
    return load_text(Path(path).read_text(encoding="utf-8"))


__all__ = ["SCHEMA", "EXPECTED", "load", "load_text", "validate"]
