"""Fail-closed boundary for frozen BATADAL all-SCADA capacity work."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


SCHEMA = "autorole.batadal-all-scada-modality-capacity-rootcause.v1"

EXPECTED: dict[str, Any] = {
    "schema": SCHEMA,
    "id": "batadal_all_scada_modality_capacity_rootcause_v1",
    "source": {
        "dataset_id": "batadal",
        "dataset03_sha256": "8ca6cb851242254d2605b5a53ba3ba5009e2213a545d65396615f1ce0b426e1b",
        "dataset04_sha256": "4746beab2cfcdb5e68c7fa197a7522aecb70189d61dcc3eb1f870d2ce387068b",
        "ctown_sha256": "9198b0bb43f551b29bfb550e206ff95f1df220118fc0068c7f130cec78d58d9e",
        "attack_schedule_sha256": "18d21b6404e0384a8e7cb32389282e92c5cf67d9d7509491332a7dc3c4b7e1f3",
    },
    "parents": {"calibrated_fusion": {"config": {"path": "configs/tasks/batadal_tail_calibrated_fusion_rootcause_v1.yaml", "sha256": "fb01161581aca2a436aa67c888cf48d8d4c51430186e1a6f375509d04461353c"}, "result": {"path": "outputs/p1r_batadal/batadal_tail_calibrated_fusion_rootcause_v1.json", "sha256": "dbd92de8d0fa841796c89a6e28575680ae71debe9a6d4192f3a9092d844e142c"}, "execution_commit": "98ea12d8a5714b7ff23aa19d5de26205dd9ac60b", "expected_decision": "REJECT_CALIBRATED_PRESSURE_TASK_SIGNAL", "expected_all12": {"threshold": 32.37176033283502, "episode_hits": [False, False, True, True, False, False, False]}}},
    "split": {"normal_fit_rows": [0, 7008], "model_target_start": 24, "d0_fit_rows": [24, 7008], "tail_reference_rows": [7008, 7884], "tail_reference_count": 876, "aggregate_threshold_rows": [7884, 8761], "aggregate_threshold_count": 877, "development_rows": 4177, "development_warmup_rows": 24, "development_role": "consumed_scoring_only", "sealed_test_opened": False},
    "modalities": {"groups": {"levels": {"count": 7, "kind": "continuous"}, "flows": {"count": 12, "kind": "continuous"}, "statuses": {"count": 12, "kind": "binary", "allowed_values": [0, 1]}, "pressures": {"count": 12, "kind": "continuous"}}, "pressure_only_groups": ["pressures"], "all_scada_groups": ["levels", "flows", "statuses", "pressures"], "expected_all_columns": 43},
    "detectors": {"seasonal_marginal": {"continuous": "hour_median_absolute_deviation", "binary_status": "laplace_smoothed_probability_status_given_hour", "status_formula": "negative_log_count_plus_1_over_total_plus_2"}, "causal_ridge_predictive": {"lags": [1, 24], "hour_indicators": 24, "alpha": 0.01, "objective": "frobenius_squared_error_over_n_plus_alpha_times_squared_nonintercept_frobenius_norm", "continuous_lag_predictors": "fit_only_population_standardized", "zero_std": "use_one_and_record", "binary_lag_and_hour_indicators": "raw", "intercept": "unpenalized", "continuous_target": "standardized", "continuous_score": "absolute_residual", "binary_status": "laplace_smoothed_probability_state_given_hour_and_previous_state", "status_formula": "negative_log_count_plus_1_over_total_plus_2"}},
    "tail_mapping": {"direction": "upper_tail", "p_value": "add_one_empirical_p_equals_1_plus_count_reference_score_ge_score_over_n_plus_1", "reference_count": 876, "denominator": 877},
    "aggregation": {"statistic": "mean_negative_natural_log_p"},
    "alarm": {"calibration_quantile": 0.99, "quantile_method": "higher", "comparison": "strict_greater_than", "persistence_hours": 2, "refractory_hours": 24, "refractory_separation": "strictly_greater_than_24_hours", "first_24_hours": "forced_safe_for_full_official_metrics", "legacy_replay": "historical_full_convention"},
    "cells": ["pressure_seasonal", "all_scada_seasonal", "pressure_predictive", "all_scada_predictive"],
    "gate": {"eligible_all_scada_cells": ["all_scada_seasonal", "all_scada_predictive"], "required_episode_hits": 7, "maximum_evaluable_false_alarms_per_1000_safe_hours": 10.0, "attribution": "paired_within_detector_conditional_not_group_causal", "excludes_first_24_hours_from_safe_hour_denominator": True},
    "reporting": {"report_official_and_evaluable_exposure": True, "group_contributions": "explanatory_only", "no_group_causal_attribution_or_subset_selection": True},
    "cost": {"maximum_seconds": 180.0, "maximum_memory_gib": 1.0, "numerical_threads": 1},
    "output_json": "outputs/p1r_batadal/batadal_all_scada_modality_capacity_rootcause_v1.json",
    "boundaries": {"no_k4_arm": True, "no_oracle_arm": True, "no_shift_null": True, "no_role_claim": True, "sealed_test_not_opened": True, "all_scada_is_centralized_rootcause_only": True, "pressure12_is_matched_homogeneous_node_control": True, "dataset04_is_consumed_development_not_confirmation": True, "no_dataset04_tuning_or_reselection": True},
}


def _exact(actual: object, expected: object) -> bool:
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(_exact(actual[key], item) for key, item in expected.items())
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(_exact(item, reference) for item, reference in zip(actual, expected))
    return actual == expected


def load_text(text: str) -> dict[str, Any]:
    value = yaml.safe_load(text)
    if not _exact(value, EXPECTED):
        raise ValueError("BATADAL all-SCADA modality-capacity config changed")
    return value


def load(path: str | Path) -> dict[str, Any]:
    return load_text(Path(path).read_text(encoding="utf-8"))


__all__ = ["SCHEMA", "EXPECTED", "load", "load_text"]
