"""Fail-closed boundary for frozen BATADAL calibrated-fusion root-cause work."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


SCHEMA = "autorole.batadal-tail-calibrated-fusion-rootcause.v1"
FUSION_NAMES = ("equal_weight_cauchy", "minp_maxlog")

EXPECTED: dict[str, Any] = {
    "schema": SCHEMA,
    "id": "batadal_tail_calibrated_fusion_rootcause_v1",
    "source": {
        "dataset_id": "batadal",
        "dataset03_sha256": "8ca6cb851242254d2605b5a53ba3ba5009e2213a545d65396615f1ce0b426e1b",
        "dataset04_sha256": "4746beab2cfcdb5e68c7fa197a7522aecb70189d61dcc3eb1f870d2ce387068b",
        "ctown_sha256": "9198b0bb43f551b29bfb550e206ff95f1df220118fc0068c7f130cec78d58d9e",
        "attack_schedule_sha256": "18d21b6404e0384a8e7cb32389282e92c5cf67d9d7509491332a7dc3c4b7e1f3",
    },
    "parents": {
        "config": {"path": "configs/tasks/batadal_pressure_suitability_v1.yaml", "sha256": "7f11d5921d8c8ebb4a65c1c30d8b1e651bb835558f6cfbc924affbcb6da99864"},
        "result": {"path": "outputs/p1r_batadal/batadal_pressure_suitability_v1.json", "sha256": "3b5bb4fb3c61423acff9fe250b991e6ebc3aaebe11129875ff7ffbee1914ec15"},
        "execution_commit": "1ec39a42f9191ccb36ae6746e9b5767005583557",
        "expected_decision": "REJECT_FROZEN_SEASONAL_DETECTOR_RULE",
        "expected_all12": {"threshold": 25.846808015572364, "episode_hits": [False] * 7},
    },
    "split": {"normal_fit_rows": [0, 7008], "tail_reference_rows": [7008, 7884], "tail_reference_count": 876, "aggregate_threshold_rows": [7884, 8761], "aggregate_threshold_count": 877, "development_rows": 4177, "development_role": "consumed_scoring_only", "sealed_test_opened": False},
    "detector": {"family": "local_hour_of_day_median_absolute_innovation", "hours_per_day": 24, "scale": "1.4826_times_hour_node_MAD", "scale_floor": "none_fail_closed", "current_local_pressure_available": True, "other_current_pressures_available": False},
    "tail_mapping": {"direction": "upper_tail", "p_value": "add_one_empirical_p_equals_1_plus_count_reference_score_ge_score_over_n_plus_1", "reference_count": 876, "denominator": 877, "marginality": "nodewise"},
    "fusions": {"primary": FUSION_NAMES[0], "sensitivity": FUSION_NAMES[1], "ordered": list(FUSION_NAMES), "equal_weight_cauchy": {"p_clip": [1 / 877, 876 / 877], "statistic": "mean_tan_pi_times_0.5_minus_p"}, "minp_maxlog": {"statistic": "negative_log10_min_p"}},
    "alarm": {"aggregate_calibration_only": True, "calibration_quantile": 0.99, "quantile_method": "higher", "persistence_hours": 2, "refractory_hours": 24},
    "reporting": {"nodes": 12, "reports_per_hour_k4": 4, "logical_bytes_per_score": 2, "arms": ["all12_calibrated_fusion_ceiling", "graph_kcenter_fixed_k4", "deterministic_round_robin_k4", "ideal_current_topk4_diagnostic"], "graph": "fixed", "round_robin": "deterministic", "ideal_current_topk4": {"deployable": False, "priced": False, "purpose": "discovery_diagnostic_only"}},
    "oracle": {"fixed_k": 4, "exact_subsets": 495, "privilege": "per_attack_hindsight_diagnostic_only"},
    "shift_null": {"label_location": "circular_common_offsets", "offsets_inclusive": [1, 4176], "offset_count": 4176, "windows": "circular", "refit_permitted": False, "reuse_fixed_alarm_traces": True, "primary_statistic": "normalized_oracle_vs_global_fixed_delay_advantage", "p_value": "add_one", "alpha": 0.05, "interpretation": "anti_alignment_exploratory_not_confirmatory"},
    "gate": {"primary_fusion": FUSION_NAMES[0], "all12_required_episode_hits": 7, "all12_maximum_false_alarms_per_1000_nonattack_hours": 10.0, "oracle_maximum_relative_mean_delay": 0.8, "oracle_minimum_episode_wins_vs_each_comparator": 5, "oracle_requires_no_more_misses": True, "require_shift_p_at_most": 0.05, "require_shift_statistic_greater_than_zero": True, "sensitivity_cannot_advance_alone": True},
    "cost": {"maximum_seconds": 180.0, "numerical_threads": 1},
    "output_json": "outputs/p1r_batadal/batadal_tail_calibrated_fusion_rootcause_v1.json",
    "boundaries": {"dataset04_is_consumed_development_not_confirmation": True, "no_dataset04_tuning_or_reselection": True, "sealed_test_not_opened": True, "pressure_only_primary_modality": True, "ideal_current_topk_is_nondeployable_and_unpriced": True, "shift_null_is_anti_alignment_exploratory_not_confirmatory": True, "no_role_radio_energy_int8_hardware_or_deployment_claim": True},
}


def _exact(actual: object, expected: object) -> bool:
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(
            _exact(actual[key], item) for key, item in expected.items()
        )
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(
            _exact(item, reference) for item, reference in zip(actual, expected)
        )
    return actual == expected


def load_text(text: str) -> dict[str, Any]:
    value = yaml.safe_load(text)
    if not _exact(value, EXPECTED):
        raise ValueError("BATADAL calibrated-fusion root-cause config changed")
    return value


def load(path: str | Path) -> dict[str, Any]:
    return load_text(Path(path).read_text(encoding="utf-8"))


__all__ = ["FUSION_NAMES", "SCHEMA", "load", "load_text"]
