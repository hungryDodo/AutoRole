"""Frozen boundary for the consumed-year robust-quantile diagnostic."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import yaml


SCHEMA = "autorole.battledim-robust-quantile-diagnostic.v1"
LEGAL_FAMILIES = (
    "frozen_common_ols_ewma",
    "causal_rolling_node_512_q99",
    "causal_hard_reject_node_512_q99",
    "causal_winsor_node_512_q99_cap2",
    "stochastic_global_q99",
    "stochastic_per_node_q99",
)
PRIVILEGED_FAMILIES = (
    "privileged_fault_label_excluded_node_512_q99",
    "privileged_clean_twin_node_512_q99",
)
ETA_GRID = (0.02, 0.05, 0.10, 0.20)
PERSISTENCE_GRID = (1, 2, 3)


def _exact(value: Mapping[str, Any], key: str, expected: object) -> None:
    if value.get(key) != expected:
        raise ValueError(f"BattLeDIM robust-quantile {key} changed")


def validate_robust_quantile_config(value: object) -> dict[str, Any]:
    if not isinstance(value, dict) or value.get("schema") != SCHEMA:
        raise ValueError("BattLeDIM robust-quantile schema is unsupported")
    _exact(
        value,
        "source",
        {
            "parent_config": "configs/tasks/battledim_online_calibration_diagnostic.yaml",
            "parent_config_sha256": "633402478382cde8ff40aabca708a2facfa7fdedca691709ef109022ba47f843",
            "parent_result": "outputs/p1r_battledim/battledim_online_calibration_diagnostic_v1.json",
            "parent_result_sha256": "322faea3ccad38aeb65d239f87e370f4ee8506b12b1096ab1f23ca6953febe06",
            "common_mode_config": "configs/tasks/battledim_common_mode_fault_monitoring.yaml",
            "common_mode_config_sha256": "a579ffd96641dcd1147b69040a8f088fff963bc524f9c86eb0d7347ea3376565",
            "development_year": 2018,
            "diagnostic_year": 2019,
        },
    )
    _exact(
        value,
        "data_semantics",
        {
            "development_cases": "inherit_exact_parent_8_case_roster",
            "diagnostic_cases": "inherit_exact_parent_6_case_roster",
            "diagnostic_year_was_already_opened": True,
            "all_results_are_exploratory": True,
            "controlled_fault_tapes_and_paid_k4_schedule": "unchanged_from_parent",
            "clean_commissioning_prefix_steps": 500,
            "decision_threshold_cut": "strictly_prior_paid_scores_only",
            "family_selection_partition": "development_2018_only",
            "diagnostic_partition_selects_no_parameter": True,
        },
    )
    _exact(
        value,
        "score",
        {
            "primary": "positive_common_ols_residual_with_ewma_weight_three_quarters",
            "reports_per_step": 4,
            "paid_peers_per_target": 3,
        },
    )
    _exact(
        value,
        "calibration",
        {
            "target_quantile": 0.99,
            "rolling_window_observations": 512,
            "stochastic_eta_grid": list(ETA_GRID),
            "persistence_grid": list(PERSISTENCE_GRID),
            "stochastic_initialization": "pooled_global_first_500_paid_scores_q99",
            "stochastic_update": "theta_times_exp_eta_times_q_minus_indicator_score_le_theta",
            "stochastic_update_uses_score_magnitude_after_comparison": False,
            "hard_reject_update": "append_current_only_when_current_le_prior_threshold",
            "winsor_update": "append_min_current_and_two_times_prior_threshold",
            "winsor_cap_multiplier": 2.0,
        },
    )
    _exact(
        value,
        "families",
        {"legal": list(LEGAL_FAMILIES), "privileged": list(PRIVILEGED_FAMILIES)},
    )
    _exact(
        value,
        "selection",
        {
            "maximum_development_false_positive_observation_rate": 0.01,
            "minimum_development_interval_recall": 0.90,
            "order": [
                "maximum_mean_full_node_step_score_auprc",
                "maximum_mean_interval_recall",
                "minimum_mean_censored_detection_delay_steps",
                "minimum_pooled_false_positive_observation_rate",
                "grid_order",
            ],
            "infeasible_fallback_uses_same_order": True,
        },
    )
    decision = value.get("decision")
    if not isinstance(decision, dict) or decision != {
        "candidate_family": "stochastic_per_node_q99",
        "reference": "frozen_common_ols_ewma",
        "parent_online_reference": "causal_rolling_node_512_q99",
        "minimum_case_relative_auprc_gain": 0.10,
        "minimum_absolute_auprc": 0.50,
        "minimum_interval_recall": 0.75,
        "maximum_false_positive_observation_rate": 0.01,
        "require_recall_and_delay_noninferior_to_reference": True,
        "minimum_evaluation_cases_passing": 5,
        "require_aggregate_gate": True,
        "if_pass": "ROBUST_QUANTILE_SUPPORTED_ON_CONSUMED_YEAR__REQUIRES_INDEPENDENT_CONFIRMATION",
        "otherwise": "ROBUST_QUANTILE_DID_NOT_CLOSE_CASEWISE_GATE__RESEARCH_PIVOT_REQUIRED",
    }:
        raise ValueError("BattLeDIM robust-quantile decision changed")
    metrics = value.get("metrics")
    if not isinstance(metrics, dict) or set(metrics) != {
        "full_node_step_score_auprc",
        "observed_sample_auprc",
        "interval_detection_and_recovery_full_denominator",
        "pooled_false_positive_observation_rate",
        "case_quarter_family_and_severity_breakdown",
        "threshold_inflation_on_fault_and_healthy_observations",
        "process_onset_window_steps",
    } or metrics["process_onset_window_steps"] != 288 or not all(
        item is True for key, item in metrics.items() if key != "process_onset_window_steps"
    ):
        raise ValueError("BattLeDIM robust-quantile metrics changed")
    refs = value.get("references")
    if not isinstance(refs, list) or len(refs) != 3 or any(not isinstance(row, dict) for row in refs):
        raise ValueError("BattLeDIM robust-quantile references changed")
    boundaries = value.get("boundaries")
    if not isinstance(boundaries, dict) or not boundaries or not all(boundaries.values()):
        raise ValueError("BattLeDIM robust-quantile boundaries changed")
    if value.get("output_json") != "outputs/p1r_battledim/battledim_robust_quantile_diagnostic_v1.json":
        raise ValueError("BattLeDIM robust-quantile output changed")
    return dict(value)


def load_robust_quantile_config_text(text: str) -> dict[str, Any]:
    return validate_robust_quantile_config(yaml.safe_load(text))


def load_robust_quantile_config(path: str | Path) -> dict[str, Any]:
    return load_robust_quantile_config_text(Path(path).read_text(encoding="utf-8"))


__all__ = [
    "ETA_GRID",
    "LEGAL_FAMILIES",
    "PERSISTENCE_GRID",
    "PRIVILEGED_FAMILIES",
    "load_robust_quantile_config",
    "load_robust_quantile_config_text",
]
