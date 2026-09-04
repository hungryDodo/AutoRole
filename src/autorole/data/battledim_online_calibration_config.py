"""Compact config boundary for the consumed-year calibration diagnostic."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import yaml


SCHEMA = "autorole.battledim-online-calibration-diagnostic.v1"
REPORT_LIMITED = (
    "frozen_common_ols_ewma",
    "frozen_ratio_one_plus_ewma",
    "causal_prefix_global_q99",
    "causal_expanding_global_q99",
    "causal_rolling_global_2048_q99",
    "causal_rolling_global_2048_q995",
    "causal_rolling_node_128_q975",
    "causal_rolling_node_512_q975",
    "causal_rolling_node_512_q99",
)
PRIVILEGED = (
    "privileged_all_node_current_common_ols_ewma",
    "exact_current_fault_label",
)
MECHANISM_IDS = REPORT_LIMITED + PRIVILEGED
EXPECTED_MECHANISMS = (
    ("frozen_common_ols_ewma", "common_ols", "frozen_2018", "global", None, None, None, "fit_2018"),
    ("frozen_ratio_one_plus_ewma", "ratio_one_plus", "frozen_2018", "global", None, None, None, "fit_2018"),
    ("causal_prefix_global_q99", "common_ols", "commissioning_prefix", "global", 0.99, 500, None, 2),
    ("causal_expanding_global_q99", "common_ols", "expanding", "global", 0.99, None, 128, 1),
    ("causal_rolling_global_2048_q99", "common_ols", "rolling", "global", 0.99, 2048, 128, 1),
    ("causal_rolling_global_2048_q995", "common_ols", "rolling", "global", 0.995, 2048, 128, 1),
    ("causal_rolling_node_128_q975", "common_ols", "rolling", "per_node", 0.975, 128, 1, 2),
    ("causal_rolling_node_512_q975", "common_ols", "rolling", "per_node", 0.975, 512, 1, 2),
    ("causal_rolling_node_512_q99", "common_ols", "rolling", "per_node", 0.99, 512, 1, 2),
    ("privileged_all_node_current_common_ols_ewma", "common_ols", "frozen_2018", "all_nodes", None, None, None, "fit_2018"),
    ("exact_current_fault_label", "exact_label", "none", "privileged", None, None, None, 1),
)


def _exact(value: Mapping[str, Any], key: str, expected: object) -> None:
    if value.get(key) != expected:
        raise ValueError(f"BattLeDIM online-calibration {key} changed")


def validate_online_calibration_config(value: object) -> dict[str, Any]:
    if not isinstance(value, dict) or value.get("schema") != SCHEMA:
        raise ValueError("BattLeDIM online-calibration schema is unsupported")
    _exact(
        value,
        "source",
        {
            "parent_config": "configs/tasks/battledim_common_mode_fault_monitoring.yaml",
            "parent_config_sha256": "a579ffd96641dcd1147b69040a8f088fff963bc524f9c86eb0d7347ea3376565",
            "parent_result": "outputs/p1r_battledim/battledim_common_mode_fault_monitoring_2019_v1.json",
            "parent_result_sha256": "5f6cc4cae712d20e1c0889fa170f085907318e7db9afc1392a5e336459bd6b22",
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
            "calibration_update_cut": "threshold_from_strictly_prior_paid_scores_before_current_score",
            "labels_used_by_calibrators": False,
            "native_leak_labels_used_by_calibrators": False,
        },
    )
    _exact(
        value,
        "score",
        {
            "primary": "positive_common_ols_residual_with_ewma_weight_three_quarters",
            "invariant_control": "target_residual_divided_by_one_plus_peer_common_with_same_ewma",
            "unobserved_state": "hold_last_observation_time_normalized_score",
            "reports_per_step": 4,
            "paid_peers_per_target": 3,
        },
    )
    mechanisms = value.get("mechanisms")
    if not isinstance(mechanisms, list) or len(mechanisms) != len(MECHANISM_IDS):
        raise ValueError("BattLeDIM online-calibration mechanism roster changed")
    fields = {
        "id",
        "score",
        "calibration",
        "scope",
        "quantile",
        "window_observations",
        "update_stride_steps",
        "persistence",
    }
    if tuple(row.get("id") for row in mechanisms if isinstance(row, dict)) != MECHANISM_IDS:
        raise ValueError("BattLeDIM online-calibration mechanism order changed")
    if any(not isinstance(row, dict) or set(row) != fields for row in mechanisms):
        raise ValueError("BattLeDIM online-calibration mechanism fields changed")
    actual = tuple(
        (
            row["id"],
            row["score"],
            row["calibration"],
            row["scope"],
            row["quantile"],
            row["window_observations"],
            row["update_stride_steps"],
            row["persistence"],
        )
        for row in mechanisms
    )
    if actual != EXPECTED_MECHANISMS:
        raise ValueError("BattLeDIM online-calibration mechanism values changed")
    _exact(
        value,
        "mechanism_classes",
        {"report_limited": list(REPORT_LIMITED), "privileged": list(PRIVILEGED)},
    )
    interpretation = value.get("diagnostic_interpretation")
    if not isinstance(interpretation, dict) or interpretation != {
        "calibration_limited_if_any_causal_report_limited_mechanism": {
            "minimum_mean_auprc": 0.50,
            "minimum_mean_interval_recall": 0.75,
            "maximum_pooled_false_positive_observation_rate": 0.01,
            "minimum_relative_auprc_gain_over_frozen_common_ols": 0.10,
        },
        "short_window_failure_is_retained": True,
        "no_post_outcome_row_is_fresh_or_confirmatory": True,
        "next_positive_claim_requires_independent_source_or_unopened_domain": True,
    }:
        raise ValueError("BattLeDIM online-calibration interpretation changed")
    metrics = value.get("metrics")
    if not isinstance(metrics, dict) or metrics.get("process_onset_window_steps") != 288:
        raise ValueError("BattLeDIM online-calibration metrics changed")
    if set(metrics) != {
        "full_node_step_score_auprc",
        "observed_sample_auprc",
        "interval_detection_and_recovery_full_denominator",
        "pooled_false_positive_observation_rate",
        "case_and_quarter_breakdown",
        "causal_threshold_minimum_median_maximum",
        "process_onset_window_steps",
    } or not all(item is True for key, item in metrics.items() if key != "process_onset_window_steps"):
        raise ValueError("BattLeDIM online-calibration metric flags changed")
    refs = value.get("references")
    if not isinstance(refs, list) or len(refs) != 2 or any(not isinstance(row, dict) for row in refs):
        raise ValueError("BattLeDIM online-calibration references changed")
    boundaries = value.get("boundaries")
    if not isinstance(boundaries, dict) or not boundaries or not all(boundaries.values()):
        raise ValueError("BattLeDIM online-calibration boundaries changed")
    if value.get("output_json") != "outputs/p1r_battledim/battledim_online_calibration_diagnostic_v1.json":
        raise ValueError("BattLeDIM online-calibration output changed")
    return dict(value)


def load_online_calibration_config_text(text: str) -> dict[str, Any]:
    return validate_online_calibration_config(yaml.safe_load(text))


def load_online_calibration_config(path: str | Path) -> dict[str, Any]:
    return load_online_calibration_config_text(Path(path).read_text(encoding="utf-8"))


__all__ = [
    "MECHANISM_IDS",
    "PRIVILEGED",
    "REPORT_LIMITED",
    "load_online_calibration_config",
    "load_online_calibration_config_text",
]
