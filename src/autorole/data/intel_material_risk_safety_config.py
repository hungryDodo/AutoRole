"""Frozen configuration for the consumed Intel material-risk safety matrix."""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
from pathlib import Path

import yaml


DEFAULT_CONFIG = Path("configs/tasks/intel_material_risk_safety_factorial.yaml")
PERIODIC = "periodic_k4__diagonal"
CONTROLS = (
    PERIODIC,
    "event_r20_joint_expected_value__diagonal",
    "event_r20_joint_expected_value_h12__diagonal",
    "event_r20_joint_expected_value_h8__diagonal",
    "event_r20_attempt_h4_work_negative__diagonal",
)
CANDIDATES = (
    "event_r20_joint_material_magnitude_budgeted__diagonal",
    "event_r20_joint_material_age_budgeted__diagonal",
    "event_r20_joint_material_age_path_work_budgeted__diagonal",
)
MECHANISMS = CONTROLS + CANDIDATES
RISK_MODES = ("magnitude", "age", "age_path_work")


def _canonical(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _canonical(item) for key, item in sorted(value.items())}
    if isinstance(value, list):
        return [_canonical(item) for item in value]
    return value


def canonical_config_sha256(value: Mapping[str, object]) -> str:
    raw = json.dumps(
        _canonical(value), sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode()
    return hashlib.sha256(raw).hexdigest()


def _expected() -> dict[str, object]:
    return {
        "schema": "autorole.intel_material_risk_safety_factorial",
        "schema_version": 1,
        "id": "intel_material_risk_safety_factorial_v1",
        "date": "2026-09-04",
        "output_json": "outputs/p1r_intel/intel_material_risk_safety_factorial_v1.json",
        "question": (
            "Can a fit-only local material-risk safety override concentrate freshness work on "
            "persistently wrong, path-expensive Intel nodes and recover H8-like task value at "
            "no more than periodic whole-arm network work?"
        ),
        "parent": {
            "evidence_id": "autorole-p1r-intel-freshness-health-factorial-v1-20260904",
            "config": "configs/tasks/intel_freshness_health_factorial.yaml",
            "config_file_sha256": "48f2769c452dbe80a93218d4b6c0ed7ec8f2be8a553d93f81fc704549f40ebdc",
            "config_canonical_sha256": "7defcccd6ca1ae723b2987ff883b440b629042629859ba82608d8810a3a93837",
            "raw_result": "outputs/p1r_intel/intel_freshness_health_factorial_v1.json",
            "raw_sha256": "dcd8f5556142109818fa5eca2eed2ff1a4b1d3e8386bde4bf5373e1e1aeaded4",
        },
        "information": {
            "actor_inputs": [
                "own_current_temperature", "own_last_attempt_cache",
                "own_steps_since_last_attempt", "fit_q90_native_change_tolerance",
                "public_static_path_work_weight",
            ],
            "forbidden": [
                "current_peer_values", "voltage_health_view",
                "current_or_future_delivery_outcomes",
                "mechanism_select_or_audit_fitted_thresholds",
                "unopened_dataset_values",
            ],
            "no_feedback_or_ack_state": True,
        },
        "risk_fit": {
            "interval": "trigger_fit",
            "material_tolerance": "fit_q90",
            "threshold_grid_quantiles": 129,
            "budget_reference": PERIODIC,
            "require_requested_reports_nonincrease": True,
            "require_static_expected_path_work_nonincrease": True,
            "task_labels_used_for_threshold_fit": False,
            "static_path_work": "bidirectional_etx_divided_by_nonroot_median_floor_one",
            "magnitude_formula": "max_abs_current_minus_local_prediction_minus_tolerance",
            "age_formula": "magnitude_excess_times_steps_since_last_attempt",
            "cost_normalized_formula": "age_formula_divided_by_static_path_work",
        },
        "matrix": {
            "mechanisms": list(MECHANISMS), "candidates": list(CANDIDATES),
            "controls": list(CONTROLS),
            "phases": ["mechanism_select", "consumed_audit"],
            "horizons_minutes": [5, 15], "transport_seeds_per_phase": 8,
            "expected_rows": 256,
        },
        "target_views": {
            "primary": "all_observed_temperature",
            "diagnostic": "common_voltage_at_least_2_4V",
            "health_minimum_V": 2.4,
            "diagnostic_never_changes_actions_or_selection": True,
        },
        "metric": {
            "primary_tolerance": "fit_q90", "paired_block_hours": 4,
            "bootstrap_replicates": 4000, "bootstrap_seed": 20260904,
        },
        "selection": {
            "use_phase": "mechanism_select",
            "use_target_view": "all_observed_temperature",
            "candidate_qualification": {
                "minimum_primary_weighted_gain_vs_periodic": 0.15,
                "minimum_primary_mean_age_gain_vs_periodic": 0.0,
                "minimum_full_mse_gain_vs_periodic": 0.0,
                "require_all_network_work_axes_nonincrease_vs_periodic": True,
                "require_deadline_failures_and_p95_nonincrease_vs_periodic": True,
                "require_same_sensing_and_target_denominator": True,
                "require_nondominated_across_all_matrix_arms": True,
                "minimum_positive_primary_seeds_of_8": 6,
                "require_positive_primary_bootstrap_lower_95": True,
            },
            "choice_order": [
                "requested_network_reports", "tx_bytes", "rx_bytes",
                "primary_material_cost", "mechanism_id",
            ],
            "no_consumed_audit_reselection": True,
        },
        "decision": {
            "audit_repeats_frozen_candidate_criteria": True,
            "horizons_are_independent": True,
            "close_priced_reporting_if_no_candidate_passes": True,
        },
        "limits": {
            "consumed_intel_intervals_and_existing_transport_seeds_only": True,
            "aggregate_iid_link_sensitivity_not_native_packet_trace": True,
            "no_fresh_learner_role_energy_firmware_hardware_deployment_or_ui_claim": True,
            "numerical_threads": 1,
        },
    }


def _validate(value: object) -> dict[str, object]:
    if not isinstance(value, dict) or value != _expected():
        raise ValueError("Intel material-risk safety scientific configuration changed")
    return value


def load_intel_material_risk_safety_config_bytes(raw: bytes) -> dict[str, object]:
    if not isinstance(raw, bytes):
        raise TypeError("Intel material-risk safety config bytes must be bytes")
    try:
        value = yaml.safe_load(raw.decode("utf-8"))
    except UnicodeDecodeError as exc:
        raise ValueError("Intel material-risk safety config must be UTF-8") from exc
    return _validate(value)


def load_intel_material_risk_safety_config(
    path: Path | str = DEFAULT_CONFIG,
) -> dict[str, object]:
    return load_intel_material_risk_safety_config_bytes(Path(path).read_bytes())


__all__ = [
    "CANDIDATES", "CONTROLS", "DEFAULT_CONFIG", "MECHANISMS", "PERIODIC",
    "RISK_MODES", "canonical_config_sha256",
    "load_intel_material_risk_safety_config",
    "load_intel_material_risk_safety_config_bytes",
]
