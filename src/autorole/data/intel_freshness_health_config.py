"""Frozen contract for the consumed Intel freshness/health factorial."""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
from pathlib import Path

import yaml


DEFAULT_CONFIG = Path("configs/tasks/intel_freshness_health_factorial.yaml")
MECHANISMS = (
    "periodic_k4__diagonal",
    "event_r20_base__diagonal",
    "event_r20_attempt_h4_work_negative__diagonal",
    "event_r20_attempt_h8__diagonal",
    "event_r20_attempt_h12__diagonal",
    "event_r20_joint_expected_value__diagonal",
    "event_r20_joint_expected_value_h4__diagonal",
    "event_r20_joint_expected_value_h8__diagonal",
    "event_r20_joint_expected_value_h12__diagonal",
)
UNIFORM_CANDIDATES = MECHANISMS[1:5]
PATH_PRICE_CANDIDATES = MECHANISMS[5:]
PERIODIC = MECHANISMS[0]


def _canonical(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _canonical(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def canonical_config_sha256(value: Mapping[str, object]) -> str:
    raw = json.dumps(
        _canonical(value), sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    return hashlib.sha256(raw).hexdigest()


def _validate_config(value: object) -> dict[str, object]:
    if not isinstance(value, dict) or any((
        value.get("schema") != "autorole.intel_freshness_health_factorial",
        value.get("schema_version") != 1,
        value.get("id") != "intel_freshness_health_factorial_v1",
        value.get("output_json")
        != "outputs/p1r_intel/intel_freshness_health_factorial_v1.json",
        not isinstance(value.get("question"), str),
    )):
        raise ValueError("Intel freshness-health identity changed")
    expected = {
        "parent": {
            "evidence_id": "autorole-p1r-intel-material-error-age-diagnostic-v1-20260904",
            "config": "configs/tasks/intel_material_error_age_diagnostic.yaml",
            "config_file_sha256": "6eb264a42c31ce29acad9d474d716f19f57745b872027ac1bb69674daa71d838",
            "config_canonical_sha256": "b00d8d173d450827dcc74b683bbb690e1131aab278029a7560dd299569bcdf89",
            "raw_result": "outputs/p1r_intel/intel_material_error_age_diagnostic_v1.json",
            "raw_sha256": "e46c488211ab3202621a341840e11ab992b7d0a4e49844a190e89805c40543be",
        },
        "target_views": {
            "primary": "all_observed_temperature",
            "diagnostics": ["common_voltage_at_least_2_4V"],
            "health_channel": "voltage",
            "health_minimum_V": 2.4,
            "health_mask_is_evaluator_only": True,
            "same_action_transport_and_prediction_trace_for_every_view": True,
            "missing_or_low_voltage_cells_are_excluded_only_from_the_diagnostic_target": True,
        },
        "metric": {
            "material_error_metric": "inherit_parent_fit_q75_q90_q95",
            "primary_tolerance": "fit_q90",
            "paired_block_hours": 4,
            "bootstrap_replicates": 4000,
            "bootstrap_seed": 20260904,
        },
        "matrix": {
            "mechanisms": list(MECHANISMS),
            "uniform_freshness_candidates": list(UNIFORM_CANDIDATES),
            "path_price_candidates": list(PATH_PRICE_CANDIDATES),
            "freshness_cap_steps": [None, 4, 8, 12],
            "phases": ["mechanism_select", "consumed_audit"],
            "horizons_minutes": [5, 15],
            "transport_seeds_per_phase": 8,
            "expected_rows": 288,
        },
        "selection": {
            "use_phase": "mechanism_select",
            "use_target_view": "all_observed_temperature",
            "uniform_reference": "minimum_primary_material_cost_whole_arm",
            "path_price_qualification": {
                "minimum_primary_weighted_gain_vs_periodic": 0.15,
                "minimum_primary_mean_age_gain_vs_periodic": 0.0,
                "minimum_full_mse_gain_vs_periodic": 0.0,
                "require_all_network_work_axes_nonincrease_vs_periodic": True,
                "require_deadline_failures_and_p95_nonincrease_vs_periodic": True,
                "require_same_sensing_and_target_denominator": True,
                "require_nondominated_across_all_matrix_arms": True,
            },
            "qualifying_choice_order": [
                "requested_network_reports", "tx_bytes", "rx_bytes",
                "primary_material_cost", "mechanism_id",
            ],
            "no_consumed_audit_reselection": True,
        },
        "decision": {
            "audit_repeats_selection_criteria": True,
            "minimum_positive_primary_seeds_of_8": 6,
            "require_positive_primary_bootstrap_lower_95": True,
            "health_localization_minimum_gain_shift": 0.10,
            "health_view_is_diagnostic_not_an_admission_target": True,
            "horizons_are_independent": True,
        },
        "limits": {
            "consumed_intel_task_and_transport_outcomes_only": True,
            "no_new_policy_fit_action_reselection_or_outcome_seed": True,
            "voltage_never_enters_actor_selector_decoder_or_transport": True,
            "aggregate_iid_link_sensitivity_not_native_packet_trace": True,
            "no_fresh_learner_role_energy_firmware_hardware_deployment_or_ui_claim": True,
            "numerical_threads": 1,
        },
    }
    if any(value.get(key) != section for key, section in expected.items()):
        raise ValueError("Intel freshness-health scientific contract changed")
    return value


def load_intel_freshness_health_config_bytes(raw: bytes) -> dict[str, object]:
    if not isinstance(raw, bytes):
        raise TypeError("Intel freshness-health config bytes must be bytes")
    try:
        value = _canonical(yaml.safe_load(raw.decode("utf-8")))
    except UnicodeDecodeError as exc:
        raise ValueError("Intel freshness-health config must be UTF-8") from exc
    return _validate_config(value)


def load_intel_freshness_health_config(
    path: str | Path = DEFAULT_CONFIG,
) -> dict[str, object]:
    return load_intel_freshness_health_config_bytes(Path(path).read_bytes())


__all__ = [
    "DEFAULT_CONFIG", "MECHANISMS", "PATH_PRICE_CANDIDATES", "PERIODIC",
    "UNIFORM_CANDIDATES", "canonical_config_sha256",
    "load_intel_freshness_health_config",
    "load_intel_freshness_health_config_bytes",
]
