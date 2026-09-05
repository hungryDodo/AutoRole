"""Frozen configuration for the consumed Intel receiver-belief factorial."""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
import math
from pathlib import Path

import yaml


DEFAULT_CONFIG = Path("configs/tasks/intel_receiver_belief_feedback_factorial.yaml")
EXPECTED_CANONICAL_SHA256 = (
    "0b4f75f4d31259c9a9c6b2be6d7174748cedb60a232fac300cd3fee2a527c138"
)
CONTROLS = (
    "periodic_k4__diagonal",
    "event_r20_joint_expected_value__diagonal",
    "event_r20_joint_expected_value_h12__diagonal",
    "event_r20_joint_expected_value_h8__diagonal",
    "event_r20_attempt_h4_work_negative__diagonal",
)
CANDIDATES = (
    "event_r20_receiver_expected_budgeted__diagonal",
    "event_r20_receiver_mixture_budgeted__diagonal",
    "event_r20_receiver_mixture_b8_budgeted__diagonal",
    "event_r20_receiver_mixture_b8_h16_budgeted__diagonal",
    "event_r20_receiver_mixture_hybrid_budgeted__diagonal",
    "event_r20_receiver_mixture_hybrid_h12_budgeted__diagonal",
)
MECHANISMS = CONTROLS + CANDIDATES
DESIGN_SEEDS = tuple(range(2026090401, 2026090409))
AUDIT_SEEDS = tuple(range(2026090501, 2026090509))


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


def _mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError(f"Intel receiver-belief {name} must be a mapping")
    return value


def _validate_config(value: object) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError("Intel receiver-belief config must be a mapping")
    if canonical_config_sha256(value) != EXPECTED_CANONICAL_SHA256:
        raise ValueError("Intel receiver-belief canonical config changed")
    parent = _mapping(value.get("parent"), "parent")
    information = _mapping(value.get("information"), "information")
    calibration = _mapping(value.get("calibration"), "calibration")
    matrix = _mapping(value.get("matrix"), "matrix")
    metric = _mapping(value.get("metric"), "metric")
    selection = _mapping(value.get("selection"), "selection")
    qualification = _mapping(selection.get("candidate_qualification"), "qualification")
    decision = _mapping(value.get("decision"), "decision")
    limits = _mapping(value.get("limits"), "limits")
    if any((
        value.get("schema") != "autorole.intel_receiver_belief_feedback_factorial",
        value.get("schema_version") != 1,
        value.get("id") != "intel_receiver_belief_feedback_factorial_v1",
        value.get("output_json")
        != "outputs/p1r_intel/intel_receiver_belief_feedback_factorial_v1.json",
        parent.get("evidence_id")
        != "autorole-p1r-intel-material-risk-safety-factorial-v1-20260904",
        parent.get("config") != "configs/tasks/intel_material_risk_safety_factorial.yaml",
        parent.get("config_file_sha256")
        != "176282698196e90169502770c553640445ba16fe601e0756403051a4a8272db4",
        parent.get("config_canonical_sha256")
        != "64a9cad269ba28303c5d00eb68df009fab7de6a7bfe953a78bae6963335bed7b",
        parent.get("raw_result")
        != "outputs/p1r_intel/intel_material_risk_safety_factorial_v1.json",
        parent.get("raw_sha256")
        != "2c75294fb76cce4224977e152f027b52a6b5df38f73755d7b0eaa11558ff06f6",
        parent.get("decision")
        != "INTEL_TARGETED_MATERIAL_RISK_PARETO_NOT_SUPPORTED_CONSUMED",
        information.get("decision_frozen_before_same_step_transport") is not True,
        information.get("block_feedback_visible_no_earlier_than_next_ordinal") is not True,
        information.get("already_sensed_sink_local_sample_is_always_consumed_by_every_arm")
        is not True,
        calibration.get("interval") != "trigger_fit",
        calibration.get("threshold_grid_quantiles") != 97,
        calibration.get("maximum_hypotheses") != 4,
        calibration.get("budget_reference") != CONTROLS[0],
        calibration.get("task_labels_used") is not False,
        calibration.get("feedback_budget_reserved_before_threshold_fit") is not True,
        calibration.get("block_feedback_period") != 8,
        calibration.get("block_feedback_payload_bytes") != 3,
        calibration.get("receiver_age_floor_steps") != 16,
        tuple(matrix.get("controls", ())) != CONTROLS,
        tuple(matrix.get("candidates", ())) != CANDIDATES,
        tuple(matrix.get("phases", ())) != ("mechanism_select", "consumed_audit"),
        tuple(matrix.get("horizons_minutes", ())) != (5, 15),
        tuple(matrix.get("design_seeds", ())) != DESIGN_SEEDS,
        tuple(matrix.get("audit_seeds", ())) != AUDIT_SEEDS,
        matrix.get("expected_rows") != 352,
        metric.get("primary_tolerance") != "fit_q90",
        metric.get("primary") != "mean_age_weighted_excess_c_steps",
        metric.get("safety_guard") != "mean_material_age_all_observed_steps",
        metric.get("task_guard") != "normalized_full_field_mse",
        metric.get("paired_block_hours") != 4,
        metric.get("bootstrap_replicates") != 4000,
        metric.get("bootstrap_seed") != 20260904,
        selection.get("reference")
        != "strongest_control_with_all_work_axes_nonincrease_vs_periodic_on_mechanism_select",
        selection.get("whole_arm_no_metric_stitching") is not True,
        qualification.get("minimum_primary_weighted_gain") != 0.15,
        qualification.get("minimum_primary_mean_age_gain") != 0.0,
        qualification.get("minimum_full_mse_gain") != 0.0,
        qualification.get("require_all_network_work_axes_nonincrease") is not True,
        qualification.get("require_deadline_failures_and_p95_nonincrease") is not True,
        qualification.get("require_same_sensing_and_target_denominator") is not True,
        qualification.get("require_nondominated_across_all_matrix_arms") is not True,
        qualification.get("minimum_positive_primary_seeds_of_8") != 6,
        qualification.get("require_positive_primary_bootstrap_lower_95") is not True,
        selection.get("no_consumed_audit_reselection") is not True,
        decision.get("audit_repeats_frozen_reference_and_candidate_criteria") is not True,
        decision.get("horizons_are_independent") is not True,
        decision.get("close_receiver_belief_feedback_if_no_candidate_passes") is not True,
        limits.get("consumed_intel_temperature_and_existing_transport_seeds_only") is not True,
        limits.get("aggregate_iid_link_sensitivity_not_native_packet_trace") is not True,
        limits.get("feedback_uses_a_sequential_post_measurement_transport_window") is not True,
        limits.get("no_queue_collision_energy_firmware_hardware_fresh_deployment_or_ui_claim")
        is not True,
        limits.get("numerical_threads") != 1,
    )):
        raise ValueError("Intel receiver-belief frozen semantics changed")
    if any(
        isinstance(number, bool) or not math.isfinite(float(number))
        for number in (
            qualification["minimum_primary_weighted_gain"],
            qualification["minimum_primary_mean_age_gain"],
            qualification["minimum_full_mse_gain"],
        )
    ):
        raise ValueError("Intel receiver-belief qualification is non-finite")
    return value


def load_intel_receiver_belief_config_bytes(raw: bytes) -> dict[str, object]:
    if not isinstance(raw, bytes):
        raise TypeError("Intel receiver-belief config bytes must be bytes")
    try:
        value = _canonical(yaml.safe_load(raw.decode("utf-8")))
    except UnicodeDecodeError as exc:
        raise ValueError("Intel receiver-belief config must be UTF-8") from exc
    return _validate_config(value)


def load_intel_receiver_belief_config(
    path: str | Path = DEFAULT_CONFIG,
) -> dict[str, object]:
    return load_intel_receiver_belief_config_bytes(Path(path).read_bytes())


__all__ = [
    "AUDIT_SEEDS", "CANDIDATES", "CONTROLS", "DEFAULT_CONFIG", "DESIGN_SEEDS",
    "EXPECTED_CANONICAL_SHA256", "MECHANISMS", "canonical_config_sha256",
    "load_intel_receiver_belief_config", "load_intel_receiver_belief_config_bytes",
]
