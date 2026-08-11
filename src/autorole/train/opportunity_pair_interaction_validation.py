"""Strict unbound-result validation for the OPPORTUNITY v3 lifecycle."""

from __future__ import annotations

import json
import math
from typing import Mapping

from autorole.train.opportunity_pair_interaction_gate import (
    FAILURE_SCOPE,
    PASS_SCOPE,
    evaluate_gate_checks,
)
from autorole.train.opportunity_pair_interaction_validation_nested import (
    validate_nested,
)


METRIC_KEYS = {
    "learned_relative_gain", "oracle_relative_gain",
    "identity_only_relative_gain", "clock_only_relative_gain",
    "oracle_headroom_recovery_fraction", "adjacent_pair_change_fraction",
    "gain_over_identity_only", "gain_over_clock_only", "schedule_shift_gain_p95",
    "gain_over_schedule_shift_p95", "schedule_shift_retained_positive_gain",
}
COUNT_KEYS = {
    "outer_folds", "subject_runs", "correlated_subject_run_target_groups",
    "fold_wins", "run_wins", "cell_wins", "adjacent_changes",
    "adjacent_change_opportunities", "schedule_shift_replicates",
    "embedding_scalars_per_reporter", "reporter_embedding_shared_weight_parameters",
    "reporter_embedding_multiply_accumulate_terms_per_candidate_per_target",
    "reporter_embedding_multiply_accumulate_terms_per_target_window",
    "interaction_constants_per_fold", "pair_bias_constants_per_fold",
    "pair_edge_evaluations_per_target",
}
EXPECTED_COUNT_CONSTANTS = {
    "outer_folds": 6,
    "subject_runs": 12,
    "correlated_subject_run_target_groups": 60,
    "schedule_shift_replicates": 256,
    "embedding_scalars_per_reporter": 2,
    "reporter_embedding_shared_weight_parameters": 124,
    "reporter_embedding_multiply_accumulate_terms_per_candidate_per_target": 124,
    "reporter_embedding_multiply_accumulate_terms_per_target_window": 496,
    "interaction_constants_per_fold": 15,
    "pair_bias_constants_per_fold": 30,
    "pair_edge_evaluations_per_target": 6,
}
EXPECTED_BUDGET = {
    "accounting_unit": "per_target_counterfactual_window",
    "simultaneous_five_target_network_multiplier": 5,
    "candidates_per_target": 4,
    "selected_payload_reporters_k": 2,
    "task_dependent_bid_scalars_per_window": 8,
    "selected_pair_control_fields_per_window": 1,
    "target_pair_bias_constants": 30,
    "target_interaction_unique_constants": 15,
    "reporter_embedding_shared_weight_parameters": 124,
    "reporter_embedding_linear_map_shape": [62, 2],
    "reporter_embedding_scalar_dot_products_per_candidate_per_target": 2,
    "reporter_embedding_multiply_accumulate_terms_per_candidate_per_target": 124,
    "reporter_embedding_multiply_accumulate_terms_per_target_window": 496,
    "target_pair_edges_evaluated_per_window": 6,
    "selected_payload_scalars_per_window": 1664,
    "selected_payload_mask_bits_per_window": 1664,
    "decoder_forwards_per_window": 1,
    "communication_equal_to_v1_v2": False,
    "payload_data_equal_to_v1_v2": True,
    "target_selection_compute_equal_to_v1_v2": False,
    "compute_airtime_or_energy_equality_claim": False,
    "all_candidates_sense_and_summarize_current_window": True,
    "sensing_or_early_compute_gating_claim": False,
}
EXPECTED_FLAGS = {
    "post_v1_v2_exploratory": True,
    "local_observation_schedule": True,
    "target_aware_oracle_deployable": False,
    "correlated_groups_are_independent": False,
    "input_declared_s1_s2_subjects_only": True,
    "input_subject_run_contract": "exactly_s1_s2_x_six_run_names",
    "core_performed_file_io": False,
    "source_archive_access_attested_by_unbound_core": False,
    "lifecycle_must_attest_s3_s4_and_test_access": True,
    "historical_v1_v2_ablation_metrics_recomputed": False,
    "negative_result_scope": "frozen_two_dimensional_bilinear_representation_and_fit_protocol_only",
    "failure_proves_all_pair_interaction_selectors_unrealizable": False,
    "failure_scope": FAILURE_SCOPE,
}

_CONTROL_KEYS = {"schema", "evidence_scope", "unbound_outcome", "unbound_scope_action"}
_UNBOUND_KEYS = _CONTROL_KEYS | {
    "metrics_by_arm", "metrics", "reference_arm", "counts", "checks",
    "cell_metrics", "run_metrics", "fold_metrics", "nested_membership",
    "pair_bias_by_fold", "training_provenance_by_fold",
    "schedule_pair_indices_by_arm", "schedule_sha256_by_arm",
    "pair_index_contract_by_target", "learned_pair_occupancy_by_target",
    "schedule_temporal_shift", "hashes", "budget", "scientific_flags",
}
_BOUND_KEYS = {
    "contract", "declared_inputs", "source_snapshot", "dependency_lock",
    "numeric_runtime", "access_policy", "output", "binding_state",
    "execution_approval", "execute_authorized", "ready_to_execute", "decision",
    "result_sha256", "access_audit", "execution_binding", "publication",
}


def validate_unbound(unbound: object, contract: Mapping) -> tuple[dict, str]:
    if not isinstance(unbound, Mapping) or set(unbound) != _UNBOUND_KEYS:
        raise ValueError("pair-interaction unbound result schema changed")
    if (set(unbound) - _CONTROL_KEYS).intersection(_BOUND_KEYS):
        raise ValueError("pair-interaction unbound result collided with bound evidence")
    metrics, counts, checks = unbound["metrics"], unbound["counts"], unbound["checks"]
    if (
        not isinstance(metrics, Mapping)
        or set(metrics) != METRIC_KEYS
        or any(type(value) is not float or not math.isfinite(value) for value in metrics.values())
        or not isinstance(counts, Mapping)
        or set(counts) != COUNT_KEYS
        or any(type(value) is not int or value < 0 for value in counts.values())
        or any(counts[key] != expected for key, expected in EXPECTED_COUNT_CONSTANTS.items())
    ):
        raise ValueError("pair-interaction unbound metrics or counts changed")
    nested_metrics, nested_counts = validate_nested(unbound)
    if dict(metrics) != nested_metrics or any(
        counts[key] != value for key, value in nested_counts.items()
    ):
        raise ValueError("pair-interaction metrics/counts disagree with nested evidence")
    recomputed = evaluate_gate_checks(nested_metrics, counts)
    if (
        not isinstance(checks, Mapping)
        or set(checks) != set(recomputed)
        or any(type(value) is not bool for value in checks.values())
        or dict(checks) != recomputed
    ):
        raise ValueError("pair-interaction unbound checks disagree with frozen thresholds")
    if unbound["budget"] != EXPECTED_BUDGET:
        raise ValueError("pair-interaction unbound resource budget changed")
    if unbound["scientific_flags"] != EXPECTED_FLAGS:
        raise ValueError("pair-interaction unbound scientific flags changed")
    passed = recomputed["all"]
    outcome = "PASS" if passed else "FAIL"
    action = contract.get("on_pass") if passed else contract.get("on_failure")
    if (
        unbound["schema"] != "autorole.opportunity-pair-interaction-result.unbound.v3"
        or unbound["evidence_scope"] != "in_memory_s1_s2_nested_oof_pair_interaction_unbound_v3"
        or unbound["unbound_outcome"] != outcome
        or unbound["unbound_scope_action"] != action
        or action not in {PASS_SCOPE, FAILURE_SCOPE}
    ):
        raise ValueError("pair-interaction unbound outcome/action is inconsistent")
    try:
        json.dumps(unbound, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ValueError("pair-interaction unbound result is not finite JSON") from error
    return {key: value for key, value in unbound.items() if key not in _CONTROL_KEYS}, str(action)


__all__ = [
    "COUNT_KEYS", "EXPECTED_BUDGET", "EXPECTED_COUNT_CONSTANTS", "EXPECTED_FLAGS",
    "METRIC_KEYS", "evaluate_gate_checks", "validate_unbound",
]
