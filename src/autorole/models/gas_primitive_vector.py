"""Source-explicit logical primitive vectors derived from validated v4 raws.

The vector counts accepted algorithmic primitives only.  It deliberately does
not convert host implementation work, validation scans, loops, or C/Python
instructions into arithmetic claims.
"""
from __future__ import annotations

from collections.abc import Mapping
import numbers

import numpy as np


def _number(value: object, field: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral) or value < 0:
        raise ValueError(f"{field} must be a nonnegative integer")
    return int(value)


def _map(value: object, name: str) -> dict[str, int]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")
    return {str(key): _number(raw, f"{name}.{key}") for key, raw in value.items()}


def _need(part: Mapping[str, int], fields: tuple[str, ...], name: str) -> None:
    missing = [field for field in fields if field not in part]
    if missing:
        raise ValueError(f"{name} lacks required primitive fields: {', '.join(missing)}")


def _axis(value: int, unit: str, components: dict[str, int], sources: list[str], *, missing: tuple[str, ...] = ()) -> dict[str, object]:
    return {"value": value, "unit": unit, "direction": "lower_better", "source_fields": sources,
            "components": components, "missing_components": list(missing), "complete": not missing}


def derive_primitive_axes(raw: object) -> dict[str, dict[str, object]]:
    """Derive finite primitive axes from the named counters retained by v4.

    Missing detailed frontend, receiver, belief, kernel, or policy fields are
    errors rather than silently interpreted as zero.  ``MACs`` is deliberately
    excluded: its multiply-accumulate additions are not re-added here.
    """
    if not isinstance(raw, Mapping):
        raise ValueError("raw_rollout_counters must be a mapping")
    required_top = ("kernel_counters", "typed_policy_counters", "receiver_counters", "node_feedback_counters", "frontend_record")
    _need(raw, required_top, "raw_rollout_counters")
    kernels_raw = raw["kernel_counters"]
    if not isinstance(kernels_raw, Mapping): raise ValueError("kernel_counters must be a mapping")
    kernels = [_map(kernels_raw.get(name, {}), f"kernel_counters.{name}") for name in ("cheap", "full")]
    typed = _map(raw["typed_policy_counters"], "typed_policy_counters")
    receiver = _map(raw["receiver_counters"], "receiver_counters")
    nodes_obj = raw["node_feedback_counters"]
    if not isinstance(nodes_obj, list) or len(nodes_obj) != 9: raise ValueError("node_feedback_counters must contain nine nodes")
    nodes = [_map(row, "node_feedback_counters") for row in nodes_obj]
    frontend_record = raw["frontend_record"]
    if not isinstance(frontend_record, Mapping): raise ValueError("frontend_record is required for primitive vector")
    frontend = _map(frontend_record.get("totals"), "frontend_record.totals")

    kernel_fields = ("adds", "subtracts", "comparisons", "requantizations")
    typed_fields = ("gate_bias_adds", "gate_feature_probability_adds", "local_cache_l1_reduction_adds",
                    "local_cache_l1_subtracts", "gate_feature_logit_clamp_comparisons",
                    "gate_feature_age_clamp_comparisons", "gate_feature_identity_comparisons",
                    "gate_strict_threshold_comparisons", "local_cache_l1_abs_sign_comparisons",
                    "local_cache_threshold_comparisons", "gate_feature_logit_roundings",
                    "gate_feature_probability_roundings", "gate_feature_age_roundings",
                    "gate_feature_logit_divisions", "gate_feature_probability_divisions", "gate_feature_age_divisions")
    receiver_fields = ("fusion_adds", "softmax_shift_subtracts", "softmax_sum_adds", "branch_scale_multiplies",
                       "softmax_exp", "softmax_divisions", "mean_divisions", "softmax_max_comparisons",
                       "causal_guard_comparisons", "probability_code_rounds")
    frontend_fields = ("bin_sum_adds", "bin_count_adds", "baseline_sum_adds", "baseline_count_adds",
                       "ratio_subtracts", "rounding_complement_subtracts", "rounding_increment_adds",
                       "rounding_negates", "ratio_clamps", "ratio_nearest_even_branches", "rounding_sign_comparisons",
                       "rounding_parity_checks", "ratio_rounding_half_checks", "decimal_scale_fractional_branches", "integer_divisions", "ratio_calls")
    belief_fields = ("belief_age_subtracts", "belief_age_clamps", "belief_timestamp_comparisons", "belief_valid_checks")
    for kernel in kernels:
        if kernel: _need(kernel, kernel_fields, "kernel counters")
    _need(typed, typed_fields, "typed policy counters")
    _need(receiver, receiver_fields, "receiver counters")
    _need(frontend, frontend_fields, "frontend totals")
    for node in nodes: _need(node, belief_fields, "node feedback counters")

    kernel_sum = lambda key: sum(row.get(key, 0) for row in kernels)
    kernel_sources = lambda key: [f"kernel_counters.{name}.{key}" for name, row in zip(("cheap", "full"), kernels, strict=True) if row]
    node_sum = lambda key: sum(row[key] for row in nodes)
    adds = {"kernel_explicit_bias_adds": kernel_sum("adds"), "kernel_delta_subtracts": kernel_sum("subtracts"),
            "gate_bias_adds": typed["gate_bias_adds"], "gate_probability_feature_adds": typed["gate_feature_probability_adds"],
            "cache_l1_reduction_adds": typed["local_cache_l1_reduction_adds"], "cache_l1_subtracts": typed["local_cache_l1_subtracts"],
            "frontend_bin_and_baseline_adds": sum(frontend[k] for k in ("bin_sum_adds", "bin_count_adds", "baseline_sum_adds", "baseline_count_adds")),
            "frontend_ratio_subtracts": frontend["ratio_subtracts"], "frontend_rounding_complement_subtracts": frontend["rounding_complement_subtracts"],
            "frontend_rounding_increment_adds": frontend["rounding_increment_adds"], "belief_age_subtracts": node_sum("belief_age_subtracts"),
            "receiver_fusion_adds": receiver["fusion_adds"], "receiver_softmax_shift_subtracts": receiver["softmax_shift_subtracts"],
            "receiver_softmax_sum_adds": receiver["softmax_sum_adds"]}
    comparisons = {"kernel": kernel_sum("comparisons"), "gate_logit_clamps": typed["gate_feature_logit_clamp_comparisons"],
                   "gate_age_clamps": typed["gate_feature_age_clamp_comparisons"], "gate_identity": typed["gate_feature_identity_comparisons"],
                   "gate_threshold": typed["gate_strict_threshold_comparisons"], "cache_abs_sign": typed["local_cache_l1_abs_sign_comparisons"],
                   "cache_threshold": typed["local_cache_threshold_comparisons"], "frontend_ratio_clamps": frontend["ratio_clamps"],
                   "frontend_rounding_branches": frontend["ratio_nearest_even_branches"], "frontend_rounding_sign": frontend["rounding_sign_comparisons"],
                   "frontend_rounding_parity_predicates": frontend["rounding_parity_checks"], "belief_age_clamps": node_sum("belief_age_clamps"),
                   "belief_timestamps": node_sum("belief_timestamp_comparisons"), "belief_valid": node_sum("belief_valid_checks"),
                   "receiver_guards": receiver["causal_guard_comparisons"], "receiver_softmax_max": receiver["softmax_max_comparisons"]}
    requant = {"kernel": kernel_sum("requantizations"), "gate_feature_roundings": sum(typed[k] for k in ("gate_feature_logit_roundings", "gate_feature_probability_roundings", "gate_feature_age_roundings")),
               "frontend_ratio_calls": frontend["ratio_calls"], "frontend_decimal_fractional_roundings": frontend["decimal_scale_fractional_branches"],
               "receiver_probability_roundings": receiver["probability_code_rounds"]}
    divisions = {"gate_feature": sum(typed[k] for k in ("gate_feature_logit_divisions", "gate_feature_probability_divisions", "gate_feature_age_divisions")),
                 "frontend": frontend["integer_divisions"]}
    negations = {"frontend_rounding_negates": frontend["rounding_negates"]}
    softmax = {"exp": receiver["softmax_exp"], "normalizing_divisions": receiver["softmax_divisions"],
               "mean_divisions": receiver["mean_divisions"], "branch_scale_multiplications": receiver["branch_scale_multiplies"],
               "fusion_adds": receiver["fusion_adds"], "shift_subtracts": receiver["softmax_shift_subtracts"],
               "sum_adds": receiver["softmax_sum_adds"], "max_comparisons": receiver["softmax_max_comparisons"]}
    return {"adds": _axis(sum(adds.values()), "logical_add_sub_operations", adds,
                              kernel_sources("adds") + kernel_sources("subtracts") + ["typed_policy_counters.gate_bias_adds", "typed_policy_counters.gate_feature_probability_adds", "typed_policy_counters.local_cache_l1_reduction_adds", "typed_policy_counters.local_cache_l1_subtracts", "frontend_record.totals.bin_sum_adds", "frontend_record.totals.bin_count_adds", "frontend_record.totals.baseline_sum_adds", "frontend_record.totals.baseline_count_adds", "frontend_record.totals.ratio_subtracts", "frontend_record.totals.rounding_complement_subtracts", "frontend_record.totals.rounding_increment_adds", "node_feedback_counters.belief_age_subtracts", "receiver_counters.fusion_adds", "receiver_counters.softmax_shift_subtracts", "receiver_counters.softmax_sum_adds"]),
            "comparisons": _axis(sum(comparisons.values()), "logical_comparisons", comparisons, kernel_sources("comparisons") + ["typed_policy_counters.gate_feature_logit_clamp_comparisons", "typed_policy_counters.gate_feature_age_clamp_comparisons", "typed_policy_counters.gate_feature_identity_comparisons", "typed_policy_counters.gate_strict_threshold_comparisons", "typed_policy_counters.local_cache_l1_abs_sign_comparisons", "typed_policy_counters.local_cache_threshold_comparisons", "frontend_record.totals.ratio_clamps", "frontend_record.totals.ratio_nearest_even_branches", "frontend_record.totals.rounding_sign_comparisons", "frontend_record.totals.rounding_parity_checks", "node_feedback_counters.belief_age_clamps", "node_feedback_counters.belief_timestamp_comparisons", "node_feedback_counters.belief_valid_checks", "receiver_counters.causal_guard_comparisons", "receiver_counters.softmax_max_comparisons"]),
            "requantizations": _axis(sum(requant.values()), "compound_requantization_events", requant, kernel_sources("requantizations") + ["typed_policy_counters.gate_feature_logit_roundings", "typed_policy_counters.gate_feature_probability_roundings", "typed_policy_counters.gate_feature_age_roundings", "frontend_record.totals.ratio_calls", "frontend_record.totals.decimal_scale_fractional_branches", "receiver_counters.probability_code_rounds"]),
            "integer_divisions": _axis(sum(divisions.values()), "integer_quotient_remainder_calls", divisions, ["typed_policy_counters.gate_feature_logit_divisions", "typed_policy_counters.gate_feature_probability_divisions", "typed_policy_counters.gate_feature_age_divisions", "frontend_record.totals.integer_divisions"]),
            "integer_negations": _axis(sum(negations.values()), "integer_negations", negations, ["frontend_record.totals.rounding_negates"]),
            "softmax_log_exp": _axis(softmax["exp"], "floating_softmax_exp_calls", softmax, ["receiver_counters.softmax_exp", "receiver_counters.softmax_divisions", "receiver_counters.mean_divisions", "receiver_counters.branch_scale_multiplies", "receiver_counters.fusion_adds", "receiver_counters.softmax_shift_subtracts", "receiver_counters.softmax_sum_adds", "receiver_counters.softmax_max_comparisons"])}


__all__ = ["derive_primitive_axes"]
