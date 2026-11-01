from copy import deepcopy

import pytest

from autorole.models.gas_primitive_vector import derive_primitive_axes


def _raw():
    typed = {name: 0 for name in (
        "gate_bias_adds", "gate_feature_probability_adds", "local_cache_l1_reduction_adds", "local_cache_l1_subtracts",
        "gate_feature_logit_clamp_comparisons", "gate_feature_age_clamp_comparisons", "gate_feature_identity_comparisons",
        "gate_strict_threshold_comparisons", "local_cache_l1_abs_sign_comparisons", "local_cache_threshold_comparisons",
        "gate_feature_logit_roundings", "gate_feature_probability_roundings", "gate_feature_age_roundings",
        "gate_feature_logit_divisions", "gate_feature_probability_divisions", "gate_feature_age_divisions")}
    frontend = {name: 0 for name in ("bin_sum_adds", "bin_count_adds", "baseline_sum_adds", "baseline_count_adds", "ratio_subtracts", "rounding_complement_subtracts", "rounding_increment_adds", "rounding_negates", "ratio_clamps", "ratio_nearest_even_branches", "rounding_sign_comparisons", "rounding_parity_checks", "ratio_rounding_half_checks", "decimal_scale_fractional_branches", "integer_divisions", "ratio_calls")}
    receiver = {name: 0 for name in ("fusion_adds", "softmax_shift_subtracts", "softmax_sum_adds", "branch_scale_multiplies", "softmax_exp", "softmax_divisions", "mean_divisions", "softmax_max_comparisons", "causal_guard_comparisons", "probability_code_rounds")}
    node = {name: 0 for name in ("belief_age_subtracts", "belief_age_clamps", "belief_timestamp_comparisons", "belief_valid_checks")}
    kernel = {"adds": 0, "subtracts": 0, "comparisons": 0, "requantizations": 0}
    return {"kernel_counters": {"cheap": dict(kernel), "full": dict(kernel)}, "typed_policy_counters": typed,
            "receiver_counters": receiver, "node_feedback_counters": [dict(node) for _ in range(9)],
            "frontend_record": {"totals": frontend}}


def test_hand_counted_subtract_round_and_softmax_components_are_explicit():
    raw = _raw(); raw["kernel_counters"]["cheap"].update(adds=2, subtracts=3, requantizations=4)
    raw["typed_policy_counters"].update(local_cache_l1_subtracts=5, gate_feature_logit_roundings=6)
    raw["frontend_record"]["totals"].update(ratio_subtracts=7, rounding_complement_subtracts=8, rounding_negates=9, ratio_calls=10, integer_divisions=11)
    raw["node_feedback_counters"][0]["belief_age_subtracts"] = 12
    raw["receiver_counters"].update(softmax_exp=10, softmax_divisions=10, mean_divisions=10, branch_scale_multiplies=90, fusion_adds=80, softmax_shift_subtracts=10, softmax_sum_adds=9, softmax_max_comparisons=9)
    axes = derive_primitive_axes(raw)
    assert axes["adds"]["components"]["kernel_delta_subtracts"] == 3
    assert axes["adds"]["components"]["frontend_rounding_complement_subtracts"] == 8
    assert axes["adds"]["components"]["belief_age_subtracts"] == 12
    assert axes["requantizations"]["components"]["gate_feature_roundings"] == 6
    assert axes["requantizations"]["components"]["frontend_ratio_calls"] == 10
    assert axes["integer_negations"]["value"] == 9
    assert axes["softmax_log_exp"]["components"]["branch_scale_multiplications"] == 90
    assert axes["softmax_log_exp"]["components"]["mean_divisions"] == 10


def test_rounding_half_diagnostic_is_not_a_second_comparison_and_fractional_parse_requants():
    raw = _raw(); front = raw["frontend_record"]["totals"]
    front.update(ratio_nearest_even_branches=2, ratio_rounding_half_checks=1, decimal_scale_fractional_branches=3)
    axes = derive_primitive_axes(raw)
    assert axes["comparisons"]["value"] == 2
    assert axes["comparisons"]["components"]["frontend_rounding_branches"] == 2
    assert "ratio_rounding_half_checks" not in axes["comparisons"]["source_fields"]
    assert axes["requantizations"]["components"]["frontend_decimal_fractional_roundings"] == 3


@pytest.mark.parametrize("path", [("typed_policy_counters", "local_cache_l1_subtracts"), ("frontend_record", "ratio_calls"), ("receiver_counters", "probability_code_rounds")])
def test_missing_detailed_sources_fail_closed(path):
    raw = _raw(); parent, key = path
    target = raw[parent]["totals"] if parent == "frontend_record" else raw[parent]
    del target[key]
    with pytest.raises(ValueError, match="lacks required primitive fields"):
        derive_primitive_axes(raw)


def test_negative_or_boolean_counter_stops():
    raw = _raw(); raw["receiver_counters"]["softmax_exp"] = True
    with pytest.raises(ValueError): derive_primitive_axes(raw)
