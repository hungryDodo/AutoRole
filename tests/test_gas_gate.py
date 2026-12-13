from pathlib import Path
import ctypes
import shutil
import subprocess

import numpy as np
import pytest

from autorole.models.gas_gate import (accumulate_gate, age_feature_code, encode_features, export_gate,
    fit_ridge_gate, gate_action, initial_probability_codes, probability_feature_codes,
    quantize_probabilities, threshold_accumulator)
from autorole.models.gas_policy_accounting import add


def _oracle_even(n, d):
    sign = -1 if n < 0 else 1; q, r = divmod(abs(n), d)
    return sign * (q + int(2 * r > d or (2 * r == d and q & 1)))


def test_common_feedback_is_exact_scalar_shift_for_fixed_local_state():
    rng = np.random.default_rng(314)
    model = export_gate({"weights": rng.normal(size=30), "bias": 0.1}, fit_logit_max_abs_accumulator=250)
    weights = np.array(model["weights"], dtype=np.int64)
    local = rng.integers(-500, 501, size=(9, 10), dtype=np.int32)
    reference = None
    for age, codes in [(0, initial_probability_codes()), (1, np.arange(10)), (8, np.arange(10) * 25)]:
        scores = []
        for node, logits in enumerate(local):
            x = encode_features(logits, codes, age, node, 250)
            projection = int(weights[10:20] @ x[10:20])
            assert abs(projection) <= 10 * 127**2
            scalar = projection + int(weights[20] * x[20])
            rest = model["bias"] + int(weights[:10] @ x[:10]) + int(weights[21:] @ x[21:])
            acc, decision = gate_action(model, x, rest + scalar)
            assert int(acc) == rest + scalar and not decision
            scores.append(int(acc))
        centered = np.subtract(scores, scores[0])
        if reference is not None:
            np.testing.assert_array_equal(centered, reference)
        reference = centered


def test_feature_boundaries_initial_context_identity_age_and_negative_half_tie():
    assert initial_probability_codes().tolist() == [26] * 10
    assert probability_feature_codes(np.full(10, 26, dtype=np.uint8)).tolist() == [-101] * 10
    assert age_feature_code(4) == 64 and age_feature_code(8) == 127
    assert age_feature_code(9) == age_feature_code(256) == 127
    features = encode_features(np.array([-1] + [0] * 9, dtype=np.int32), initial_probability_codes(), 8, 3, 254)
    assert features[:10].tolist() == [0] * 10  # -127/254 = -0.5, nearest-even is zero.
    assert features[20] == 127 and features[21:].tolist() == [0, 0, 0, 127, 0, 0, 0, 0, 0]
    assert quantize_probabilities(np.full(10, 26 / 255)).tolist() == [26] * 10


def test_fit_standardization_is_folded_back_to_raw_code_prediction():
    x = np.array([[i - 4, 2 * i - 8] + [0] * 28 for i in range(9)], dtype=np.int8)
    y = np.array([.2 * row[0] - .05 * row[1] + .3 for row in x], dtype=np.float64)
    fitted = fit_ridge_gate(x, y)
    raw = (x.astype(float) / 127.) @ fitted["weights"] + fitted["bias"]
    standardized_weights = fitted["weights"] * fitted["standardization_scale"]
    standardized_bias = fitted["bias"] + fitted["standardization_mean"] @ fitted["weights"]
    standardized = ((x.astype(float) / 127. - fitted["standardization_mean"]) / fitted["standardization_scale"]) @ standardized_weights + standardized_bias
    np.testing.assert_allclose(raw, standardized, rtol=0, atol=1e-12)


def test_export_strict_tie_threshold_and_invalid_or_overflow_models():
    model = export_gate({"weights": np.r_[1.0, np.zeros(29)], "bias": 0.0}, fit_logit_max_abs_accumulator=100)
    codes = np.r_[np.array([1], dtype=np.int8), np.zeros(29, dtype=np.int8)]
    accumulator = accumulate_gate(model, codes)
    assert gate_action(model, codes, accumulator) == (accumulator, False)
    assert gate_action(model, codes, int(accumulator) - 1) == (accumulator, True)
    assert threshold_accumulator(model, 0.0) == 0
    with pytest.raises(ValueError): encode_features(np.zeros(10, dtype=np.int32), np.zeros(10, dtype=np.uint8), -1, 0, 1)
    with pytest.raises(ValueError): encode_features(np.zeros(10, dtype=np.int32), np.zeros(10, dtype=np.uint8), 0, 0, 0)
    poisoned = dict(model); poisoned["bias"] = np.iinfo(np.int32).max; poisoned["weights"] = [127] * 30
    with pytest.raises(ValueError, match="bound"): accumulate_gate(poisoned, codes)


def test_gate_typed_primitives_are_hand_counted_and_strict_at_tie():
    model = export_gate({"weights": np.r_[1.0, np.zeros(29)], "bias": 0.0}, fit_logit_max_abs_accumulator=254)
    counters = {}
    features = encode_features(np.array([-1] + [0] * 9, dtype=np.int32), initial_probability_codes(), 4, 8, 254,
                               counters=counters)
    accumulator, selected = gate_action(model, features, 0, counters=counters)
    assert (int(accumulator), selected) == (0, False)  # strict threshold tie
    assert counters == {
        "gate_feature_logit_multiplications": 10, "gate_feature_logit_divisions": 10,
        "gate_feature_logit_roundings": 10, "gate_feature_logit_clamp_comparisons": 20,
        "gate_feature_probability_multiplications": 10, "gate_feature_probability_divisions": 10,
        "gate_feature_probability_roundings": 10, "gate_feature_probability_adds": 10,
        "gate_feature_age_multiplications": 1, "gate_feature_age_divisions": 1,
        "gate_feature_age_roundings": 1, "gate_feature_age_clamp_comparisons": 1,
        "gate_feature_identity_comparisons": 9, "gate_feature_identity_writes": 9,
        "gate_macs": 30, "gate_bias_adds": 1, "gate_strict_threshold_comparisons": 1,
    }


@pytest.mark.parametrize("increment", [True, np.bool_(False), 1.5])
def test_typed_counter_rejects_nonintegral_or_boolean_increment(increment):
    with pytest.raises(ValueError):
        add({}, gate_macs=increment)
    with pytest.raises(ValueError):
        add({"gate_macs": increment}, gate_macs=1)


def test_ridge_to_export_preserves_feature_units_not_one_over127_slope():
    codes = np.zeros((11, 30), dtype=np.int8)
    codes[:, 0] = np.arange(-100, 101, 20, dtype=np.int16).astype(np.int8)
    fitted = fit_ridge_gate(codes, .5 * codes[:, 0].astype(float) / 127.)
    model = export_gate(fitted, fit_logit_max_abs_accumulator=100)
    predicted = np.array([accumulate_gate(model, row) for row in codes]) * model["output_scale"]
    assert np.max(np.abs(predicted - .5 * codes[:, 0].astype(float) / 127.)) < .005


@pytest.mark.skipif(shutil.which("cc") is None, reason="C compiler unavailable")
def test_c_api_matches_independent_integer_oracle_and_strict_tie(tmp_path):
    source, library = Path(__file__).resolve().parents[1] / "src/autorole/models/gas_gate.c", tmp_path / "gas_gate.so"
    subprocess.run(["cc", "-std=c11", "-shared", "-fPIC", "-Wall", "-Wextra", "-Werror", str(source), "-o", str(library)], check=True, timeout=10)
    c = ctypes.CDLL(str(library))
    c.gas_gate_feature_codes.argtypes = [ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint8), ctypes.c_uint32, ctypes.c_uint8, ctypes.c_int32, ctypes.POINTER(ctypes.c_int8)]
    score = np.array([-1, 1, 254] + [0] * 7, dtype=np.int32); probability = np.array([26, 255, 0] + [17] * 7, dtype=np.uint8); actual = np.empty(30, dtype=np.int8)
    assert c.gas_gate_feature_codes(score.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), probability.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), 4, 8, 254, actual.ctypes.data_as(ctypes.POINTER(ctypes.c_int8))) == 1
    expected = np.array([max(-127, min(127, _oracle_even(127 * int(v), 254))) for v in score] + [_oracle_even(254 * int(v), 255) - 127 for v in probability] + [64] + [0] * 8 + [127], dtype=np.int8)
    np.testing.assert_array_equal(actual, expected)
    c.gas_gate_action.argtypes = [ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int8), ctypes.c_int32, ctypes.c_int32, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int)]
    weights, output, action = np.array([1, -2] + [0] * 28, dtype=np.int8), ctypes.c_int32(), ctypes.c_int()
    tie = 3 + int(actual[0]) - 2 * int(actual[1])
    assert c.gas_gate_action(actual.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), weights.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), 3, tie, ctypes.byref(output), ctypes.byref(action)) == 1
    assert action.value == 0
