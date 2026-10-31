import numpy as np
import pytest

from autorole.models.int8_incremental import IncrementalAffine, IncrementalMLP
from autorole.models.int8_linear import accumulate, quantize_head
from autorole.models.int8_mlp import accumulate_mlp


def _head_model():
    return {"W": np.array([[2, -1], [3, 4], [-2, 1]], dtype=np.int8),
            "bias": np.array([7, -5], dtype=np.int32), "input_scale": 1 / 127,
            "weight_scale": 1 / 127, "dimension": 3, "n_classes": 2}


def _mlp_model():
    return {"W1": np.array([[2, -3], [4, 1], [-2, 5]], dtype=np.int8),
            "b1": np.array([3, -4], dtype=np.int32), "w1_scale": 6.0,
            "hidden_multiplier_q30": 1 << 30, "W2": np.array([[3, -2], [1, 4]], dtype=np.int8),
            "b2": np.array([9, -6], dtype=np.int32), "dimension": 3, "hidden": 2,
            "n_classes": 2, "output_scale": 1.0}


def test_affine_hardcoded_memo_delta_and_counter_contract():
    runner = IncrementalAffine(_head_model())
    assert runner.infer(np.array([1, 2, 3], dtype=np.int8)).tolist() == [9, 5]
    assert runner.infer(np.array([1, 2, 3], dtype=np.int8)).tolist() == [9, 5]
    assert runner.infer(np.array([2, 2, 3], dtype=np.int8)).tolist() == [11, 4]
    assert runner.counters == {
        "invocations": 3, "memoized_calls": 1, "macs": 8, "adds": 2,
        "comparisons": 9, "subtracts": 1, "requantizations": 0, "clamps": 0,
        "state_read_bytes": 42, "state_write_bytes": 20,
        "input_changed_codes": 4, "hidden_changed_codes": 0,
        "dense_first_layer_calls": 0, "delta_first_layer_calls": 0,
        "dense_output_calls": 1, "delta_output_calls": 1,
        "persistent_state_bytes": 11,
    }


def test_mlp_hardcoded_whole_memo_and_costs():
    runner = IncrementalMLP(_mlp_model())
    q = np.array([1, 2, 3], dtype=np.int8)
    assert runner.infer(q).tolist() == [40, 20]
    assert runner.infer(q).tolist() == [40, 20]
    assert runner.counters == {
        "invocations": 2, "memoized_calls": 1, "macs": 10, "adds": 4,
        "comparisons": 8, "subtracts": 0, "requantizations": 2, "clamps": 2,
        "state_read_bytes": 24, "state_write_bytes": 21,
        "input_changed_codes": 3, "hidden_changed_codes": 2,
        "dense_first_layer_calls": 1, "delta_first_layer_calls": 0,
        "dense_output_calls": 1, "delta_output_calls": 0,
        "persistent_state_bytes": 21,
    }


def test_mlp_first_call_materializes_output_bias_when_relu_is_all_zero():
    model = _mlp_model()
    model["b1"] = np.array([-100, -100], dtype=np.int32)
    runner = IncrementalMLP(model)
    np.testing.assert_array_equal(runner.infer(np.zeros(3, dtype=np.int8)), model["b2"])
    assert runner.counters["dense_output_calls"] == 1


def test_incremental_outputs_match_independent_dense_references_across_skips():
    head = quantize_head(np.array([[.2, -.1], [.3, .4], [-.2, .1], [.05, -.03]]), n_classes=2)
    mlp = _mlp_model()
    affine_runner, mlp_runner = IncrementalAffine(head), IncrementalMLP(mlp)
    inputs = [np.array([2, -1, 3], dtype=np.int8), np.array([2, -1, 3], dtype=np.int8),
              np.array([2, 4, 3], dtype=np.int8), np.array([-2, 4, 3], dtype=np.int8),
              np.array([-2, 4, 3], dtype=np.int8)]
    for q in inputs:
        np.testing.assert_array_equal(affine_runner.infer(q), accumulate(head, q[None, :])[0])
        expected, hidden = accumulate_mlp(mlp, q[None, :], hidden_codes=True)
        np.testing.assert_array_equal(mlp_runner.infer(q), expected[0])
        np.testing.assert_array_equal(mlp_runner.state["hidden"], hidden[0])


def test_input_boundaries_and_invalid_models_are_rejected():
    runner = IncrementalAffine(_head_model())
    for bad in (np.array([1, 2], dtype=np.int8), np.array([1, 2, -128], dtype=np.int8),
                np.array([[1, 2, 3]], dtype=np.int8), np.array([1, 2, 3], dtype=np.int16)):
        with pytest.raises(ValueError):
            runner.infer(bad)
    invalid = _head_model()
    invalid["W"] = invalid["W"].copy(); invalid["W"][0, 0] = -128
    with pytest.raises(ValueError):
        IncrementalAffine(invalid)
