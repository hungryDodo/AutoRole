import numpy as np
import pytest

from autorole.models.gas_prestimulus import prestimulus_training_rows, rollout_prestimulus_full
from autorole.models.int8_mlp import accumulate_mlp
from autorole.data.gas_wire import decode_score


def _full():
    return {"W1": np.zeros((32, 32), dtype=np.int8), "b1": np.zeros(32, dtype=np.int32), "w1_scale": 6.0,
            "hidden_multiplier_q30": 1 << 30, "W2": np.zeros((32, 10), dtype=np.int8),
            "b2": np.arange(10, dtype=np.int32), "dimension": 32, "hidden": 32,
            "n_classes": 10, "output_scale": 1.0}


def test_prestimulus_full_calls_once_reports_t20_and_holds_to_t80():
    q, full = np.zeros((9, 32), dtype=np.int8), _full()
    trace = rollout_prestimulus_full(q, full)
    init = trace["initialization"]
    assert init["tick"] == 20 and init["report_count"] == 9
    assert all(row["full"] and row["branch"] == "full" for row in init["actions"])
    assert trace["kernel_counters"]["full"]["invocations"] == 9
    assert trace["costs"]["policy_kernel"]["score_messages"] == 9
    assert trace["costs"]["policy_kernel"]["score_tx_application_bytes"] == 9 * 46
    assert len(trace["ticks"]) == 60 and all(row["report_count"] == 0 for row in trace["ticks"])
    assert all(not action["active"] for row in trace["ticks"] for action in row["actions"])
    assert all(row["receiver_prediction"] is init["receiver_prediction"] for row in trace["ticks"])
    buffers = trace["runtime_buffer_record"]
    assert buffers["per_tick"][0]["tick"] == 20 and buffers["logical_highwater_bytes"] == 334
    assert buffers["per_tick"][-1]["end_live_components"]["receiver_prediction"] == 0
    expected = accumulate_mlp(full, q)[0]
    for packet in init["score_messages"]:
        # Dense reference output is the canonical full output embedded in each score packet.
        np.testing.assert_array_equal(decode_score(packet)["acc"], expected)
    assert np.asarray(init["receiver_prediction"]["mean_logits"]).shape == (10,)
    assert trace["kernel_counters"]["full"]["persistent_state_bytes"] == 9 * 232
    np.testing.assert_array_equal(expected, np.arange(10, dtype=np.int32))


def test_prestimulus_rejects_invalid_q_before_model_execution_and_keeps_incomplete_coverage():
    full = _full()
    with pytest.raises(ValueError): rollout_prestimulus_full(np.zeros((8, 32), dtype=np.int8), full)
    with pytest.raises(ValueError): rollout_prestimulus_full(np.full((9, 32), -128, dtype=np.int8), full)
    hidden1 = dict(full); hidden1["W1"] = np.zeros((32, 1), dtype=np.int8); hidden1["b1"] = np.zeros(1, dtype=np.int32)
    hidden1["W2"] = np.zeros((1, 10), dtype=np.int8); hidden1["hidden"] = 1
    with pytest.raises(ValueError, match="hidden=32"):
        rollout_prestimulus_full(np.zeros((9, 32), dtype=np.int8), hidden1)
    trace = rollout_prestimulus_full(np.zeros((9, 32), dtype=np.int8), full, instrumentation={"sensing_samples": 0})
    assert trace["costs"]["cost_coverage"]["complete"] is False
    assert all(not any(value for value in row.values()) for row in trace["node_feedback_counters"])


def test_training_rows_literal_order_labels_weights_and_validation():
    q = np.zeros((2, 9, 32), dtype=np.int8); q[0, :, 0] = np.arange(9, dtype=np.int8); q[1, :, 0] = np.arange(9, 18, dtype=np.int8)
    prepared = prestimulus_training_rows(q, np.array([2, 7], dtype=np.int64))
    assert prepared["q"].shape == (2 * 60 * 9, 32) and prepared["q"].dtype == np.int8
    assert prepared["q"][0, 0] == 0 and prepared["q"][8, 0] == 8 and prepared["q"][9, 0] == 0
    assert prepared["q"][540, 0] == 9
    assert prepared["labels"].tolist() == [2] * 540 + [7] * 540
    assert np.mean(prepared["weights"]) == 1.0 and not prepared["metadata"]["repetitions_are_independent_samples"]
    with pytest.raises(ValueError): prestimulus_training_rows(q.astype(np.int16), np.array([2, 7]))
    poisoned = q.copy(); poisoned[0, 0, 0] = -128
    with pytest.raises(ValueError): prestimulus_training_rows(poisoned, np.array([2, 7]))
    with pytest.raises(ValueError): prestimulus_training_rows(q, np.array([-1, 7]))
