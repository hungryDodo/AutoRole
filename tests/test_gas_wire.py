"""Source-free exact packet and causal-state tests for gas wire protocol."""
import struct
import numpy as np
import pytest

from autorole.data.gas_wire import (
    BELIEF_COUNTER_FIELDS, CHEAP, FEEDBACK_BYTES, FULL, SCORE_BYTES, CausalBeliefState, ReceiverCache,
    decode_feedback, decode_score, encode_feedback, encode_score,
)


def _acc(value): return np.asarray([value + i for i in range(10)], dtype=np.int32)


def test_literal_little_endian_goldens_use_independent_struct_reference():
    packet = encode_score(0x01020304, 8, FULL, _acc(-4))
    assert packet == struct.pack("<IBB10i", 0x01020304, 8, 1, *range(-4, 6))
    assert len(packet) == SCORE_BYTES == 46 and decode_score(packet)["acc"].tolist() == list(range(-4, 6))
    feedback = encode_feedback(7, np.arange(10, dtype=np.uint8))
    assert feedback == struct.pack("<IB10B", 7, 2, *range(10))
    assert len(feedback) == FEEDBACK_BYTES == 15 and decode_feedback(feedback)["codes"].tolist() == list(range(10))


def test_strict_packet_types_lengths_ranges_and_type_are_rejected():
    with pytest.raises(ValueError): encode_score(0, 9, CHEAP, _acc(0))
    with pytest.raises(ValueError): encode_score(0, 0, CHEAP, _acc(0).astype(np.int64))
    with pytest.raises(ValueError): decode_score(bytearray(46))
    with pytest.raises(ValueError): decode_score(bytes(45))
    with pytest.raises(ValueError): decode_feedback(bytes(15))
    with pytest.raises(ValueError): encode_feedback(0, np.arange(10, dtype=np.int16))


def test_uniform_delayed_context_reset_and_immutable_copy():
    state = CausalBeliefState()
    assert state.before_decision(21)["probability_codes"].tolist() == [26] * 10
    packet = encode_feedback(21, np.full(10, 33, dtype=np.uint8))
    with pytest.raises(ValueError, match="current or future"): state.receive(packet, 21)
    state.receive(packet, 22)
    context = state.before_decision(22); context["probability_codes"][0] = 0
    assert state.before_decision(22)["probability_codes"][0] == 33
    assert state.before_decision(22)["age"] == 1
    with pytest.raises(ValueError, match="duplicate"): state.receive(packet, 23)
    with pytest.raises(ValueError, match="rewinds"): state.before_decision(21)
    state.reset(); assert state.before_decision(23)["probability_codes"].tolist() == [26] * 10


def test_belief_primitive_accounting_counts_only_accepted_causal_transitions():
    state = CausalBeliefState()
    state.before_decision(21)       # initial uniform context
    state.before_decision(21)       # equal-timestamp context is legal
    state.receive(encode_feedback(21, np.full(10, 33, dtype=np.uint8)), 22)
    state.before_decision(22)       # delivered feedback is now causal
    counts = state.logical_counts()
    assert tuple(counts) == BELIEF_COUNTER_FIELDS
    assert counts == {
        "feedback_rx_packets": 1, "feedback_rx_bytes": 15,
        "feedback_decode_fields": 12, "belief_state_writes": 15,
        "belief_receive_calls": 1, "belief_before_decision_calls": 3,
        "belief_timestamp_comparisons": 5, "belief_valid_checks": 4,
        "belief_age_subtracts": 1, "belief_age_clamps": 1,
        "belief_codes_copied_bytes": 40,
        "belief_declared_state_read_bytes": 50,
        "belief_declared_state_write_bytes": 31,
        "belief_caller_copy_bytes": 30,
        "belief_last_decision_clock_updates": 4,
    }
    before = counts.copy()
    with pytest.raises(ValueError, match="current or future"):
        state.receive(encode_feedback(22, np.full(10, 34, dtype=np.uint8)), 22)
    with pytest.raises(ValueError, match="rewinds"):
        state.before_decision(21)
    assert state.logical_counts() == before


def test_terminal_next_tick_feedback_is_counted_without_exposing_it_early():
    state = CausalBeliefState()
    state.before_decision(80)
    packet = encode_feedback(80, np.full(10, 31, dtype=np.uint8))
    with pytest.raises(ValueError, match="current or future"):
        state.receive(packet, 80)
    state.receive(packet, 81)
    terminal = state.before_decision(81)
    assert terminal["generation_tick"] == 80 and terminal["age"] == 1
    counts = state.logical_counts()
    assert counts["feedback_rx_packets"] == 1
    assert counts["belief_receive_calls"] == 1
    assert counts["belief_before_decision_calls"] == 2


def test_branch_scale_current_receipts_and_cached_receipts_are_separate():
    cache = ReceiverCache([.25, .5])
    reports = [encode_score(21, 0, CHEAP, _acc(4)), encode_score(21, 1, FULL, _acc(4))]
    cache.ingest(reports, 21)
    current = cache.fuse(decision_tick=21, required_current_nodes=(0, 1))
    expected = (_acc(4) * .25 + _acc(4) * .5) / 2
    np.testing.assert_allclose(current["mean_logits"], expected)
    cached = cache.fuse(decision_tick=22, active_nodes=(0, 1))
    np.testing.assert_allclose(cached["mean_logits"], expected)
    with pytest.raises(ValueError, match="required current"):
        cache.fuse(decision_tick=22, required_current_nodes=(0, 1))
    with pytest.raises(ValueError, match="required current"):
        cache.fuse(decision_tick=22, required_current_nodes=(2,), active_nodes=(0, 1))


def test_duplicate_same_cut_future_and_exact_state_bytes_are_rejected():
    cache = ReceiverCache([1., 1.])
    duplicate = [encode_score(1, 0, CHEAP, _acc(0)), encode_score(1, 0, FULL, _acc(1))]
    with pytest.raises(ValueError, match="duplicate"): cache.ingest(duplicate, 1)
    with pytest.raises(ValueError, match="exact current"):
        cache.ingest(encode_score(2, 0, CHEAP, _acc(0)), 1)
    cache.ingest(encode_score(5, 0, CHEAP, _acc(0)), 5)
    with pytest.raises(ValueError, match="rewinds"):
        cache.fuse(decision_tick=4, active_nodes=(0,))
    with pytest.raises(ValueError, match="duplicates or rewinds"):
        cache.ingest(encode_score(5, 0, FULL, _acc(9)), 5)
    before = cache.fuse(decision_tick=5, active_nodes=(0,))["mean_logits"].copy()
    with pytest.raises(ValueError, match="exact current"):
        cache.ingest([encode_score(6, 1, CHEAP, _acc(3)), encode_score(5, 0, FULL, _acc(99))], 6)
    np.testing.assert_array_equal(cache.fuse(decision_tick=5, active_nodes=(0,))["mean_logits"], before)
    receiver_bytes = cache.state_accounting()
    assert receiver_bytes["array_bytes"] == sum(receiver_bytes["components"][key] for key in
                                               ("acc_int32", "branch_uint8", "tick_uint32", "valid_uint8")) == 414
    belief_bytes = CausalBeliefState.state_accounting()
    assert belief_bytes["total_declared_bytes"] == belief_bytes["array_bytes"] + belief_bytes["control_guard_bytes"] == 19


def test_receiver_primitive_counts_follow_actual_fusion_and_cached_reads():
    cache = ReceiverCache([.25, .5])
    cache.ingest([encode_score(21, 0, CHEAP, _acc(4)), encode_score(21, 1, FULL, _acc(4))], 21)
    cache.fuse(decision_tick=21, required_current_nodes=(0, 1))
    c = cache.logical_counts()
    assert c["fusion_calls"] == 1 and c["branch_scale_multiplies"] == 20
    assert c["fusion_adds"] == 10 and c["mean_divisions"] == 10
    assert c["softmax_max_comparisons"] == 9 and c["softmax_shift_subtracts"] == 10
    assert c["softmax_sum_adds"] == 9 and c["softmax_exp"] == c["softmax_divisions"] == 10
    assert c["probability_code_multiplies"] == c["probability_code_rounds"] == 10
    assert c["state_read_bytes"] == 106 and c["state_write_bytes"] == 100
    assert c["branch_scale_metadata_read_bytes"] == 16 and c["causal_guard_comparisons"] == 7
    cache.fuse(decision_tick=22, active_nodes=(0, 1))
    c = cache.logical_counts()
    assert c["state_read_bytes"] == 202 and c["state_write_bytes"] == 104
    assert c["fusion_calls"] == 2 and c["causal_guard_comparisons"] == 10
    before = c.copy()
    with pytest.raises(ValueError): cache.fuse(decision_tick=20, active_nodes=(0,))
    assert cache.logical_counts() == before
    assert not cache.accounting_scope()["complete_deployment_cost"]


@pytest.mark.parametrize("nodes", [1, 9])
def test_opt_in_receiver_buffer_record_tracks_named_intermediates_and_transfer(nodes):
    cache = ReceiverCache([.25, .5], observe_buffers=True)
    reports = [encode_score(21, node, CHEAP if node % 2 == 0 else FULL, _acc(4 + node))
               for node in range(nodes)]
    cache.ingest(reports, 21)
    fused = cache.fuse(decision_tick=21, required_current_nodes=tuple(range(nodes)))
    raw = np.stack([_acc(4 + node) for node in range(nodes)]).astype(np.float64)
    scales = np.asarray([.25 if node % 2 == 0 else .5 for node in range(nodes)])[:, None]
    logits = raw * scales; mean = logits.mean(axis=0); shifted = mean - mean.max()
    probabilities = np.exp(shifted) / np.exp(shifted).sum()
    np.testing.assert_allclose(fused["mean_logits"], mean)
    np.testing.assert_allclose(fused["probabilities"], probabilities)
    np.testing.assert_array_equal(fused["probability_codes"], np.rint(255 * probabilities).astype(np.uint8))

    record = cache.buffer_execution_record()
    assert record["schema"] == "autorole.gas-receiver-buffers.v1" and record["enabled"]
    assert len(record["fusions"]) == 1
    fusion = record["fusions"][0]
    assert fusion["decision_tick"] == 21 and fusion["active_nodes"] == list(range(nodes))
    assert fusion["peak_payload_bytes"] == (320 if nodes == 1 else 1512)
    assert fusion["logical_read_bytes"] == 258 * nodes + 656
    assert fusion["logical_write_bytes"] == 209 * nodes + 506
    assert fusion["transferred_output_bytes"] == 170
    assert fusion["end_observer_owned_bytes"] == 0
    assert record["totals"] == {
        "logical_read_bytes": fusion["logical_read_bytes"],
        "logical_write_bytes": fusion["logical_write_bytes"],
        "logical_highwater_bytes": fusion["peak_payload_bytes"],
    }
    names = [event["component"] for event in fusion["events"]]
    assert names.count("prob_scaled_f64") == 4 and names.count("prob_rounded_f64") == 4
    assert names.count("codes_u8") == 3
    assert [event["op"] for event in fusion["events"][-3:]] == ["transfer"] * 3


def test_receiver_buffer_observer_default_has_metadata_but_no_fusions():
    cache = ReceiverCache([1., 1.])
    record = cache.buffer_execution_record()
    assert record["enabled"] is False and record["fusions"] == []
    assert record["totals"] == {
        "logical_read_bytes": 0, "logical_write_bytes": 0, "logical_highwater_bytes": 0,
    }
