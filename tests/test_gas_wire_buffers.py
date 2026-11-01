"""Focused logical-payload tests for the canonical gas wire observer."""
import gc
import numpy as np
import pytest

from autorole.data.gas_wire import (
    CHEAP, CausalBeliefState, ReceiverCache, decode_feedback, decode_score,
    encode_feedback, encode_score,
)
from autorole.data.gas_wire_buffers import WireBufferObserver


def _acc(value=0):
    return np.arange(value, value + 10, dtype=np.int32)


def test_codec_observer_records_canonical_bytes_metadata_and_payload_digests():
    observer = WireBufferObserver()
    score = encode_score(7, 2, CHEAP, _acc(), buffer_observer=observer)
    decode_score(score, buffer_observer=observer)
    feedback = encode_feedback(7, np.arange(10, dtype=np.uint8), buffer_observer=observer)
    decode_feedback(feedback, buffer_observer=observer)
    record = observer.record(mode="TEST", input_feature_sha256="a" * 64)
    assert record["schema"] == "autorole.gas-wire-buffers.v1"
    assert record["mode"] == "TEST" and record["input_feature_sha256"] == "a" * 64
    assert [(call["op"], call["logical_read_bytes"], call["logical_write_bytes"])
            for call in record["calls"]] == [
                ("encode_score", 40, 46), ("decode_score", 46, 40),
                ("encode_feedback", 10, 15), ("decode_feedback", 15, 10),
            ]
    assert [call["call_ordinal"] for call in record["calls"]] == list(range(4))
    for call in record["calls"]:
        assert call["packet_hex"] and all(len(digest) == 64 for digest in call["payload_sha256"].values())
        assert call["end_observer_owned_bytes"] == 0
    assert record["totals"] == {"calls": 4, "logical_read_bytes": 111,
                                "logical_write_bytes": 111, "logical_highwater_bytes": 46}


def test_receiver_and_belief_forward_shared_observer_without_changing_old_counters():
    observer = WireBufferObserver()
    cache = ReceiverCache([1.0, 1.0], buffer_observer=observer)
    packet = encode_score(9, 1, CHEAP, _acc(), buffer_observer=observer)
    returned = cache.ingest(packet, 9)
    returned[0]["acc"][0] = -99
    assert cache._acc[1, 0] == 0  # returned decoded row remains cache-independent.
    feedback = cache.feedback(9, {"probability_codes": np.arange(10, dtype=np.uint8)})
    belief = CausalBeliefState(buffer_observer=observer)
    belief.receive(feedback, 10)
    record = observer.record(mode="TEST", input_feature_sha256="b" * 64)
    traffic = {call["op"]: (call["logical_read_bytes"], call["logical_write_bytes"])
               for call in record["calls"]}
    assert traffic["receiver_ingest"] == (40, 0)
    assert traffic["belief_receive"] == (10, 0)
    assert cache.logical_counts()["score_rx_bytes"] == 46
    assert belief.logical_counts()["feedback_rx_bytes"] == 15


def test_invalid_packet_is_not_a_codec_trace_and_flat_belief_copy_is_explicit():
    observer = WireBufferObserver()
    with pytest.raises(ValueError):
        decode_score(bytes(45), buffer_observer=observer)
    codes = np.arange(10, dtype=np.uint8)
    observer.belief_copy(codes, tick=12, node_id=3)
    record = observer.record(mode="TEST", input_feature_sha256="c" * 64)
    assert len(record["calls"]) == 1
    assert record["calls"][0]["op"] == "belief_receive"
    assert record["calls"][0]["node_id"] == 3
    assert record["calls"][0]["logical_read_bytes"] == 10


def test_decoded_array_weak_lifetimes_cover_batch_peak_and_real_release():
    observer = WireBufferObserver()
    cache = ReceiverCache([1.0, 1.0], buffer_observer=observer)
    packets = [encode_score(15, node, CHEAP, _acc(node)) for node in range(9)]
    returned = cache.ingest(packets, 15)
    lifetime = observer.record(mode="TEST", input_feature_sha256="d" * 64)["decoded_lifetimes"]
    assert lifetime["peak_live_payload_bytes"] == lifetime["live_payload_bytes_at_record"] == 360
    assert [event["op"] for event in lifetime["events"]] == ["allocate"] * 9
    assert [event["at_call_ordinal"] for event in lifetime["events"]] == list(range(9))
    del returned
    gc.collect()
    lifetime = observer.record(mode="TEST", input_feature_sha256="d" * 64)["decoded_lifetimes"]
    assert lifetime["live_payload_bytes_at_record"] == 0
    assert sum(event["op"] == "release" for event in lifetime["events"]) == 9


def test_direct_decoded_feedback_remains_live_until_caller_releases_it():
    observer = WireBufferObserver()
    decoded = decode_feedback(encode_feedback(16, np.arange(10, dtype=np.uint8)), buffer_observer=observer)
    assert observer.record(mode="TEST", input_feature_sha256="e" * 64)["decoded_lifetimes"]["live_payload_bytes_at_record"] == 10
    del decoded
    gc.collect()
    assert observer.record(mode="TEST", input_feature_sha256="e" * 64)["decoded_lifetimes"]["live_payload_bytes_at_record"] == 0
