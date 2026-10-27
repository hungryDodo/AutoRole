import struct

import numpy as np
import pytest

from autorole.data.timeline_wire import decode_packets, encode_decode


def _classify(features):
    value = np.column_stack((features[:, 0], 1 - features[:, 0], np.full(len(features), .25)))
    value = np.abs(value); return value / value.sum(axis=1, keepdims=True)


def test_posterior_header_and_little_endian_float_payload():
    raw = np.full((1, 3, 1), .2)
    packets, decoded, facts = encode_decode(raw, _classify, "posterior_f32")
    assert packets.shape == (1, 3, 15) and packets[0, 2, :3].tobytes() == struct.pack("<BH", 2, 0)
    assert packets[0, 0, 3:7].tobytes() == struct.pack("<f", _classify(raw.reshape(-1, 1))[0, 0])
    assert decoded.dtype == np.float64 and facts["payload_bytes_per_report"] == 15


def test_sender_float32_bytes_are_not_renormalized_before_wire():
    native = np.array([[.1, .2, .7]], dtype=np.float32)
    packets, _, _ = encode_decode(np.zeros((1, 3, 1)), lambda features: np.repeat(native, len(features), axis=0), "posterior_f32")
    assert packets[0, 0, 3:].tobytes() == native.astype("<f4").tobytes()


def test_raw_feature_float32_rounding_reaches_classifier():
    seen = []
    def classify(features): seen.append(features.copy()); return _classify(features)
    raw = np.array([[[.100000001], [.2], [.3]]], dtype=np.float64)
    packets, _, facts = encode_decode(raw, classify, "rawfeature_f32")
    assert packets.shape[-1] == 7 and seen[0][0, 0] == np.float64(np.float32(raw[0, 0, 0]))
    assert facts["max_abs_rawfeature_serialization_error"] > 0


@pytest.mark.parametrize(("dimension", "length"), [(2, 11), (32, 131)])
def test_raw_payload_length_matches_feature_dimension(dimension, length):
    packets, _, facts = encode_decode(np.full((1, 3, dimension), .2), _classify, "rawfeature_f32")
    assert packets.shape == (1, 3, length) and facts["payload_bytes_per_report"] == length


def test_hard_class_and_corruption_rejection():
    packets, decoded, facts = encode_decode(np.full((2, 3, 1), .9), _classify, "hard_class")
    assert packets.shape[-1] == 4 and np.all(decoded.sum(axis=2) == 1) and facts["payload_bytes_per_report"] == 4
    bad = packets.copy(); bad[0, 1, 0] = 2
    with pytest.raises(ValueError, match="header"): decode_packets(bad, "hard_class", 1)
    malformed = np.zeros((1, 3, 15), dtype=np.uint8); malformed[:, :, :3] = packets[:1, :, :3]
    malformed[0, 0, 3:7] = np.frombuffer(struct.pack("<f", float("nan")), dtype=np.uint8)
    with pytest.raises(ValueError): decode_packets(malformed, "posterior_f32", 1)


def test_raw_nan_is_rejected_before_callback_and_float32_overflow_rejects():
    packets = np.zeros((1, 3, 7), dtype=np.uint8)
    for node in range(3): packets[0, node, :3] = np.frombuffer(struct.pack("<BH", node, 0), dtype=np.uint8)
    packets[0, 0, 3:] = np.frombuffer(struct.pack("<f", float("nan")), dtype=np.uint8)
    with pytest.raises(ValueError, match="finite"):
        decode_packets(packets, "rawfeature_f32", 1, classify=lambda value: pytest.fail("callback used"))
    with pytest.raises(ValueError, match="overflow"):
        encode_decode(np.full((1, 3, 1), np.finfo(np.float64).max), _classify, "rawfeature_f32")
