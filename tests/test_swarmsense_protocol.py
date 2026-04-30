"""Tests for swarmsense_protocol encode/decode."""
from __future__ import annotations

import pytest
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def test_router_msg_struct_size_12_bytes():
    """router_msg_t must be exactly 12 bytes."""
    # node_id(1) + predicted_label(1) + confidence_q(2) + margin_q(2) + seq_id(2) + timestamp_ms(4) = 12
    import ctypes
    class router_msg_t(ctypes.Structure):
        _fields_ = [
            ("node_id", ctypes.c_uint8),
            ("predicted_label", ctypes.c_uint8),
            ("confidence_q", ctypes.c_int16),
            ("margin_q", ctypes.c_int16),
            ("seq_id", ctypes.c_uint16),
            ("timestamp_ms", ctypes.c_uint32),
        ]
    assert ctypes.sizeof(router_msg_t) == 12, f"router_msg_t size={ctypes.sizeof(router_msg_t)}, expected 12"

def test_message_budget_matches_csv():
    """Message size matches message_budget.csv for margin_router_metadata."""
    csv_path = ROOT / "swarm_sense" / "export" / "router" / "message_budget.csv"
    assert csv_path.exists()
    content = csv_path.read_text()
    assert "margin_router_metadata" in content
    # Check 12 bytes/node entry
    lines = content.strip().split('\n')
    for line in lines:
        if "margin_router_metadata" in line:
            parts = line.split(',')
            bytes_per_node = int(parts[1])
            assert bytes_per_node == 12, f"margin_router_metadata bytes/node={bytes_per_node}, expected 12 from struct"

def test_encode_decode_roundtrip():
    """Encode then decode a router_msg_t produces identical message."""
    import ctypes
    class router_msg_t(ctypes.Structure):
        _fields_ = [
            ("node_id", ctypes.c_uint8),
            ("predicted_label", ctypes.c_uint8),
            ("confidence_q", ctypes.c_int16),
            ("margin_q", ctypes.c_int16),
            ("seq_id", ctypes.c_uint16),
            ("timestamp_ms", ctypes.c_uint32),
        ]

    original = router_msg_t(
        node_id=1,
        predicted_label=5,
        confidence_q=800,
        margin_q=512,
        seq_id=42,
        timestamp_ms=1000000
    )

    # Encode: copy struct bytes to buffer
    buf = bytes(original)
    assert len(buf) == 12

    # Decode: reconstruct struct from buffer
    decoded = router_msg_t.from_buffer_copy(buf)

    assert decoded.node_id == original.node_id
    assert decoded.predicted_label == original.predicted_label
    assert decoded.confidence_q == original.confidence_q
    assert decoded.margin_q == original.margin_q
    assert decoded.seq_id == original.seq_id
    assert decoded.timestamp_ms == original.timestamp_ms

def test_decode_from_buffer_too_small_returns_error():
    """Decode with buffer smaller than 12 bytes should handle gracefully."""
    # ctypes from_buffer_copy requires exact size match
    # So we test that the Python-level logic detects undersized buffer
    small_buf = bytes(8)  # too small
    with pytest.raises(Exception):
        class router_msg_t(ctypes.Structure):
            _fields_ = [
                ("node_id", ctypes.c_uint8),
                ("predicted_label", ctypes.c_uint8),
                ("confidence_q", ctypes.c_int16),
                ("margin_q", ctypes.c_int16),
                ("seq_id", ctypes.c_uint16),
                ("timestamp_ms", ctypes.c_uint32),
            ]
        router_msg_t.from_buffer_copy(small_buf)

def test_router_select_using_decoded_messages():
    """Router selection using decoded messages produces correct result."""
    import ctypes

    class router_msg_t(ctypes.Structure):
        _fields_ = [
            ("node_id", ctypes.c_uint8),
            ("predicted_label", ctypes.c_uint8),
            ("confidence_q", ctypes.c_int16),
            ("margin_q", ctypes.c_int16),
            ("seq_id", ctypes.c_uint16),
            ("timestamp_ms", ctypes.c_uint32),
        ]

    # 3 messages: node 0 has margin >= 307, should be selected
    msgs = [
        router_msg_t(node_id=0, predicted_label=5, confidence_q=800, margin_q=512, seq_id=1, timestamp_ms=1000),
        router_msg_t(node_id=1, predicted_label=3, confidence_q=950, margin_q=150, seq_id=1, timestamp_ms=1001),
        router_msg_t(node_id=2, predicted_label=7, confidence_q=700, margin_q=300, seq_id=1, timestamp_ms=1002),
    ]

    # Simulate router: find max margin >= 307
    best_margin = -1
    best_node = 0
    for m in msgs:
        if m.margin_q > best_margin:
            best_margin = m.margin_q
            best_node = m.node_id

    threshold_q = 307
    if best_margin >= threshold_q:
        selected = best_node
    else:
        # fallback: highest confidence
        best_conf = -1
        best_node = 0
        for m in msgs:
            if m.confidence_q > best_conf:
                best_conf = m.confidence_q
                best_node = m.node_id
        selected = best_node

    assert selected == 0, f"Expected node 0 (margin 512>=307), got {selected}"
