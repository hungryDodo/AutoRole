"""Synthetic, source-free checks for shared range and ZIP readers."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "data"))
import audit_sensorscope_metadata as audit


class Response:
    def __init__(self, status, headers, body):
        self.status, self.headers, self.body, self.reads = status, headers, body, 0
    def getcode(self): return self.status
    def read(self, count=-1):
        self.reads += 1
        return self.body if count < 0 else self.body[:count]
    def __enter__(self): return self
    def __exit__(self, *unused): return False


def test_lowercase_headers_and_status_guard_do_not_read_body():
    response = Response(206, {"content-range": "bytes 2-4/10", "content-length": "3"}, b"abc")
    info, body = audit.bounded_range(lambda *_a, **_k: response, "https://example.invalid/x", 2, 4, 10, 8)
    assert body == b"abc" and info["content_range"] == "bytes 2-4/10"
    no_length = Response(206, {"content-range": "bytes 2-4/10"}, b"abc")
    assert audit.bounded_range(lambda *_a, **_k: no_length, "https://example.invalid/x", 2, 4, 10, 8)[1] == b"abc"
    rejected = Response(200, {"content-range": "bytes 2-4/10", "content-length": "3"}, b"abc")
    with pytest.raises(audit.AuditError, match="before body"):
        audit.bounded_range(lambda *_a, **_k: rejected, "https://example.invalid/x", 2, 4, 10, 8)
    assert rejected.reads == 0
    bad_range = Response(206, {"content-range": "bytes 1-3/10", "content-length": "3"}, b"abc")
    with pytest.raises(audit.AuditError):
        audit.bounded_range(lambda *_a, **_k: bad_range, "https://example.invalid/x", 2, 4, 10, 8)
    assert bad_range.reads == 0


def test_cap_rejected_before_network():
    with pytest.raises(audit.AuditError, match="before network"):
        audit.bounded_range(lambda *_a, **_k: pytest.fail("network called"), "https://example.invalid/x", 0, 8, 9, 8)


def test_eocd_and_central_directory_reject_malformed_records():
    with pytest.raises(audit.AuditError): audit.parse_eocd(b"PK\x05\x06" + b"\0" * 18, 22)
    raw = bytearray(b"PK\x01\x02" + b"\0" * 42)
    raw[28:30] = (1).to_bytes(2, "little")
    with pytest.raises(audit.AuditError): audit.parse_central(raw, {"entries": 1, "size": len(raw), "offset": 0})

