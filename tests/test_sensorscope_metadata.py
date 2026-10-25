"""Synthetic, source-free checks for the bounded Sensorscope catalog audit."""
from __future__ import annotations

import io
import json
import sys
import zipfile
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


def fixture_zip() -> bytes:
    nested = io.BytesIO()
    with zipfile.ZipFile(nested, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("catalog.txt", b"columns only\n")
        z.writestr("plaine_morte-meteo-def.txt", b"definition\n" * 20)
        z.writestr("station_values.txt", b"must never be requested\n")
    root = io.BytesIO()
    with zipfile.ZipFile(root, "w") as z:
        z.writestr(audit.NESTED_CATALOG, nested.getvalue(), compress_type=zipfile.ZIP_STORED)
        z.writestr(audit.ROOT_COORDINATE, b"x y\n1 2\n", compress_type=zipfile.ZIP_DEFLATED)
        z.writestr("Sensorscope/weather_values.txt", b"never fetched")
    return root.getvalue()


def range_opener(blob: bytes, lowercase=True):
    def open_(request, timeout):
        spec = request.get_header("Range").split("=", 1)[1]
        start, end = (int(v) for v in spec.split("-"))
        body = blob[start:end + 1]
        headers = {"content-range" if lowercase else "Content-Range": f"bytes {start}-{end}/{len(blob)}",
                   "content-length" if lowercase else "Content-Length": str(len(body))}
        return Response(206, headers, body)
    return open_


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
    assert audit.allowed_metadata_member(audit.ROOT_COORDINATE)
    assert not audit.allowed_metadata_member("Sensorscope/README.txt")
    assert not audit.allowed_metadata_member("Sensorscope/station_values.txt")


def test_eocd_and_central_directory_reject_malformed_records():
    with pytest.raises(audit.AuditError): audit.parse_eocd(b"PK\x05\x06" + b"\0" * 18, 22)
    raw = bytearray(b"PK\x01\x02" + b"\0" * 42)
    raw[28:30] = (1).to_bytes(2, "little")
    with pytest.raises(audit.AuditError): audit.parse_central(raw, {"entries": 1, "size": len(raw), "offset": 0})


def test_catalog_only_reads_stored_nested_catalog_and_bounded_addresses(tmp_path, monkeypatch):
    blob = fixture_zip()
    monkeypatch.setattr(audit, "resource_gate", lambda: {"ok": True})
    monkeypatch.setattr(audit, "establish_resources", lambda: None)
    result = audit.audit("catalog", tmp_path / "catalog", len(blob), range_opener(blob))
    assert result["complete"]
    assert any(r["label"] == "nested_central" for r in result["requests"])
    assert all("weather_values" not in r["label"] for r in result["requests"])
    assert result["body_bytes"] <= audit.TOTAL_CAP
    # A central entry whose stored payload would cross its parent must fail before nested parsing.
    entry = {"name": "x", "flags": 0, "method": 0, "crc32": 0, "compressed_size": 9, "uncompressed_size": 9, "local_offset": 0}
    with pytest.raises(audit.AuditError): audit.local_identity(b"PK\x03\x04" + b"\0" * 26, entry)


def test_coordinate_full_decompression_crc_and_failure_artifact_retention(tmp_path, monkeypatch):
    blob = fixture_zip()
    monkeypatch.setattr(audit, "resource_gate", lambda: {"ok": True})
    monkeypatch.setattr(audit, "establish_resources", lambda: None)
    out = tmp_path / "coordinate"
    result = audit.audit("coordinate", out, len(blob), range_opener(blob))
    assert result["complete"] and result["metadata_member"]["crc32_verified"]
    assert (out / "05_coordinate_payload.bin").is_file()
    # A wrong Content-Range creates a retained result (and any earlier fragments), never an overwrite.
    def bad(request, timeout):
        response = range_opener(blob)(request, timeout)
        response.headers["content-range"] = "bytes 0-0/1"
        return response
    failed = tmp_path / "failure"
    report = audit.audit("catalog", failed, len(blob), bad)
    assert not report["complete"]
    assert json.loads((failed / "result.json").read_text())["terminal_error"]
    assert (failed / "01_root_eocd.http.json").is_file()


def test_partial_body_is_retained_before_failure(tmp_path, monkeypatch):
    blob = fixture_zip()
    monkeypatch.setattr(audit, "resource_gate", lambda: {"ok": True})
    monkeypatch.setattr(audit, "establish_resources", lambda: None)
    def partial(request, timeout):
        response = range_opener(blob)(request, timeout)
        response.body = response.body[:-1]
        response.headers.pop("content-length")
        return response
    out = tmp_path / "partial"
    result = audit.audit("catalog", out, len(blob), partial)
    assert not result["complete"]
    assert (out / "01_root_eocd.bin").read_bytes()


def test_committed_config_and_hash_pinned_raw_api_snapshot(monkeypatch):
    config = audit.ROOT / "configs/tasks/sensorscope_plaine_morte_metadata.yaml"
    api = audit.ROOT / "outputs/p1r_spatial/sensorscope_metadata_v1/api.json"
    def committed(path):
        if path == config:
            return config.read_bytes().replace(b"api_sha256: 905", b"api_sha256: bad")
        return path.read_bytes()
    monkeypatch.setattr(audit, "committed_bytes", committed)
    with pytest.raises(audit.AuditError, match="frozen config"):
        audit.bound_config(config)
    monkeypatch.setattr(audit, "committed_bytes", lambda path: path.read_bytes())
    original = Path.read_bytes
    monkeypatch.setattr(Path, "read_bytes", lambda path: b"{}" if path == api else original(path))
    with pytest.raises(audit.AuditError, match="API SHA"):
        audit.bound_config(config)


def test_raw_api_is_hash_pinned_without_git_blob(monkeypatch):
    config = audit.ROOT / "configs/tasks/sensorscope_plaine_morte_metadata.yaml"
    def committed(path):
        assert "outputs" not in path.parts, "raw source evidence must stay outside Git"
        return path.read_bytes()
    monkeypatch.setattr(audit, "committed_bytes", committed)
    cfg, _ = audit.bound_config(config)
    assert cfg["source"]["api_sha256"] == audit.API_SHA256


def test_coordinate_crc_failure_and_explicit_allowlist(tmp_path, monkeypatch):
    blob = fixture_zip()
    monkeypatch.setattr(audit, "resource_gate", lambda: {"ok": True})
    monkeypatch.setattr(audit, "establish_resources", lambda: None)
    def corrupted(request, timeout):
        response = range_opener(blob)(request, timeout)
        if request.get_header("Range").startswith("bytes="):
            # Alter only the selected compressed payload, after its local header is read.
            start = int(request.get_header("Range").split("=")[1].split("-")[0])
            with zipfile.ZipFile(io.BytesIO(blob)) as z:
                member = z.getinfo(audit.ROOT_COORDINATE)
                payload_start = member.header_offset + 30 + len(member.filename.encode())
            if start == payload_start:
                response.body = b"\xff" * len(response.body)
        return response
    result = audit.audit("coordinate", tmp_path / "badcrc", len(blob), corrupted)
    assert not result["complete"] and (tmp_path / "badcrc/05_coordinate_payload.bin").exists()
    assert not (tmp_path / "badcrc/coordinate.decoded").exists()
    assert not audit.allowed_metadata_member("Sensorscope/weather_values.txt")
    assert not audit.allowed_metadata_member("README.txt")


def test_prose_uses_verified_cached_catalog_and_only_three_member_ranges(tmp_path, monkeypatch):
    blob = fixture_zip()
    monkeypatch.setattr(audit, "resource_gate", lambda: {"ok": True})
    monkeypatch.setattr(audit, "establish_resources", lambda: None)
    cache = tmp_path / "catalog"
    catalog = audit.audit("catalog", cache, len(blob), range_opener(blob))
    monkeypatch.setattr(audit, "CATALOG_COMMIT", catalog["commit"])
    monkeypatch.setattr(audit, "CATALOG_CODE_SHA256", catalog["code_sha256"])
    monkeypatch.setattr(audit, "CATALOG_CONFIG_SHA256", catalog["config_sha256"])
    monkeypatch.setattr(audit, "ARCHIVE_BYTES", len(blob))
    nested = next(row for row in catalog["nested_catalog"] if row["name"] == "plaine_morte-meteo-def.txt")
    cfg = {"schema": "autorole.sensorscope_metadata.v3", "catalog_snapshot": {"path": str(cache.relative_to(audit.ROOT)) if cache.is_relative_to(audit.ROOT) else str(cache),
           "sha256": audit.sha256((cache / "result.json").read_bytes())}, "selection": {"nested_metadata_members": [{"name": nested["name"],
           "expected_bytes": nested["uncompressed_size"], "compressed_bytes": nested["compressed_size"], "crc32": nested["crc32"]}]}}
    # The helper resolves repository-relative paths in production; tests intentionally use a temp absolute path.
    monkeypatch.setattr(audit, "ROOT", tmp_path)
    cfg["catalog_snapshot"]["path"] = "catalog/result.json"
    asked = []
    def tracked(request, timeout):
        asked.append(request.get_header("Range"))
        return range_opener(blob)(request, timeout)
    out = tmp_path / "prose"
    result = audit.audit("prose", out, len(blob), tracked, config={**cfg})
    assert result["complete"] and len(asked) == 3 and (out / "prose.decoded").is_file()
    assert all("station_values" not in str(item) for item in result["requests"])
    # Tampered cache terminates before the opener is invoked.
    (cache / "01_root_eocd.bin").write_bytes(b"bad")
    failed = audit.audit("prose", tmp_path / "prose-tampered", len(blob), tracked, config=cfg)
    assert not failed["complete"] and len(asked) == 3

