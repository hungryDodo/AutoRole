"""Source-free tests for the Grand St Bernard catalog-only successor."""
from __future__ import annotations

import io
import sys
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "data"))
import audit_sensorscope_deployment as deployment


class Response:
    def __init__(self, body, total): self.status, self.body, self.headers = 206, body, {"Content-Length": str(len(body))}; self.total = total
    def getcode(self): return self.status
    def read(self, count=-1): return self.body if count < 0 else self.body[:count]
    def __enter__(self): return self
    def __exit__(self, *_): return False


def fixture():
    nested = io.BytesIO()
    with zipfile.ZipFile(nested, "w") as z:
        z.writestr("station-1.txt", b"weather must remain closed")
        z.writestr("station-2.txt", b"weather must remain closed")
    outer = io.BytesIO()
    with zipfile.ZipFile(outer, "w") as z:
        z.writestr(deployment.NESTED_MEMBER, nested.getvalue(), compress_type=zipfile.ZIP_STORED)
    return outer.getvalue(), nested.getvalue()


def config():
    return {"schema": "autorole.sensorscope.stbernard-metadata.v1", "source": {"catalog": "ignored/result.json", "catalog_sha256": "x", "nested_member": deployment.NESTED_MEMBER, "expected_nested_bytes": deployment.NESTED_BYTES}, "access": {"action": "catalog_only", "weather_values_parsed": False, "station_members_decompressed": False}, "resources": {}}


def test_four_exact_ranges_and_no_weather_member_fetch(tmp_path, monkeypatch):
    blob, nested = fixture(); cfg = config(); cfg["source"]["expected_nested_bytes"] = len(nested)
    with zipfile.ZipFile(io.BytesIO(blob)) as z: info = z.getinfo(deployment.NESTED_MEMBER)
    entry = {"name": info.filename, "flags": info.flag_bits, "method": info.compress_type, "crc32": info.CRC, "compressed_size": info.compress_size, "uncompressed_size": info.file_size, "local_offset": info.header_offset}
    eocd = deployment.archive.parse_eocd(blob[-22:], len(blob)); nested_eocd = deployment.archive.parse_eocd(nested[-22:], len(nested))
    monkeypatch.setattr(deployment.archive, "establish_resources", lambda: None); monkeypatch.setattr(deployment.archive, "resource_gate", lambda: {"ok": True})
    # The cache is injected; it is validated by the production helper, separately tested there.
    monkeypatch.setattr(deployment, "ROOT", tmp_path)
    asked = []
    def opener(request, timeout):
        start, end = map(int, request.get_header("Range").split("=", 1)[1].split("-")); asked.append((start, end))
        r = Response(blob[start:end + 1], len(blob)); r.headers["Content-Range"] = f"bytes {start}-{end}/{len(blob)}"; return r
    out = tmp_path / "out"
    cache = {"report": {"requests": [{"label": "root_central", "range": f"bytes={eocd['offset']}-{eocd['offset'] + eocd['size'] - 1}"}]}}
    result = deployment.audit(out, cfg, {}, opener=opener, archive_size=len(blob), catalog_loader=lambda _: ([entry], [], 0, cache))
    assert result["complete"] and len(asked) == 4 and result["body_bytes"] <= deployment.archive.TOTAL_CAP
    assert all("weather" not in request["label"] for request in result["requests"])
    assert result["nested_catalog"] and nested_eocd["size"] == asked[-1][1] - asked[-1][0] + 1
    assert "crc32_verified" not in result and "nested_crc32_verified" not in result
    header_size = 30 + len(deployment.NESTED_MEMBER.encode())
    base = header_size
    assert asked == [(0, 29), (0, header_size - 1), (base + len(nested) - 22, base + len(nested) - 1),
                     (base + nested_eocd["offset"], base + nested_eocd["offset"] + nested_eocd["size"] - 1)]


def test_parent_fence_error_retains_first_response_and_never_overwrites(tmp_path, monkeypatch):
    blob, nested = fixture(); cfg = config(); cfg["source"]["expected_nested_bytes"] = len(blob)
    with zipfile.ZipFile(io.BytesIO(blob)) as z: info = z.getinfo(deployment.NESTED_MEMBER)
    entry = {"name": info.filename, "flags": 0, "method": 0, "crc32": info.CRC, "compressed_size": info.compress_size, "uncompressed_size": info.file_size, "local_offset": info.header_offset}
    monkeypatch.setattr(deployment.archive, "establish_resources", lambda: None); monkeypatch.setattr(deployment.archive, "resource_gate", lambda: {})
    monkeypatch.setattr(deployment, "ROOT", tmp_path)
    def opener(request, timeout):
        start, end = map(int, request.get_header("Range").split("=", 1)[1].split("-")); r = Response(blob[start:end + 1], len(blob)); r.headers["Content-Range"] = f"bytes {start}-{end}/{len(blob)}"; return r
    bad = {**entry, "compressed_size": len(blob), "uncompressed_size": len(blob)}
    cache = {"report": {"requests": [{"label": "root_central", "range": "bytes=1-2"}]}}
    out = tmp_path / "out"; report = deployment.audit(out, cfg, {}, opener=opener, archive_size=len(blob), catalog_loader=lambda _: ([bad], [], 0, cache))
    assert not report["complete"] and (out / "01_outer_local_fixed.bin").exists()
    with pytest.raises(ValueError, match="already exists"): deployment.audit(out, cfg, {}, catalog_loader=lambda _: ([], [], 0, {}))


def test_wrong_retained_source_makes_no_request_and_late_finish_fails_closed(tmp_path, monkeypatch):
    cfg = config()
    monkeypatch.setattr(deployment.archive, "establish_resources", lambda: None); monkeypatch.setattr(deployment.archive, "resource_gate", lambda: {})
    opened = []
    def opener(*_): opened.append(True); raise AssertionError("network must remain closed")
    out = tmp_path / "wrong-source"
    report = deployment.audit(out, cfg, {}, opener=opener, catalog_loader=lambda _: (_ for _ in ()).throw(ValueError("source hash")))
    assert not report["complete"] and not opened and report["requests"] == []
    late = tmp_path / "late"; late.mkdir()
    monkeypatch.setattr(deployment.time, "monotonic", lambda: 26)
    result = deployment.finish(late, {"complete": True}, 0)
    assert not result["complete"] and "StageBudgetExceeded" in result["terminal_error"]


def test_relative_config_path_is_normalized_in_provenance(monkeypatch):
    config_path = deployment.ROOT / "configs/tasks/sensorscope_stbernard_metadata.yaml"
    monkeypatch.setattr(deployment, "repository_state", lambda _: ("head", ""))
    monkeypatch.setattr(deployment, "committed_bytes", lambda path, _root, _head: path.read_bytes())
    _, provenance = deployment.load_boundary(Path("configs/tasks/sensorscope_stbernard_metadata.yaml"))
    assert provenance["config"] == "configs/tasks/sensorscope_stbernard_metadata.yaml"


def test_definition_action_requests_only_its_local_header_and_deflate_payload(tmp_path, monkeypatch):
    nested = io.BytesIO()
    with zipfile.ZipFile(nested, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(deployment.DEFINITION, b"definition only\n" * 23 + b"x" * 13)
        z.writestr("stbernard-meteo-1.txt", b"weather remains closed")
    root = io.BytesIO()
    with zipfile.ZipFile(root, "w") as z: z.writestr(deployment.NESTED_MEMBER, nested.getvalue(), compress_type=zipfile.ZIP_STORED)
    blob, inner = root.getvalue(), nested.getvalue()
    with zipfile.ZipFile(io.BytesIO(inner)) as z: definition = z.getinfo(deployment.DEFINITION)
    eocd = deployment.archive.parse_eocd(inner[-22:], len(inner)); entries = deployment.archive.parse_central(inner[eocd["offset"]:eocd["offset"] + eocd["size"]], eocd)
    with zipfile.ZipFile(io.BytesIO(blob)) as z: outer = z.getinfo(deployment.NESTED_MEMBER)
    base = outer.header_offset + 30 + len(outer.filename.encode())
    monkeypatch.setattr(deployment.archive, "establish_resources", lambda: None); monkeypatch.setattr(deployment.archive, "resource_gate", lambda: {})
    monkeypatch.setattr(deployment, "cached_definition_catalog", lambda *_: (entries, base, eocd, {}))
    asked = []
    def opener(request, timeout):
        start, end = map(int, request.get_header("Range").split("=", 1)[1].split("-")); asked.append((start, end))
        r = Response(blob[start:end + 1], len(blob)); r.headers["Content-Range"] = f"bytes {start}-{end}/{len(blob)}"; return r
    cfg = {"schema": "autorole.sensorscope.stbernard-definition.v1", "selection": {"member": deployment.DEFINITION, "expected_bytes": 335, "compressed_bytes": 240, "crc32": 421050376}, "catalog_snapshot": {}}
    # Keep this fixture structural: the selected central entry governs exact sizes and CRC.
    cfg["selection"].update(expected_bytes=definition.file_size, compressed_bytes=definition.compress_size, crc32=definition.CRC)
    monkeypatch.setattr(deployment, "DEFINITION_BYTES", definition.file_size); monkeypatch.setattr(deployment, "DEFINITION_COMPRESSED", definition.compress_size); monkeypatch.setattr(deployment, "DEFINITION_CRC32", definition.CRC)
    result = deployment.definition_audit(tmp_path / "definition", cfg, {}, opener=opener, archive_size=len(blob))
    assert result["complete"] and len(asked) == 3 and (tmp_path / "definition/definition.decoded").is_file()
    assert all("station" not in item["label"] and "weather" not in item["label"] for item in result["requests"])
    payload_start = base + definition.header_offset + 30 + len(definition.filename.encode())
    def corrupt(request, timeout):
        start, end = map(int, request.get_header("Range").split("=", 1)[1].split("-")); body = blob[start:end + 1]
        if start == payload_start: body = b"\xff" * len(body)
        r = Response(body, len(blob)); r.headers["Content-Range"] = f"bytes {start}-{end}/{len(blob)}"; return r
    failed = deployment.definition_audit(tmp_path / "corrupt", cfg, {}, opener=corrupt, archive_size=len(blob))
    assert not failed["complete"] and (tmp_path / "corrupt/03_definition_payload.bin").is_file()
    assert not (tmp_path / "corrupt/definition.decoded").exists()
