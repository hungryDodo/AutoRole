"""Source-free ZIP and privacy-boundary checks for the station clock runner."""
import gzip
import io
import json
from pathlib import Path
import struct
import sys
import zipfile

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/data"))
import check_sensorscope_clock as run


class Response:
    def __init__(self, blob, start, end):
        self.status = 206
        self.body = blob[start:end + 1]
        self.headers = {"content-range": f"bytes {start}-{end}/{len(blob)}", "content-length": str(len(self.body))}
    def getcode(self): return self.status
    def read(self, n): return self.body[:n]
    def __enter__(self): return self
    def __exit__(self, *unused): pass


def fixture(raw, compression=zipfile.ZIP_STORED):
    nested = io.BytesIO()
    with zipfile.ZipFile(nested, "w") as z:
        z.writestr("plaine_morte-meteo-2.txt", raw, compress_type=compression)
        z.writestr("another_station_do_not_fetch.txt", b"unselected", compress_type=zipfile.ZIP_STORED)
    root = io.BytesIO()
    with zipfile.ZipFile(root, "w") as z:
        z.writestr(run.archive.NESTED_CATALOG, nested.getvalue(), compress_type=zipfile.ZIP_STORED)
    blob, inner = root.getvalue(), nested.getvalue()
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        info = z.getinfo(run.archive.NESTED_CATALOG)
        base = info.header_offset + 30 + len(info.filename.encode())
    with zipfile.ZipFile(io.BytesIO(inner)) as z:
        entries = [{"name": x.filename, "flags": x.flag_bits, "method": x.compress_type,
                    "crc32": x.CRC, "compressed_size": x.compress_size,
                    "uncompressed_size": x.file_size, "local_offset": x.header_offset} for x in z.infolist()]
    cd_offset = struct.unpack_from("<I", inner, len(inner) - 6)[0]
    cfg = yaml.safe_load((ROOT / "configs/tasks/sensorscope_plaine_morte_clock_boundary.yaml").read_text())
    asked = []
    def opener(req, timeout):
        start, end = map(int, req.get_header("Range").split("=")[1].split("-"))
        asked.append((start, end))
        next_member = base + entries[1]["local_offset"]
        assert base <= start <= end < next_member, "crossed into another station member"
        return Response(blob, start, end)
    loader = lambda unused: ([], entries, base, {"nested_eocd": {"offset": cd_offset}})
    return blob, cfg, opener, loader, asked


def source_lines(n):
    return b"2 2007 3 12 0 0 0 1173657600 0 a b c d e f g h i\n" * n


def no_resources(monkeypatch):
    monkeypatch.setattr(run.archive, "establish_resources", lambda: None)
    monkeypatch.setattr(run.archive, "resource_gate", lambda: {"fixture": True})


def test_prefix_is_reused_and_large_payload_is_exactly_bounded(tmp_path, monkeypatch):
    no_resources(monkeypatch)
    raw = source_lines(3600)  # stored payload spans more than one 128 KiB continuation.
    blob, cfg, opener, loader, asked = fixture(raw)
    out = tmp_path / "station"
    r = run.station_audit(2, out, cfg, {}, opener=opener, catalog_loader=loader, archive_size=len(blob))
    assert r["complete"] and r["all_metadata_rows_valid"]
    assert r["body_bytes"] == r["selected_member"]["compressed_size"] + 30 + len("plaine_morte-meteo-2.txt")
    assert len(asked) == 3 and all(b - a + 1 <= 131072 for a, b in asked)
    assert all(asked[i][1] + 1 == asked[i + 1][0] for i in range(len(asked) - 1))
    rows = json.loads(gzip.decompress((out / "clock_rows.json.gz").read_bytes()))
    assert len(rows) == 3600 and all(set(x) == set(rows[0]) for x in rows)


def test_crc_failure_retains_received_bytes_without_parsing(tmp_path, monkeypatch):
    no_resources(monkeypatch)
    blob, cfg, opener, loader, _ = fixture(source_lines(2))
    def corrupt(req, timeout):
        response = opener(req, timeout)
        response.body = response.body[:-1] + bytes([response.body[-1] ^ 1])
        return response
    monkeypatch.setattr(run, "audit_clock_bytes", lambda *_: pytest.fail("parser called before CRC"))
    out = tmp_path / "badcrc"
    r = run.station_audit(2, out, cfg, {}, opener=corrupt, catalog_loader=loader, archive_size=len(blob))
    assert not r["complete"] and "CRC" in r["terminal_error"]
    assert (out / "01_member_prefix.bin").is_file() and not (out / "clock_rows.json.gz").exists()


def test_nonselected_station_refused_before_network_or_output(tmp_path):
    _, cfg, opener, loader, asked = fixture(source_lines(1))
    out = tmp_path / "badstation"
    with pytest.raises(ValueError, match="outside"):
        run.station_audit(1, out, cfg, {}, opener=opener, catalog_loader=loader)
    assert not out.exists() and not asked


def test_existing_output_is_not_overwritten(tmp_path):
    blob, cfg, opener, loader, asked = fixture(source_lines(1))
    out = tmp_path / "exists"; out.mkdir(); (out / "human").write_text("keep")
    with pytest.raises(FileExistsError):
        run.station_audit(2, out, cfg, {}, opener=opener, catalog_loader=loader, archive_size=len(blob))
    assert (out / "human").read_text() == "keep" and not asked


def test_deflated_member_is_verified_before_clock_output(tmp_path, monkeypatch):
    no_resources(monkeypatch)
    blob, cfg, opener, loader, asked = fixture(source_lines(3), zipfile.ZIP_DEFLATED)
    out = tmp_path / "deflated"
    r = run.station_audit(2, out, cfg, {}, opener=opener, catalog_loader=loader, archive_size=len(blob))
    assert r["complete"] and r["clock_summary"]["valid_row_count"] == 3 and len(asked) == 1
    assert (out / "member.decompressed.bin").read_bytes() == source_lines(3)


def test_decompression_size_rejected_before_any_request(tmp_path, monkeypatch):
    no_resources(monkeypatch)
    blob, cfg, opener, loader, asked = fixture(b"x" * (run.MAX_UNCOMPRESSED + 1), zipfile.ZIP_DEFLATED)
    r = run.station_audit(2, tmp_path / "oversize", cfg, {}, opener=opener, catalog_loader=loader, archive_size=len(blob))
    assert not r["complete"] and not asked


def test_late_stage_cannot_be_reported_complete(tmp_path, monkeypatch):
    monkeypatch.setattr(run.time, "monotonic", lambda: 26.0)
    r = run.finish(tmp_path, {"complete": True}, 0.0)
    assert not r["complete"] and "StageBudgetExceeded" in r["terminal_error"]


def test_aggregate_checks_all_station_identities_and_information_flags(tmp_path, monkeypatch):
    no_resources(monkeypatch)
    provenance = {"commit": "fixture", "config_sha256": "fixture", "module_sha256": {"fixture": "hash"}}
    inputs = []
    for station in run.STATIONS:
        d = tmp_path / str(station); d.mkdir()
        rows = [{"station_id": station, "epoch_seconds": "1.0"}]
        blob = gzip.compress(json.dumps(rows).encode(), mtime=0)
        (d / "clock_rows.json.gz").write_bytes(blob)
        report = {"schema": "autorole.sensorscope_clock_station.v1", "complete": True,
                  "station_id": station, "provenance": provenance, "parsed_columns_1based": list(range(1, 10)),
                  "weather_values_parsed": False, "weather_field_text_decoded": False,
                  "station_member_decompressed": True, "all_metadata_rows_valid": True,
                  "clock_summary": {"valid_row_count": 1, "epoch_minus_calendar_interpreted_as_utc_offsets": ["0"]},
                  "artifacts": [{"path": str(d / "clock_rows.json.gz"), "sha256": run.sha(blob)}]}
        p = d / "result.json"; p.write_text(json.dumps(report)); inputs.append(p)
    result = run.aggregate(inputs, tmp_path / "aggregate", provenance)
    assert result["complete"] and result["exact_epoch_intersection_count"] == 1
    tampered = json.loads(inputs[0].read_text()); tampered["weather_values_parsed"] = True
    inputs[0].write_text(json.dumps(tampered))
    with pytest.raises(ValueError, match="information boundary"):
        run.aggregate(inputs, tmp_path / "badaggregate", provenance)
    assert not (tmp_path / "badaggregate").exists()
