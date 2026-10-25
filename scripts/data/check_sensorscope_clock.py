#!/usr/bin/env python3
"""First-nine-column clock audit; invoke with the recorded external timeout 25s."""
from __future__ import annotations

import argparse
from decimal import Decimal
import gzip
import hashlib
import json
from pathlib import Path
import resource
import struct
import subprocess
import sys
import time
import urllib.request
import zlib

import yaml
import audit_sensorscope_metadata as archive

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from autorole.data.sensorscope_clock import audit_clock_bytes
from autorole.utils.provenance import committed_bytes, file_evidence, repository_state

STATIONS = (2, 6, 20, 38, 58, 74, 78, 83, 90, 91, 101, 102, 110)
MAX_UNCOMPRESSED = 1 << 20
SOURCES = ("scripts/data/check_sensorscope_clock.py", "scripts/data/audit_sensorscope_metadata.py",
           "src/autorole/data/sensorscope_clock.py", "src/autorole/utils/provenance.py")


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def output_guard(output: Path) -> Path:
    output = output.absolute()
    if output.exists() or output.is_symlink() or not output.resolve().is_relative_to(ROOT / "outputs"):
        raise ValueError("output must be new and inside repository outputs")
    if any(p.is_symlink() for p in (output, *output.parents)) or subprocess.run(
        ["git", "check-ignore", "--quiet", str(output)], cwd=ROOT
    ).returncode:
        raise ValueError("output is not safely ignored")
    return output


def load_boundary(path: Path) -> tuple[dict, dict]:
    head, dirty = repository_state(ROOT)
    raw = committed_bytes(path, ROOT, head)
    modules = {p: sha(committed_bytes(ROOT / p, ROOT, head)) for p in SOURCES}
    cfg = yaml.safe_load(raw)
    if cfg["schema"] != "autorole.sensorscope_plaine_morte_clock_boundary.v1":
        raise ValueError("clock boundary schema")
    access, limits = cfg["access"], cfg["resources"]
    if cfg["source"]["station_ids"] != list(STATIONS) or access["allowed_parsed_columns_1based"] != list(range(1, 10)):
        raise ValueError("station or column boundary drift")
    if access["weather_values_parsed"] or access["weather_field_text_decoded"] or cfg["future_weather_boundary"]["current_authorization"] != "none":
        raise ValueError("weather access is forbidden")
    required = {"maximum_fragment_bytes": 131072, "maximum_total_body_bytes_per_stage": 262144,
                "maximum_station_uncompressed_bytes": MAX_UNCOMPRESSED, "stage_seconds": 25,
                "virtual_memory_mib": 1024, "numeric_threads": 1, "nice": 19, "io": "idle",
                "minimum_memavailable_gib": 3, "maximum_memory_psi_avg10_percent": .1,
                "maximum_output_bytes_per_stage": 8388608}
    if limits != required or cfg["clock_audit"]["local_header_prefix_bytes"] != 1024:
        raise ValueError("clock resource boundary drift")
    api = (ROOT / cfg["source"]["api_snapshot"]).read_bytes()
    if len(api) != 3750 or sha(api) != cfg["source"]["api_sha256"] or sha(api) != archive.API_SHA256:
        raise ValueError("retained API identity")
    metadata = json.loads(api)
    if metadata["metadata"]["license"]["id"] != "cc-by-4.0" or metadata["metadata"]["access_right"] != "open":
        raise ValueError("source rights metadata")
    return cfg, {"commit": head, "git_status": dirty.splitlines(), "argv": sys.argv,
                 "config": str(path.resolve().relative_to(ROOT)), "config_sha256": sha(raw),
                 "module_sha256": modules, "api_sha256": sha(api),
                 "runtime": {"python": sys.version, "executable": sys.executable,
                             "zlib": zlib.ZLIB_RUNTIME_VERSION, "pyyaml": yaml.__version__}}


def finish(output: Path, report: dict, started: float) -> dict:
    report["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report["artifacts"] = [file_evidence(p, purpose="retained_clock_audit") for p in sorted(output.iterdir()) if p.is_file()]
    report["elapsed_seconds"] = time.monotonic() - started
    report["external_process_timeout_seconds"] = 25
    if report["elapsed_seconds"] > 25:
        report["complete"] = False
        report["terminal_error"] = "StageBudgetExceeded: source/parse/serialization stage exceeded 25 seconds"
    data = (json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    if len(data) + sum(p.stat().st_size for p in output.iterdir() if p.is_file()) > 8 << 20:
        raise RuntimeError("station output cap")
    archive.exclusive(output / "result.json", data)
    return report


def station_audit(station_id: int, output: Path, cfg: dict, provenance: dict, *,
                  opener=urllib.request.urlopen, catalog_loader=archive.cached_catalog,
                  archive_size=archive.ARCHIVE_BYTES) -> dict:
    if station_id not in STATIONS or station_id not in cfg["source"]["station_ids"]:
        raise ValueError("station is outside the selected boundary")
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic(); deadline = started + 25
    report = {"schema": "autorole.sensorscope_clock_station.v1", "complete": False,
              "station_id": station_id, "provenance": provenance, "requests": [], "body_bytes": 0,
              "parsed_columns_1based": list(range(1, 10)), "weather_values_parsed": False,
              "weather_field_text_decoded": False, "station_member_decompressed": False,
              "whole_archive_md5_verified": False, "scope": "clock metadata only; no weather, task, physical sync, role or energy result"}
    try:
        archive.establish_resources(); report["resources"] = archive.resource_gate()
        _, entries, base, cached = catalog_loader({"catalog_snapshot": {
            "path": cfg["source"]["catalog"], "sha256": cfg["source"]["catalog_sha256"]}})
        entry = archive.selected(entries, f"plaine_morte-meteo-{station_id}.txt")
        report["selected_member"] = entry
        if entry["method"] not in (0, 8) or entry["flags"] & (1 | 8) or not 0 < entry["uncompressed_size"] <= MAX_UNCOMPRESSED:
            raise ValueError("unsupported member encoding or decompression size")
        if not 0 < entry["compressed_size"] < archive.TOTAL_CAP:
            raise ValueError("compressed member cannot fit the stage")
        later = [x["local_offset"] for x in entries if x["local_offset"] > entry["local_offset"]]
        span_end = base + min([cached["nested_eocd"]["offset"], *later])
        start = base + entry["local_offset"]
        prefix_end = min(start + cfg["clock_audit"]["local_header_prefix_bytes"], span_end)
        if prefix_end - start < 30:
            raise ValueError("member local span is shorter than fixed header")
        prefix = archive.fetch(output, report, 1, "member_prefix", opener, start, prefix_end - 1, archive_size, deadline)
        nlen, xlen = struct.unpack_from("<2H", prefix, 26)
        header_size = 30 + nlen + xlen
        if header_size > len(prefix):
            raise ValueError("local header exceeds the frozen prefix")
        archive.local_identity(prefix[:header_size], entry)
        payload_start, payload_end = start + header_size, start + header_size + entry["compressed_size"]
        if payload_end > span_end or prefix_end > payload_end:
            raise ValueError("selected member overlaps a following member or directory")
        blocks = [prefix[header_size:]]; cursor = prefix_end; sequence = 2
        while cursor < payload_end:
            end = min(cursor + archive.FRAGMENT_CAP, payload_end)
            blocks.append(archive.fetch(output, report, sequence, f"member_payload_{sequence - 1:02d}", opener, cursor, end - 1, archive_size, deadline))
            cursor, sequence = end, sequence + 1
        packed = b"".join(blocks)
        if len(packed) != entry["compressed_size"]:
            raise ValueError("assembled member compressed size")
        archive.exclusive(output / "member.compressed.bin", packed)
        if entry["method"] == 0:
            raw = packed
        else:
            decoder = zlib.decompressobj(-zlib.MAX_WBITS)
            raw = decoder.decompress(packed, MAX_UNCOMPRESSED + 1)
            if decoder.unused_data or decoder.unconsumed_tail or not decoder.eof:
                raise ValueError("member deflate stream or size cap")
        if len(raw) != entry["uncompressed_size"] or len(raw) > MAX_UNCOMPRESSED or zlib.crc32(raw) & 0xffffffff != entry["crc32"]:
            raise ValueError("member uncompressed size or CRC")
        archive.exclusive(output / "member.decompressed.bin", raw)
        report["station_member_decompressed"] = True
        report["member_integrity"] = {"compressed_sha256": sha(packed), "uncompressed_sha256": sha(raw),
                                      "uncompressed_bytes": len(raw), "crc32": f"{entry['crc32']:08x}"}
        parsed = audit_clock_bytes(raw, station_id)
        rows = (json.dumps(parsed["rows"], separators=(",", ":"), allow_nan=False) + "\n").encode()
        archive.exclusive(output / "clock_rows.json.gz", gzip.compress(rows, mtime=0))
        report.update(clock_summary=parsed["summary"], invalid_rows=parsed["invalid_rows"], complete=True)
        report["all_metadata_rows_valid"] = parsed["summary"]["invalid_row_count"] == 0 and parsed["summary"]["valid_row_count"] > 0
    except Exception as error:
        report["terminal_error"] = f"{type(error).__name__}: {error}"
    return finish(output, report, started)


def aggregate(inputs: list[Path], output: Path, provenance: dict) -> dict:
    started = time.monotonic(); archive.establish_resources(); resources = archive.resource_gate()
    if len(inputs) != len(STATIONS):
        raise ValueError("aggregate requires exactly thirteen station reports")
    reports = [json.loads(p.read_text()) for p in inputs]
    if {r["station_id"] for r in reports} != set(STATIONS) or not all(r["complete"] for r in reports):
        raise ValueError("missing, repeated or incomplete station report")
    for r in reports:
        if r["schema"] != "autorole.sensorscope_clock_station.v1" or r["parsed_columns_1based"] != list(range(1, 10)) or r["weather_values_parsed"] or r["weather_field_text_decoded"] or not r["station_member_decompressed"]:
            raise ValueError("station report violates the clock-only information boundary")
        if any(r["provenance"][k] != provenance[k] for k in ("commit", "config_sha256", "module_sha256")):
            raise ValueError("station reports do not share the frozen aggregate code/config")
    epoch_sets, offsets = [], {}
    for p, r in zip(inputs, reports, strict=True):
        rows_path = p.parent / "clock_rows.json.gz"
        evidence = next(x for x in r["artifacts"] if Path(x["path"]).name == rows_path.name)
        if sha(rows_path.read_bytes()) != evidence["sha256"]:
            raise ValueError("retained clock row hash")
        rows = json.loads(gzip.decompress(rows_path.read_bytes()))
        if len(rows) != r["clock_summary"]["valid_row_count"] or any(x["station_id"] != r["station_id"] for x in rows):
            raise ValueError("clock row/report identity")
        epoch_sets.append({Decimal(x["epoch_seconds"]) for x in rows})
        offsets[str(r["station_id"])] = sorted(set(r["clock_summary"]["epoch_minus_calendar_interpreted_as_utc_offsets"]))
    report = {"schema": "autorole.sensorscope_clock_aggregate.v1", "complete": True, "provenance": provenance,
              "resources": resources, "station_ids": sorted(r["station_id"] for r in reports),
              "input_reports": [file_evidence(p, purpose="station_clock_report") for p in inputs],
              "station_summaries": {str(r["station_id"]): r["clock_summary"] for r in reports},
              "all_metadata_rows_valid": all(r["all_metadata_rows_valid"] for r in reports),
              "exact_epoch_intersection_count": len(set.intersection(*epoch_sets)),
              "exact_epoch_union_count": len(set.union(*epoch_sets)),
              "calendar_epoch_offset_values_by_station": offsets,
              "weather_values_parsed": False, "weather_field_text_decoded": False,
              "physical_synchronization_measured": False,
              "interpretation": "published-clock record diagnostics; not weather truth, instantaneous synchronization, or role performance"}
    output.mkdir(parents=True, exist_ok=False)
    return finish(output, report, started)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=ROOT / "configs/tasks/sensorscope_plaine_morte_clock_boundary.yaml")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--station", type=int)
    p.add_argument("--aggregate", nargs="+", type=Path)
    a = p.parse_args(); cfg, provenance = load_boundary(a.config); out = output_guard(a.output)
    if (a.station is None) == (a.aggregate is None):
        p.error("choose one station or aggregate reports")
    r = aggregate(a.aggregate, out, provenance) if a.aggregate is not None else station_audit(a.station, out, cfg, provenance)
    print(json.dumps({"complete": r["complete"], "station_id": r.get("station_id"),
                      "all_metadata_rows_valid": r.get("all_metadata_rows_valid"), "error": r.get("terminal_error")}))
    return 0 if r["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
