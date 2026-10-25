#!/usr/bin/env python3
"""Bounded resumable station retrieval; decode only St Bernard clock columns 1–8."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import resource
import struct
import sys
import time
import urllib.request
import zlib

import yaml
import audit_sensorscope_metadata as archive
import audit_sensorscope_deployment as deployment

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from autorole.data.sensorscope_clock import audit_clock_bytes
from autorole.utils.provenance import committed_bytes, file_evidence, repository_state

IDS = (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 17, 18, 19, 20, 25, 28, 29, 31, 32)
CACHE = "outputs/p1r_spatial/sensorscope_stbernard_clock_v1"
COHORT_CONFIG = "configs/tasks/sensorscope_stbernard_cohort.yaml"
COHORT_SHA = "3440825605847be1a829bb291e01f07d61fe9ecf514ea22eab5bd03d7318651b"
SOURCES = ("scripts/data/check_stbernard_clock.py", "scripts/data/audit_sensorscope_metadata.py",
           "scripts/data/audit_sensorscope_deployment.py", "src/autorole/data/sensorscope_clock.py",
           "src/autorole/data/sensorscope_cohort.py", "src/autorole/utils/provenance.py")
FRAG, PREFIX, CAP, RAW_CAP = 131072, 1024, 262144, 4 << 20
DEFINITION = {
    "path": "outputs/p1r_spatial/sensorscope_stbernard_metadata_v1/definition/result.json",
    "sha256": "d8f7db678a8cf65452d24be4ab3e639fbbfe2c99b423e12a6fdfb886020ad245",
    "decoded_path": "outputs/p1r_spatial/sensorscope_stbernard_metadata_v1/definition/definition.decoded",
    "decoded_sha256": "43e0439706a6f11f670266b40c4a7badc42b134e911e1dc10e63c75917aafdfc",
}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def load(path):
    head, dirty = repository_state(ROOT)
    raw = committed_bytes(path, ROOT, head)
    cfg = yaml.safe_load(raw)
    keys = {"schema", "status", "source", "catalog_snapshot", "definition_snapshot", "selection", "access", "resources", "cache_root", "invariants"}
    if not isinstance(cfg, dict) or set(cfg) != keys or cfg["schema"] != "autorole.sensorscope.stbernard-clock-boundary.v1" or cfg["status"] != "exploratory_clock_only_collector":
        raise ValueError("strict clock boundary schema")
    expected_access = {"action": "clock_only", "allowed_parsed_columns_1based": list(range(1, 9)),
        "weather_columns_1based": list(range(9, 18)), "weather_values_parsed": False, "weather_field_text_decoded": False,
        "station_member_decompression": "allowed_only_after_full_member_size_and_CRC_for_first8clock_fields",
        "station_local_headers_and_payloads": "selected23_only_for_clock_CRC", "other_deployment_payloads": "closed",
        "monitor_and_location_archives": "closed", "model_fitting": "forbidden"}
    limits = {"maximum_fragment_bytes": FRAG, "maximum_total_body_bytes_per_stage": CAP,
        "maximum_station_uncompressed_bytes": RAW_CAP, "maximum_station_compressed_bytes": 1048576,
        "local_header_prefix_bytes": PREFIX, "maximum_requests_per_batch": 2, "stage_seconds": 25,
        "virtual_memory_mib": 1024, "numeric_threads": 1, "nice": 19, "io": "idle", "minimum_memavailable_gib": 3,
        "maximum_memory_psi_avg10_percent": .1, "maximum_output_bytes_per_stage": 8388608}
    if cfg["selection"] != {"station_ids": list(IDS)} or cfg["access"] != expected_access or cfg["resources"] != limits or cfg["cache_root"] != CACHE:
        raise ValueError("clock information/resource boundary")
    old = yaml.safe_load(committed_bytes(ROOT / "configs/tasks/sensorscope_stbernard_definition.yaml", ROOT, head))
    if cfg["source"] != old["source"] or cfg["catalog_snapshot"] != old["catalog_snapshot"] or cfg["definition_snapshot"] != DEFINITION:
        raise ValueError("source/definition boundary")
    for key, digest in (("path", "sha256"), ("decoded_path", "decoded_sha256")):
        if sha((ROOT / DEFINITION[key]).read_bytes()) != DEFINITION[digest]:
            raise ValueError("retained definition identity")
    if sha(committed_bytes(ROOT / COHORT_CONFIG, ROOT, head)) != COHORT_SHA or f"cohort_selection_config_sha256={COHORT_SHA}" not in cfg["invariants"]:
        raise ValueError("prospective cohort rule is not frozen")
    return cfg, {"commit": head, "git_status": dirty.splitlines(), "argv": sys.argv,
        "config": str(path.resolve().relative_to(ROOT)), "config_sha256": sha(raw),
        "module_sha256": {name: sha(committed_bytes(ROOT / name, ROOT, head)) for name in SOURCES},
        "runtime": {"python": sys.version, "executable": sys.executable, "zlib": zlib.ZLIB_RUNTIME_VERSION, "pyyaml": yaml.__version__}}


def guard(output, cfg, station, stage):
    output = output.absolute()
    base = ROOT / cfg["cache_root"] / f"station_{station}"
    if station not in IDS or output.parent != base or output.name not in (stage, stage + "_recovery1"):
        raise ValueError("output is outside the selected station stage")
    return deployment.output_guard(output)


def finish(output, report, started):
    report.update(peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  artifacts=[file_evidence(p, purpose="retained_clock_stage") for p in sorted(output.iterdir()) if p.is_file()],
                  elapsed_seconds=time.monotonic() - started, external_process_timeout_seconds=25)
    if report["elapsed_seconds"] > 25:
        report.update(complete=False, terminal_error="StageBudgetExceeded: clock stage exceeded 25 seconds")
    raw = (json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    if len(raw) + sum(p.stat().st_size for p in output.iterdir() if p.is_file()) > 8 << 20:
        raise RuntimeError("stage output cap")
    archive.exclusive(output / "result.json", raw)
    return report


def entry(cfg, station):
    nested, base, eocd, _ = deployment.cached_definition_catalog(cfg)
    selected = archive.selected(nested, f"stbernard-meteo-{station}.txt")
    if selected["flags"] & (1 | 8) or selected["method"] != 8 or not 0 < selected["compressed_size"] <= 1048576 or not 0 < selected["uncompressed_size"] <= RAW_CAP:
        raise ValueError("station encoding or declared size cap")
    parent = base + min([eocd["offset"], *(x["local_offset"] for x in nested if x["local_offset"] > selected["local_offset"])])
    absolute = base + selected["local_offset"]
    if not base <= absolute < absolute + 30 <= parent:
        raise ValueError("station local header parent fence")
    return selected, base, parent


def prefix_span(selected, absolute, parent):
    return "local_prefix", absolute, min(absolute + PREFIX, absolute + 30 + selected["compressed_size"], parent) - 1


def plan(selected, absolute, parent, prefix):
    if len(prefix) < 30:
        raise ValueError("short local header")
    nlen, xlen = struct.unpack_from("<2H", prefix, 26)
    header_size = 30 + nlen + xlen
    if header_size > len(prefix):
        raise ValueError("header exceeds bounded prefix")
    archive.local_identity(prefix[:header_size], selected)
    payload, cursor = absolute + header_size, absolute + len(prefix)
    end = payload + selected["compressed_size"]
    if not absolute <= payload <= cursor <= end <= parent:
        raise ValueError("selected member payload parent fence")
    fragments = []
    while cursor < end:
        stop = min(cursor + FRAG, end)
        fragments.append((f"payload_{cursor - payload:06d}", cursor, stop - 1))
        cursor = stop
    groups = [[prefix_span(selected, absolute, parent), *fragments[:1]]]
    groups.extend(fragments[i:i + 2] for i in range(1, len(fragments), 2))
    return groups, payload, end, header_size


def http_body(folder, number, request, expected):
    label, lo, hi = expected
    stem = folder / f"{number:02d}_{label}"
    body_path, meta_path = Path(str(stem) + ".bin"), Path(str(stem) + ".http.json")
    if any(p.is_symlink() for p in (body_path, meta_path)):
        raise ValueError("symlinked retained response")
    body, metadata = body_path.read_bytes(), json.loads(meta_path.read_text())
    if metadata != {key: value for key, value in request.items() if key != "label"}:
        raise ValueError("retained HTTP metadata differs")
    if request.get("label") != label or request.get("status") != 206 or request.get("range") != f"bytes={lo}-{hi}" or request.get("content_range") != f"bytes {lo}-{hi}/{archive.ARCHIVE_BYTES}":
        raise ValueError("retained response range/status")
    if len(body) != hi - lo + 1 or request.get("expected_bytes") != len(body) or sha(body) != request.get("sha256"):
        raise ValueError("retained response length/hash")
    return body, [file_evidence(p, purpose="clock_dependency") for p in (body_path, meta_path)]


def prior(cfg, station, count, provenance):
    base = ROOT / cfg["cache_root"] / f"station_{station}"
    found = []
    for index in range(count):
        good = []
        for name in (f"batch_{index}", f"batch_{index}_recovery1"):
            path = base / name / "result.json"
            if not path.exists():
                continue
            report = json.loads(path.read_text())
            if not report.get("complete"):
                continue
            if path.is_symlink() or any(p.is_symlink() for p in path.parents) or report.get("station_id") != station or report.get("batch") != index or report.get("action") != "clock_batch" or report.get("weather_values_parsed") is not False or report.get("weather_field_text_decoded") is not False or report.get("station_members_decompressed") is not False:
                raise ValueError("prior clock information boundary")
            if any(report.get("provenance", {}).get(key) != provenance.get(key) for key in ("commit", "config_sha256", "module_sha256")):
                raise ValueError("prior launch/config/module boundary")
            if report.get("output") != str(path.parent.absolute()):
                raise ValueError("prior report output identity")
            good.append((path, report))
        if len(good) != 1:
            raise ValueError("missing or ambiguous prior complete batch")
        found.append(good[0])
    return found


def verified_prior(cfg, station, count, provenance, selected, absolute, parent):
    reports = prior(cfg, station, count, provenance)
    first_path, first = reports[0]
    prefix, _ = http_body(first_path.parent, 1, first["requests"][0], prefix_span(selected, absolute, parent))
    groups, payload, end, header = plan(selected, absolute, parent, prefix)
    dependencies, bodies = [], []
    if count > len(groups):
        raise ValueError("extra batch beyond the exact member plan")
    for index, (path, report) in enumerate(reports):
        if report.get("entry") != selected or report.get("payload_start") != payload or report.get("payload_end") != end or len(report["requests"]) != len(groups[index]):
            raise ValueError("prior report differs from exact member plan")
        dependencies.append(file_evidence(path, purpose="clock_batch_report"))
        for number, (request, expected) in enumerate(zip(report["requests"], groups[index], strict=True), 1):
            body, hashes = http_body(path.parent, number, request, expected)
            dependencies.extend(hashes)
            bodies.append(body[header:] if index == 0 and number == 1 else body)
    return groups, payload, end, dependencies, bodies


def initial_report(cfg, provenance, station, action):
    return {"schema": cfg["schema"], "complete": False, "action": action, "station_id": station,
            "provenance": provenance, "requests": [], "body_bytes": 0, "weather_values_parsed": False,
            "weather_field_text_decoded": False, "station_members_decompressed": False,
            "parsed_columns_1based": list(range(1, 9)), "sequence_number_present": False}


def batch(cfg, provenance, output, station, index, opener=urllib.request.urlopen):
    if index < 0:
        raise ValueError("negative batch")
    output = guard(output, cfg, station, f"batch_{index}")
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    report = initial_report(cfg, provenance, station, "clock_batch")
    report.update(batch=index, output=str(output))
    try:
        archive.establish_resources(); report["resources"] = archive.resource_gate()
        selected, base, parent = entry(cfg, station)
        absolute = base + selected["local_offset"]
        if index == 0:
            label, lo, hi = prefix_span(selected, absolute, parent)
            prefix = archive.fetch(output, report, 1, label, opener, lo, hi, archive.ARCHIVE_BYTES, started + 25)
            groups, payload, end, _ = plan(selected, absolute, parent, prefix)
            needed = groups[0][1:]
        else:
            groups, payload, end, dependencies, _ = verified_prior(cfg, station, index, provenance, selected, absolute, parent)
            if index >= len(groups):
                raise ValueError("empty or out-of-range batch")
            report["dependencies"] = dependencies
            needed = groups[index]
        for label, lo, hi in needed:
            archive.fetch(output, report, len(report["requests"]) + 1, label, opener, lo, hi, archive.ARCHIVE_BYTES, started + 25)
        report.update(entry=selected, payload_start=payload, payload_end=end, expected_batch_count=len(groups), complete=True)
    except Exception as error:
        report["terminal_error"] = f"{type(error).__name__}: {error}"
    return finish(output, report, started)


def finalize(cfg, provenance, output, station):
    output = guard(output, cfg, station, "finalize")
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    report = initial_report(cfg, provenance, station, "clock_finalize")
    try:
        archive.establish_resources(); report["resources"] = archive.resource_gate()
        selected, base, parent = entry(cfg, station)
        absolute = base + selected["local_offset"]
        groups, _, _, _, _ = verified_prior(cfg, station, 1, provenance, selected, absolute, parent)
        _, _, _, dependencies, bodies = verified_prior(cfg, station, len(groups), provenance, selected, absolute, parent)
        report["dependencies"] = dependencies
        packed = b"".join(bodies)
        if len(packed) != selected["compressed_size"]:
            raise ValueError("complete compressed member size")
        archive.exclusive(output / "station.compressed.bin", packed)
        decoder = zlib.decompressobj(-zlib.MAX_WBITS)
        raw = decoder.decompress(packed, RAW_CAP + 1)
        if decoder.unused_data or decoder.unconsumed_tail or not decoder.eof or len(raw) > RAW_CAP or len(raw) != selected["uncompressed_size"] or zlib.crc32(raw) & 0xffffffff != selected["crc32"]:
            raise ValueError("member deflate/size/CRC before parser")
        archive.exclusive(output / "station.raw.bin", raw)
        report["station_members_decompressed"] = True
        parsed = audit_clock_bytes(raw, station, layout="stbernard")
        rows = (json.dumps(parsed["rows"], separators=(",", ":"), allow_nan=False) + "\n").encode()
        archive.exclusive(output / "clock_rows.json.gz", gzip.compress(rows, mtime=0))
        report.update(clock_summary=parsed["summary"], invalid_rows=parsed["invalid_rows"], entry=selected,
                      all_metadata_rows_valid=parsed["summary"]["invalid_row_count"] == 0 and bool(parsed["rows"]),
                      member_integrity={"compressed_sha256": sha(packed), "uncompressed_sha256": sha(raw), "uncompressed_bytes": len(raw), "crc32": f"{selected['crc32']:08x}"}, complete=True)
    except Exception as error:
        report["terminal_error"] = f"{type(error).__name__}: {error}"
    return finish(output, report, started)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--station", type=int, required=True)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--batch", type=int)
    choice.add_argument("--finalize", action="store_true")
    args = parser.parse_args()
    cfg, provenance = load(args.config)
    result = finalize(cfg, provenance, args.output, args.station) if args.finalize else batch(cfg, provenance, args.output, args.station, args.batch)
    print(json.dumps({"complete": result["complete"], "all_metadata_rows_valid": result.get("all_metadata_rows_valid"), "error": result.get("terminal_error")}))
    return 0 if result["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
