#!/usr/bin/env python3
"""Catalog-only audit of the frozen Grand St Bernard nested Sensorscope ZIP.

No nested local header, payload, station member, weather value, or decompression is
read.  The only network reads are four bounded ranges within the selected STORED
outer member, after validating the retained root catalog.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import struct
import subprocess
import sys
import time
import urllib.request

import yaml

import audit_sensorscope_metadata as archive

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from autorole.utils.provenance import committed_bytes, file_evidence, repository_state

NESTED_MEMBER = "Sensorscope/stbernard-meteo.zip"
NESTED_BYTES = 12_721_485
SOURCES = ("scripts/data/audit_sensorscope_deployment.py", "scripts/data/audit_sensorscope_metadata.py",
           "src/autorole/utils/provenance.py")


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def output_guard(output: Path) -> Path:
    output = output.absolute()
    if output.exists() or output.is_symlink() or not output.resolve().is_relative_to(ROOT / "outputs"):
        raise ValueError("output must be new and inside repository outputs")
    if any(item.is_symlink() for item in (output, *output.parents)):
        raise ValueError("output path contains a symlink")
    if subprocess.run(["git", "check-ignore", "--quiet", str(output)], cwd=ROOT).returncode:
        raise ValueError("output is not ignored")
    return output


def load_boundary(path: Path) -> tuple[dict, dict]:
    """Read only launch-commit code/config and reject configuration drift."""
    head, dirty = repository_state(ROOT)
    raw = committed_bytes(path, ROOT, head)
    modules = {name: sha(committed_bytes(ROOT / name, ROOT, head)) for name in SOURCES}
    cfg = yaml.safe_load(raw)
    required = {"schema", "status", "source", "access", "selection", "resources", "invariants"}
    source = {"record_id", "api_snapshot", "api_sha256", "catalog", "catalog_sha256", "nested_member", "expected_nested_bytes"}
    access = {"action", "weather_values_parsed", "weather_field_text_decoded", "station_members_decompressed",
              "station_local_headers_and_payloads", "other_deployment_payloads", "monitor_and_location_archives", "full_archive_download"}
    selection = {"rationale", "alternatives", "task_admission"}
    resources = {"maximum_fragment_bytes", "maximum_total_body_bytes_per_stage", "stage_seconds", "virtual_memory_mib",
                 "numeric_threads", "nice", "io", "minimum_memavailable_gib", "maximum_memory_psi_avg10_percent",
                 "maximum_output_bytes_per_stage"}
    if (not isinstance(cfg, dict) or set(cfg) != required or cfg.get("schema") != "autorole.sensorscope.stbernard-metadata.v1"
            or not isinstance(cfg.get("source"), dict) or set(cfg["source"]) != source
            or not isinstance(cfg.get("access"), dict) or set(cfg["access"]) != access
            or not isinstance(cfg.get("selection"), dict) or set(cfg["selection"]) != selection
            or not isinstance(cfg.get("resources"), dict) or set(cfg["resources"]) != resources):
        raise ValueError("strict deployment metadata schema")
    if (cfg["status"] != "exploratory_catalog_only_successor" or cfg["source"]["api_snapshot"] != "outputs/p1r_spatial/sensorscope_metadata_v1/api.json"
            or cfg["source"]["api_sha256"] != archive.API_SHA256 or not isinstance(cfg["invariants"], list)
            or not all(isinstance(item, str) for item in cfg["invariants"])
            or not all(isinstance(cfg["selection"][item], str) for item in selection)
            or cfg["source"]["record_id"] != 2654726
            or cfg["source"]["catalog"] != "outputs/p1r_spatial/sensorscope_plaine_morte_metadata_v2/catalog/result.json"
            or cfg["source"]["catalog_sha256"] != "61d0e1620883e467b5cc3e681d40b494f6732b4edfb8971bb36fb2085302269b"
            or cfg["source"]["nested_member"] != NESTED_MEMBER or cfg["source"]["expected_nested_bytes"] != NESTED_BYTES
            or cfg["access"] != {"action": "catalog_only", "weather_values_parsed": False, "weather_field_text_decoded": False,
                                  "station_members_decompressed": False, "station_local_headers_and_payloads": "closed",
                                  "other_deployment_payloads": "closed", "monitor_and_location_archives": "closed",
                                  "full_archive_download": "forbidden"}
            or cfg["resources"] != {"maximum_fragment_bytes": 131072, "maximum_total_body_bytes_per_stage": 262144,
                                    "stage_seconds": 25, "virtual_memory_mib": 1024, "numeric_threads": 1, "nice": 19,
                                    "io": "idle", "minimum_memavailable_gib": 3,
                                    "maximum_memory_psi_avg10_percent": .1, "maximum_output_bytes_per_stage": 8388608}):
        raise ValueError("frozen deployment boundary drift")
    api = (ROOT / cfg["source"]["api_snapshot"]).read_bytes()
    if len(api) != 3750 or sha(api) != cfg["source"]["api_sha256"]:
        raise ValueError("retained API source hash")
    try:
        metadata = json.loads(api)
        if (metadata["id"] != cfg["source"]["record_id"] or metadata["metadata"]["access_right"] != "open"
                or metadata["metadata"]["license"]["id"] != "cc-by-4.0"):
            raise ValueError("retained API source identity")
    except (KeyError, TypeError, json.JSONDecodeError) as error:
        raise ValueError("retained API source metadata") from error
    return cfg, {"commit": head, "git_status": dirty.splitlines(), "config": str(path.resolve().relative_to(ROOT)),
                 "config_sha256": sha(raw), "module_sha256": modules,
                 "runtime": {"python": sys.version, "executable": sys.executable, "pyyaml": yaml.__version__}}


def finish(output: Path, report: dict, started: float) -> dict:
    report["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report["artifacts"] = [file_evidence(item, purpose="retained_catalog_http") for item in sorted(output.iterdir()) if item.is_file()]
    report["elapsed_seconds"] = time.monotonic() - started
    report["external_process_timeout_seconds"] = 25
    if report["elapsed_seconds"] > 25:
        report["complete"] = False
        report["terminal_error"] = "StageBudgetExceeded: catalog audit and finish exceeded 25 seconds"
    data = (json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    if len(data) + sum(item.stat().st_size for item in output.iterdir() if item.is_file()) > 8 << 20:
        raise RuntimeError("output cap exceeded")
    archive.exclusive(output / "result.json", data)
    return report


def audit(output: Path, cfg: dict, provenance: dict, *, opener=urllib.request.urlopen,
          catalog_loader=archive.cached_catalog, archive_size=archive.ARCHIVE_BYTES) -> dict:
    """Perform the four permitted requests, retaining each HTTP response exactly once."""
    if output.exists():
        raise ValueError("output already exists; refusing overwrite")
    output.mkdir(parents=True, exist_ok=False)
    started, deadline = time.monotonic(), time.monotonic() + 25
    report = {"schema": cfg["schema"], "complete": False, "action": "catalog_only", "provenance": provenance,
              "requests": [], "body_bytes": 0, "weather_values_parsed": False, "weather_field_text_decoded": False,
              "station_members_decompressed": False,
              "whole_archive_md5_verified": False,
              "scope": "nested directory metadata only; no weather values, station local headers, payloads, or decompression"}
    try:
        archive.establish_resources(); report["resources"] = archive.resource_gate()
        cache_cfg = {"catalog_snapshot": {"path": cfg["source"]["catalog"], "sha256": cfg["source"]["catalog_sha256"]}}
        root, _, _, cached = catalog_loader(cache_cfg)
        outer = archive.selected(root, cfg["source"]["nested_member"])
        if (outer["method"] != 0 or outer["compressed_size"] != outer["uncompressed_size"]
                or outer["compressed_size"] != cfg["source"]["expected_nested_bytes"] or outer["flags"] & (1 | 8)):
            raise ValueError("selected nested archive is not the exact expected STORED member")
        start = outer["local_offset"]
        fixed = archive.fetch(output, report, 1, "outer_local_fixed", opener, start, start + 29, archive_size, deadline)
        nlen, xlen = struct.unpack_from("<2H", fixed, 26)
        header_end = start + 30 + nlen + xlen - 1
        if header_end - start + 1 > archive.FRAGMENT_CAP:
            raise ValueError("outer local header exceeds parent data fence")
        local = archive.fetch(output, report, 2, "outer_local_full", opener, start, header_end, archive_size, deadline)
        header_size = archive.local_identity(local, outer)
        root_central = next(item for item in cached["report"]["requests"] if item["label"] == "root_central")
        root_central_start = int(root_central["range"].split("=", 1)[1].split("-", 1)[0])
        later = [item["local_offset"] for item in root if item["local_offset"] > outer["local_offset"]]
        parent_end = min([root_central_start, *later])
        if local[:30] != fixed or start + header_size + outer["compressed_size"] > parent_end:
            raise ValueError("outer local identity or parent fence")
        base = start + header_size
        eocd_at = base + outer["compressed_size"] - 22
        nested_eocd_raw = archive.fetch(output, report, 3, "nested_eocd", opener, eocd_at, eocd_at + 21, archive_size, deadline)
        nested_eocd = archive.parse_eocd(nested_eocd_raw, outer["compressed_size"])
        central_start = base + nested_eocd["offset"]
        central_end = central_start + nested_eocd["size"] - 1
        if central_start < base or central_end >= eocd_at:
            raise ValueError("nested central directory crosses parent fence")
        central = archive.fetch(output, report, 4, "nested_central", opener, central_start, central_end, archive_size, deadline)
        nested = archive.parse_central(central, nested_eocd)
        report.update(root_entry=outer, nested_catalog=nested,
                      source_catalog={"path": cfg["source"]["catalog"], "sha256": cfg["source"]["catalog_sha256"]},
                      nested_eocd=nested_eocd, complete=True)
    except Exception as error:
        report["terminal_error"] = f"{type(error).__name__}: {error}"
    return finish(output, report, started)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/tasks/sensorscope_stbernard_metadata.yaml")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        cfg, provenance = load_boundary(args.config)
        result = audit(output_guard(args.output), cfg, provenance)
    except (ValueError, RuntimeError, archive.AuditError) as error:
        print(f"audit refused: {error}", file=sys.stderr); return 2
    print(json.dumps({"complete": result["complete"], "error": result.get("terminal_error")}))
    return 0 if result["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
