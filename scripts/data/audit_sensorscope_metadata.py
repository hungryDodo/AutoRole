#!/usr/bin/env python3
"""Bounded, metadata-only ZIP catalog audit for the Sensorscope archive.

This intentionally never downloads the whole archive or a station-value member.
Only 206 byte ranges are accepted and every retained body is capped before read.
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
import urllib.error
import urllib.request
import zipfile
import zlib
from io import BytesIO
import yaml

ARCHIVE_URL = "https://zenodo.org/records/2654726/files/Sensorscope.zip?download=1"
ARCHIVE_BYTES = 1_046_895_659
API_SHA256 = "905bad55e58b0bc251ce25be0210eb1da415403157bc7da73804d803cb7f0836"
ROOT_COORDINATE = "Sensorscope/Plain_Morte_locations.txt"
NESTED_CATALOG = "Sensorscope/plaine_morte-meteo.zip"
FRAGMENT_CAP = 128 * 1024
TOTAL_CAP = 256 * 1024
METADATA_CAP = 64 * 1024
ROOT = Path(__file__).resolve().parents[2]
CATALOG_COMMIT = "17c98473d9902faf0f77b41191c660581c3a8482"
CATALOG_CODE_SHA256 = "ebf573a70817845031adb8d270ed3b29161a945419dd2ba97060fea06b27033d"
CATALOG_CONFIG_SHA256 = "29020daeb2e73a6e78e48cbed880422997c703a3d73c8d06a3edeae94d3beb5b"


class AuditError(RuntimeError):
    pass


class RangeError(AuditError):
    def __init__(self, message: str, info: dict, body: bytes = b""):
        super().__init__(message)
        self.info = info
        self.body = body


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def header(headers, name: str):
    """Return a HTTP header without depending on header container casing."""
    wanted = name.lower()
    for key, value in headers.items():
        if key.lower() == wanted:
            return value
    return None


def exclusive(path: Path, data: bytes) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(data)


def bounded_range(opener, url: str, start: int, end: int, total: int, cap: int, timeout: float = 8) -> tuple[dict, bytes]:
    """Fetch one exact range; reject header identity failures before ``read``."""
    expected = end - start + 1
    if start < 0 or end < start or end >= total or expected > cap:
        raise AuditError("range exceeds declared archive or fragment cap before network access")
    request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"})
    try:
        response = opener(request, timeout=timeout)
    except urllib.error.HTTPError as error:
        return {"url": url, "status": error.code, "error": "HTTPError; body deliberately unread"}, b""
    with response:
        status = getattr(response, "status", response.getcode())
        headers = response.headers
        info = {"url": url, "status": status, "content_range": header(headers, "Content-Range"),
                "content_length": header(headers, "Content-Length"), "content_encoding": header(headers, "Content-Encoding"),
                "range": f"bytes={start}-{end}", "expected_bytes": expected}
        expected_range = f"bytes {start}-{end}/{total}"
        if status != 206 or info["content_range"] != expected_range:
            raise RangeError("range response status or Content-Range identity failure before body read", info)
        try: length_matches = info["content_length"] is None or int(info["content_length"]) == expected
        except ValueError: length_matches = False
        if not length_matches:
            raise RangeError("range response Content-Length identity failure before body read", info)
        encoding = info["content_encoding"]
        if encoding not in (None, "", "identity"):
            raise RangeError("range response encoding is not identity before body read", info)
        body = response.read(expected + 1)
        if len(body) != expected:
            raise RangeError("range body length identity failure", info, body)
        info["sha256"] = sha256(body)
        return info, body


def parse_eocd(raw: bytes, archive_size: int) -> dict:
    if len(raw) != 22 or raw[:4] != b"PK\x05\x06":
        raise AuditError("EOCD must be exactly the final 22-byte non-comment record")
    _, disk, cd_disk, disk_entries, entries, cd_size, cd_offset, comment = struct.unpack("<4s4H2LH", raw)
    if any((disk, cd_disk, disk_entries != entries, comment)) or entries == 0xffff or cd_size == 0xffffffff or cd_offset == 0xffffffff:
        raise AuditError("multi-disk, ZIP64, or commented EOCD is not permitted")
    if cd_size == 0 or cd_offset + cd_size != archive_size - 22:
        raise AuditError("EOCD central-directory bounds do not end before EOCD")
    if cd_size > FRAGMENT_CAP:
        raise AuditError("central directory exceeds fragment cap")
    return {"entries": entries, "size": cd_size, "offset": cd_offset}


def parse_central(raw: bytes, eocd: dict) -> list[dict]:
    if len(raw) != eocd["size"]:
        raise AuditError("central directory byte count mismatch")
    # zipfile independently validates the reconstructed central directory; it has no data members.
    synthetic_eocd = struct.pack("<4s4H2LH", b"PK\x05\x06", 0, 0, eocd["entries"], eocd["entries"], len(raw), 0, 0)
    try:
        with zipfile.ZipFile(BytesIO(raw + synthetic_eocd)) as archive:
            listed = archive.infolist()
    except (zipfile.BadZipFile, ValueError) as error:
        raise AuditError(f"invalid central directory: {error}") from error
    if len(listed) != eocd["entries"]:
        raise AuditError("central directory entry count mismatch")
    rows, offset = [], 0
    while offset < len(raw):
        if raw[offset:offset + 4] != b"PK\x01\x02" or offset + 46 > len(raw):
            raise AuditError("malformed central-directory record")
        fields = struct.unpack_from("<4s6H3L5H2L", raw, offset)
        nlen, xlen, clen = fields[10:13]
        end = offset + 46 + nlen + xlen + clen
        if end > len(raw):
            raise AuditError("truncated central-directory name, extra, or comment")
        try:
            name = raw[offset + 46:offset + 46 + nlen].decode("utf-8")
        except UnicodeDecodeError as error:
            raise AuditError("non-UTF8 catalog filename is not allowed") from error
        rows.append({"name": name, "flags": fields[3], "method": fields[4], "crc32": fields[7],
                     "compressed_size": fields[8], "uncompressed_size": fields[9], "local_offset": fields[16]})
        offset = end
    if offset != len(raw):
        raise AuditError("central-directory parse did not consume all bytes")
    return rows


def local_identity(raw: bytes, entry: dict) -> int:
    if len(raw) < 30 or raw[:4] != b"PK\x03\x04":
        raise AuditError("missing local-file header")
    fields = struct.unpack_from("<4s5H3L2H", raw)
    flags, method, crc, compressed, uncompressed, nlen, xlen = fields[2], fields[3], fields[6], fields[7], fields[8], fields[9], fields[10]
    needed = 30 + nlen + xlen
    if len(raw) != needed:
        raise AuditError("local-file header/name range is incomplete")
    name = raw[30:30 + nlen].decode("utf-8")
    for key, actual in (("name", name), ("flags", flags), ("method", method), ("crc32", crc),
                        ("compressed_size", compressed), ("uncompressed_size", uncompressed)):
        if actual != entry[key]:
            raise AuditError(f"local-file header {key} differs from central directory")
    return needed


def selected(entries: list[dict], name: str) -> dict:
    matches = [entry for entry in entries if entry["name"] == name]
    if len(matches) != 1:
        raise AuditError(f"required allowlisted member absent or duplicated: {name}")
    return matches[0]


def allowed_metadata_member(name: str) -> bool:
    """Only the frozen coordinate member may open in this version."""
    return name == ROOT_COORDINATE  # prose remains forbidden until nested whitelist is configured.


def committed_bytes(path: Path) -> bytes:
    relative = path.resolve().relative_to(ROOT).as_posix()
    try:
        head = subprocess.check_output(["git", "show", f"HEAD:{relative}"], cwd=ROOT)
    except subprocess.CalledProcessError as error:
        raise AuditError(f"required file is not committed at HEAD: {relative}") from error
    disk = path.read_bytes()
    if disk != head:
        raise AuditError(f"working copy differs from committed HEAD: {relative}")
    return disk


def bound_config(path: Path) -> tuple[dict, bytes]:
    raw = committed_bytes(path)
    committed_bytes(Path(__file__))
    cfg = yaml.safe_load(raw)
    try:
        source, selection, limits = cfg["source"], cfg["selection"], cfg["limits"]
        coordinate = selection["root_metadata_members"]
        assert cfg["schema"] in ("autorole.sensorscope_metadata.v2", "autorole.sensorscope_metadata.v3")
        assert source["record_id"] == 2654726 and source["archive_url"] == ARCHIVE_URL
        assert source["archive_size_bytes"] == ARCHIVE_BYTES and source["api_sha256"] == API_SHA256
        assert source["provider_md5_declared_only"] == "4bbed2bbd48e535bc2877cad339fbbd6"
        assert selection["nested_member"] == NESTED_CATALOG and selection["nested_member_expected_bytes"] == 1544921
        assert coordinate == [{"name": ROOT_COORDINATE, "expected_bytes": 564}]
        assert limits["request_timeout_seconds"] == 8 and limits["stage_seconds"] == 25
        assert limits["maximum_fragment_bytes"] == FRAGMENT_CAP and limits["maximum_total_body_bytes"] == TOTAL_CAP
        assert limits["maximum_metadata_uncompressed_bytes"] == METADATA_CAP and limits["maximum_output_bytes"] == 8 * 1024 * 1024
        assert limits["virtual_memory_mib"] == 1024 and limits["numeric_threads"] == 1 and limits["nice"] == 19
        if cfg["schema"].endswith("v3"):
            snapshot = cfg["catalog_snapshot"]
            prose = selection["nested_metadata_members"]
            assert len(prose) == 1 and prose[0] == {"name": "plaine_morte-meteo-def.txt", "expected_bytes": 355,
                                                     "compressed_bytes": 253, "crc32": 761709121}
            assert len(snapshot["sha256"]) == 64
    except (AssertionError, KeyError, TypeError) as error:
        raise AuditError("frozen config does not match this bounded implementation") from error
    api_path = ROOT / source["api_snapshot"]
    api_raw = api_path.read_bytes()
    if len(api_raw) != 3750 or sha256(api_raw) != API_SHA256:
        raise AuditError("retained API SHA-256 mismatch")
    try:
        api = json.loads(api_raw); file = api["files"][0]
        assert api["id"] == 2654726 and api["metadata"]["access_right"] == "open"
        assert api["metadata"]["license"]["id"] == "cc-by-4.0"
        assert file["key"] == "Sensorscope.zip" and file["size"] == ARCHIVE_BYTES
        assert file["checksum"] == "md5:4bbed2bbd48e535bc2877cad339fbbd6"
    except (AssertionError, KeyError, IndexError, json.JSONDecodeError) as error:
        raise AuditError("retained API metadata identity/license mismatch") from error
    return cfg, raw


def resource_gate() -> dict:
    mem = int(next(line.split()[1] for line in Path("/proc/meminfo").read_text().splitlines() if line.startswith("MemAvailable:")))
    psi_line = next(line for line in Path("/proc/pressure/memory").read_text().splitlines() if line.startswith("some"))
    psi = float(next(piece.split("=", 1)[1] for piece in psi_line.split() if piece.startswith("avg10=")))
    if mem < 3 * 1024 * 1024 or psi > .1:
        raise AuditError(f"resource gate refused: MemAvailable={mem}KiB psi_avg10={psi}")
    return {"mem_available_kib": mem, "memory_psi_some_avg10_percent": psi,
            "numeric_thread_env": {key: os.environ.get(key) for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
            "address_space_limit_bytes": resource.getrlimit(resource.RLIMIT_AS)[0], "nice_actual": os.nice(0),
            "io_priority": subprocess.check_output(["ionice", "-p", str(os.getpid())], text=True).strip()}


def establish_resources() -> None:
    resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))
    current_nice = os.nice(0)
    if current_nice < 19: os.nice(19 - current_nice)
    if os.nice(0) != 19: raise AuditError("cannot establish nice level 19")
    io = subprocess.run(["ionice", "-c", "3", "-p", str(os.getpid())], capture_output=True, text=True)
    if io.returncode: raise AuditError(f"cannot establish idle I/O priority: {io.stderr.strip()}")
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[key] = "1"


def retain(output: Path, sequence: int, label: str, metadata: dict, body: bytes) -> None:
    stem = f"{sequence:02d}_{label}"
    exclusive(output / f"{stem}.http.json", (json.dumps(metadata, sort_keys=True, indent=2) + "\n").encode())
    exclusive(output / f"{stem}.bin", body)


def fetch(output: Path, report: dict, sequence: int, label: str, opener, start: int, end: int, total: int, deadline: float) -> bytes:
    if report["body_bytes"] + (end - start + 1) > TOTAL_CAP:
        raise AuditError("aggregate body cap exceeded before network access")
    try:
        remaining = deadline - time.monotonic()
        if remaining <= 0: raise AuditError("stage deadline elapsed before request")
        info, body = bounded_range(opener, ARCHIVE_URL, start, end, total, FRAGMENT_CAP, min(8, remaining))
    except RangeError as error:
        retain(output, sequence, label, error.info, error.body)
        report["requests"].append({"label": label, **error.info})
        report["body_bytes"] += len(error.body)
        raise
    retain(output, sequence, label, info, body)
    report["requests"].append({"label": label, **info})
    report["body_bytes"] += len(body)
    return body


def git_commit() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def cached_catalog(cfg: dict) -> tuple[list[dict], list[dict], int, dict]:
    """Validate the six retained catalog range artifacts before any prose request."""
    snap = cfg["catalog_snapshot"]
    result_path = ROOT / snap["path"]
    directory = result_path.parent
    raw = result_path.read_bytes()
    if sha256(raw) != snap["sha256"]:
        raise AuditError("catalog result snapshot SHA-256 mismatch")
    report = json.loads(raw)
    if not report.get("complete") or report.get("action") != "catalog":
        raise AuditError("catalog snapshot is not a completed catalog audit")
    if report.get("archive_url") != ARCHIVE_URL or report.get("archive_size_bytes") != ARCHIVE_BYTES:
        raise AuditError("catalog snapshot source identity mismatch")
    if (report.get("commit"), report.get("code_sha256"), report.get("config_sha256")) != (
            CATALOG_COMMIT, CATALOG_CODE_SHA256, CATALOG_CONFIG_SHA256):
        raise AuditError("catalog snapshot code/config/commit identity mismatch")
    requests = {item["label"]: item for item in report.get("requests", [])}
    need = ("root_eocd", "root_central", "target_local_fixed", "target_local_name", "nested_eocd", "nested_central")
    if set(requests) != set(need): raise AuditError("catalog snapshot request set is not exactly the six catalog ranges")
    bodies = {}
    for index, label in enumerate(need, 1):
        info = requests[label]
        meta_path = directory / f"{index:02d}_{label}.http.json"
        body_path = directory / f"{index:02d}_{label}.bin"
        body = body_path.read_bytes()
        if json.loads(meta_path.read_text()) != {key: value for key, value in info.items() if key != "label"}:
            raise AuditError(f"catalog HTTP metadata cache mismatch: {label}")
        try:
            start, end = (int(value) for value in info["range"].split("=", 1)[1].split("-"))
            exact_range = info.get("content_range") == f"bytes {start}-{end}/{ARCHIVE_BYTES}"
        except (KeyError, ValueError, IndexError):
            exact_range = False
        if (info.get("status") != 206 or not exact_range or end - start + 1 != info.get("expected_bytes")
                or len(body) != info.get("expected_bytes") or sha256(body) != info.get("sha256")):
            raise AuditError(f"catalog body cache identity mismatch: {label}")
        bodies[label] = body
    root_eocd = parse_eocd(bodies["root_eocd"], ARCHIVE_BYTES)
    root = parse_central(bodies["root_central"], root_eocd)
    if root != report.get("root_catalog"): raise AuditError("catalog root directory differs from retained report")
    outer = selected(root, NESTED_CATALOG)
    if outer["method"] != zipfile.ZIP_STORED or outer["compressed_size"] != outer["uncompressed_size"]:
        raise AuditError("cached selected nested archive is not STORED")
    if local_identity(bodies["target_local_name"], outer) != len(bodies["target_local_name"]):
        raise AuditError("cached outer local header length mismatch")
    # Fixed header cache must be the exact prefix, preventing substitution of a later name/header range.
    if bodies["target_local_fixed"] != bodies["target_local_name"][:30]:
        raise AuditError("cached outer fixed local header mismatch")
    outer_base = outer["local_offset"] + len(bodies["target_local_name"])
    if outer_base + outer["compressed_size"] > root_eocd["offset"]:
        raise AuditError("cached outer member exceeds root parent-data span")
    nested_eocd = parse_eocd(bodies["nested_eocd"], outer["compressed_size"])
    nested = parse_central(bodies["nested_central"], nested_eocd)
    if nested != report.get("nested_catalog"): raise AuditError("catalog nested directory differs from retained report")
    return root, nested, outer_base, {"outer": outer, "nested_eocd": nested_eocd, "report": report}


def finish(output: Path, report: dict, started: float) -> dict:
    report["elapsed_seconds"] = time.monotonic() - started
    report["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    payload = (json.dumps(report, sort_keys=True, indent=2) + "\n").encode()
    if len(payload) + sum(p.stat().st_size for p in output.iterdir() if p.is_file()) > 8 * 1024 * 1024:
        raise AuditError("metadata output cap exceeded")
    exclusive(output / "result.json", payload)
    return report


def audit(action: str, output: Path, archive_size: int = ARCHIVE_BYTES, opener=urllib.request.urlopen,
          config_bytes: bytes | None = None, metadata_member: str = ROOT_COORDINATE, config: dict | None = None) -> dict:
    if action not in ("catalog", "coordinate", "prose"):
        raise AuditError("action must be catalog, coordinate, or prose")
    if output.exists():
        raise AuditError("output path already exists; refusing overwrite or retry")
    output.mkdir(parents=True)
    started = time.monotonic()
    deadline = started + 25
    report = {"schema": config["schema"] if config else "autorole.sensorscope_metadata.v2", "complete": False, "action": action,
              "argv": sys.argv, "code_sha256": sha256(Path(__file__).read_bytes()),
              "config_sha256": sha256(config_bytes) if config_bytes is not None else None,
              "commit": git_commit(), "api_json_sha256_retained": API_SHA256, "archive_url": ARCHIVE_URL,
              "archive_size_bytes": archive_size, "whole_archive_md5_verified": False, "requests": [], "body_bytes": 0}
    try:
        establish_resources()
        report["resources"] = resource_gate()
        if action == "prose":
            if config is None or not config.get("schema", "").endswith("v3"):
                raise AuditError("prose requires frozen schema v3 config")
            _, nested, outer_base, cached = cached_catalog(config)
            spec = config["selection"]["nested_metadata_members"][0]
            if spec["name"] != "plaine_morte-meteo-def.txt":
                raise AuditError("nested prose selection is not the exact allowlisted definition member")
            target = selected(nested, spec["name"])
            if (target["uncompressed_size"], target["compressed_size"], target["crc32"]) != (spec["expected_bytes"], spec["compressed_bytes"], spec["crc32"]):
                raise AuditError("cached prose member differs from frozen config")
            if target["flags"] & (0x1 | 0x8) or target["compressed_size"] > FRAGMENT_CAP:
                raise AuditError("encrypted, descriptor, or oversized prose member is unsupported")
            absolute = outer_base + target["local_offset"]
            outer_end = outer_base + cached["outer"]["compressed_size"]
            if absolute < outer_base or absolute + 30 > outer_end:
                raise AuditError("nested prose local header lies outside STORED parent data")
            first = fetch(output, report, 1, "prose_local_fixed", opener, absolute, absolute + 29, archive_size, deadline)
            nlen, xlen = struct.unpack_from("<2H", first, 26)
            header_end = absolute + 30 + nlen + xlen - 1
            if header_end >= outer_end: raise AuditError("nested prose local header exceeds STORED parent data")
            local_raw = fetch(output, report, 2, "prose_local_name", opener, absolute, header_end, archive_size, deadline)
            data_start = absolute + local_identity(local_raw, target)
            if data_start + target["compressed_size"] > outer_base + cached["nested_eocd"]["offset"]:
                raise AuditError("nested prose payload exceeds nested parent-data span")
            packed = fetch(output, report, 3, "prose_payload", opener, data_start,
                           data_start + target["compressed_size"] - 1, archive_size, deadline)
            if target["method"] == zipfile.ZIP_STORED: body = packed
            elif target["method"] == zipfile.ZIP_DEFLATED:
                decoder = zlib.decompressobj(-zlib.MAX_WBITS); body = decoder.decompress(packed, METADATA_CAP + 1)
                if decoder.unconsumed_tail or decoder.unused_data or not decoder.eof:
                    raise AuditError("prose decompression cap exceeded or stream incomplete")
            else: raise AuditError("prose compression method is unsupported")
            if len(body) > METADATA_CAP or len(body) != target["uncompressed_size"]:
                raise AuditError("prose decompression size identity failure")
            if zlib.crc32(body) & 0xffffffff != target["crc32"]:
                raise AuditError("prose CRC identity failure")
            exclusive(output / "prose.decoded", body)
            report["metadata_member"] = {"name": target["name"], "bytes": len(body), "crc32_verified": f"{target['crc32']:08x}",
                                         "catalog_snapshot_sha256": config["catalog_snapshot"]["sha256"]}
            report["complete"] = True
            return finish(output, report, started)
        eocd_raw = fetch(output, report, 1, "root_eocd", opener, archive_size - 22, archive_size - 1, archive_size, deadline)
        eocd = parse_eocd(eocd_raw, archive_size)
        central_raw = fetch(output, report, 2, "root_central", opener, eocd["offset"], eocd["offset"] + eocd["size"] - 1, archive_size, deadline)
        root = parse_central(central_raw, eocd)
        report["root_catalog"] = root
        if action == "coordinate" and not allowed_metadata_member(metadata_member):
            raise AuditError("metadata member is not the coordinate file or an explicit README")
        target_name = metadata_member if action == "coordinate" else NESTED_CATALOG
        target = selected(root, target_name)
        if target["flags"] & (0x1 | 0x8) or target["compressed_size"] == 0xffffffff or target["uncompressed_size"] == 0xffffffff:
            raise AuditError("encrypted, descriptor, or ZIP64 target entry is unsupported")
        first = fetch(output, report, 3, "target_local_fixed", opener, target["local_offset"], target["local_offset"] + 29, archive_size, deadline)
        nlen, xlen = struct.unpack_from("<2H", first, 26)
        header_end = target["local_offset"] + 30 + nlen + xlen - 1
        local_raw = fetch(output, report, 4, "target_local_name", opener, target["local_offset"], header_end, archive_size, deadline)
        data_start = target["local_offset"] + local_identity(local_raw, target)
        if data_start + target["compressed_size"] > eocd["offset"]:
            raise AuditError("target member data exceeds parent archive")
        if action == "coordinate":
            if target["uncompressed_size"] > METADATA_CAP or target["compressed_size"] > FRAGMENT_CAP:
                raise AuditError("coordinate metadata member exceeds decompression or fragment cap")
            if config_bytes is not None and target["uncompressed_size"] != 564:
                raise AuditError("coordinate size differs from frozen config")
            packed = fetch(output, report, 5, "coordinate_payload", opener, data_start, data_start + target["compressed_size"] - 1, archive_size, deadline)
            if target["method"] == zipfile.ZIP_STORED:
                body = packed
            elif target["method"] == zipfile.ZIP_DEFLATED:
                decoder = zlib.decompressobj(-zlib.MAX_WBITS)
                body = decoder.decompress(packed, METADATA_CAP + 1)
                if decoder.unconsumed_tail or decoder.unused_data or not decoder.eof:
                    raise AuditError("coordinate decompression cap exceeded or stream incomplete")
            else:
                raise AuditError("coordinate member compression method is not supported")
            if len(body) > METADATA_CAP or len(body) != target["uncompressed_size"]:
                raise AuditError("coordinate decompression size identity failure")
            if zlib.crc32(body) & 0xffffffff != target["crc32"]:
                raise AuditError("coordinate CRC identity failure")
            exclusive(output / "coordinate.decoded", body)
            report["metadata_member"] = {"name": target["name"], "bytes": len(body), "crc32_verified": f"{target['crc32']:08x}"}
        else:
            if target["method"] != zipfile.ZIP_STORED or target["compressed_size"] != target["uncompressed_size"] or target["compressed_size"] < 22:
                raise AuditError("nested catalog archive must be STORED in parent")
            if config_bytes is not None and target["compressed_size"] != 1544921:
                raise AuditError("nested catalog size differs from frozen config")
            nested_size = target["compressed_size"]
            nested_eocd_raw = fetch(output, report, 5, "nested_eocd", opener, data_start + nested_size - 22, data_start + nested_size - 1, archive_size, deadline)
            nested_eocd = parse_eocd(nested_eocd_raw, nested_size)
            if nested_eocd["offset"] + nested_eocd["size"] > nested_size:
                raise AuditError("nested central directory exceeds STORED parent data")
            nested_central = fetch(output, report, 6, "nested_central", opener, data_start + nested_eocd["offset"], data_start + nested_eocd["offset"] + nested_eocd["size"] - 1, archive_size, deadline)
            report["nested_catalog"] = parse_central(nested_central, nested_eocd)
        report["complete"] = True
    except Exception as error:
        report["terminal_error"] = f"{type(error).__name__}: {error}"
    return finish(output, report, started)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("catalog", "coordinate", "prose"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--archive-size", type=int, default=ARCHIVE_BYTES)
    parser.add_argument("--config", type=Path, required=True, help="committed frozen config")
    parser.add_argument("--metadata-member", default=ROOT_COORDINATE,
                        help="coordinate action only: frozen coordinate file or a root-selected README")
    args = parser.parse_args(argv)
    try:
        cfg, raw = bound_config(args.config)
        if args.archive_size != cfg["source"]["archive_size_bytes"] or (args.action != "prose" and args.metadata_member != ROOT_COORDINATE):
            raise AuditError("CLI source/member differs from frozen config")
        output = args.output.absolute()
        if output.exists() or output.is_symlink() or not output.resolve().is_relative_to(ROOT / "outputs"):
            raise AuditError("output must be a new ignored path inside repository outputs")
        if any(p.is_symlink() for p in (output, *output.parents)) or subprocess.run(
            ["git", "check-ignore", "--quiet", str(output)], cwd=ROOT
        ).returncode:
            raise AuditError("output is not safely ignored")
        result = audit(args.action, args.output, args.archive_size, config_bytes=raw,
                       metadata_member=args.metadata_member, config=cfg)
    except AuditError as error:
        print(f"audit refused: {error}", file=sys.stderr)
        return 2
    return 0 if result["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
