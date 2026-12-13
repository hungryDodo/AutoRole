"""Bounded ZIP metadata and resource guards shared by the retained readers.

The historical import path is used by the frozen gas transport drivers.
SensorScope-specific commands live in the historical checkout.
"""
from __future__ import annotations

import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import resource
import struct
import subprocess
import urllib.error
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[2]
FRAGMENT_CAP = 128 * 1024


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


def output_guard(output: Path) -> Path:
    output = output.absolute()
    if output.exists() or output.is_symlink() or not output.resolve().is_relative_to(ROOT / "outputs"):
        raise ValueError("output must be new and inside repository outputs")
    if any(item.is_symlink() for item in (output, *output.parents)):
        raise ValueError("output path contains a symlink")
    if subprocess.run(["git", "check-ignore", "--quiet", str(output)], cwd=ROOT).returncode:
        raise ValueError("output is not ignored")
    return output
