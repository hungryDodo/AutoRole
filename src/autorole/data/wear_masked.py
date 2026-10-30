"""Fail-closed WEAR export preparation with per-node source-validity masking."""
from __future__ import annotations

import csv
import hashlib
import io
import math
import os
import re
import struct
import subprocess
from contextlib import ExitStack, closing
from pathlib import Path

import numpy as np

from autorole.data.wear_logical import CausalAccelFrontend, WEAR_DECLARED_HEADER, quantize_raw_g, validate_wear_header
from autorole.data.wear_perception import LABELS, MODES, NODES
from autorole.utils.provenance import file_evidence, write_exclusive_json


_AXES = WEAR_DECLARED_HEADER[1:-1]
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")


def _identity_args(subject: int, sha256: str, size: int) -> None:
    if isinstance(subject, bool) or not isinstance(subject, int):
        raise ValueError("expected subject must be an integer")
    if not isinstance(sha256, str) or not _SHA256.fullmatch(sha256):
        raise ValueError("expected SHA-256 must be 64 lowercase hexadecimal characters")
    if isinstance(size, bool) or not isinstance(size, int) or size < 0:
        raise ValueError("expected size must be a nonnegative integer")


def _signature(source) -> tuple[int, int, int, int]:
    stat = os.fstat(source.fileno())
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def _verify(source, sha256: str, size: int, signature: tuple[int, int, int, int]) -> None:
    digest = hashlib.sha256()
    observed_size = 0
    source.seek(0)
    while block := source.read(1024 * 1024):
        observed_size += len(block)
        digest.update(block)
    if _signature(source) != signature:
        raise ValueError("source changed while verifying identity")
    if observed_size != size:
        raise ValueError(f"source size mismatch: expected {size}, got {observed_size}")
    if digest.hexdigest() != sha256:
        raise ValueError("source SHA-256 mismatch")
    if not observed_size:
        raise ValueError("source file is empty")
    source.seek(0)


def _triple(row: list[str], node_index: int, line: int) -> tuple[bool, tuple[float, float, float] | None]:
    values = tuple(row[1 + node_index * 3:4 + node_index * 3])
    if values == ("", "", ""):
        return False, None
    if any(value == "" or value.strip() == "" for value in values):
        raise ValueError(f"node {NODES[node_index]} at line {line} is not an exact empty or finite triple")
    try:
        parsed = tuple(float(value) for value in values)
    except ValueError as error:
        raise ValueError(f"node {NODES[node_index]} at line {line} has malformed axes") from error
    if not all(math.isfinite(value) for value in parsed):
        raise ValueError(f"node {NODES[node_index]} at line {line} must be finite")
    return True, parsed


def _rows(source, subject: int):
    text = io.TextIOWrapper(source, encoding="utf-8", newline="")
    try:
        reader = csv.reader(text, strict=True)
        try:
            validate_wear_header(next(reader))
        except StopIteration as error:
            raise ValueError("source file is empty") from error
        except ValueError as error:
            raise ValueError("invalid WEAR header") from error
        for line, row in enumerate(reader, 2):
            if not row:
                raise ValueError(f"empty row at line {line}")
            if len(row) != len(WEAR_DECLARED_HEADER):
                raise ValueError(f"row at line {line} must have 14 columns")
            if row[0] != str(subject):
                raise ValueError(f"subject ID at line {line} must be exact integer {subject}")
            yield line, row
    except UnicodeDecodeError as error:
        raise ValueError("source is not valid UTF-8") from error
    except csv.Error as error:
        raise ValueError("source has malformed CSV syntax") from error
    finally:
        text.detach()


def audit_masked_csv(path, subject: int, sha256: str, size: int) -> dict[str, object]:
    """Authenticate and audit one export, allowing only whole empty node triples."""
    _identity_args(subject, sha256, size)
    with Path(os.fspath(path)).open("rb") as source:
        signature = _signature(source)
        _verify(source, sha256, size, signature)
        finite = {axis: 0 for axis in _AXES}
        empty = {axis: 0 for axis in _AXES}
        valid = {node: 0 for node in NODES}
        missing = {node: 0 for node in NODES}
        targets: dict[str, int] = {}
        count = 0
        for line, row in _rows(source, subject):
            for index, node in enumerate(NODES):
                present, _ = _triple(row, index, line)
                axes = _AXES[index * 3:index * 3 + 3]
                if present:
                    valid[node] += 1
                    for axis in axes:
                        finite[axis] += 1
                else:
                    missing[node] += 1
                    for axis in axes:
                        empty[axis] += 1
            targets[row[-1]] = targets.get(row[-1], 0) + 1
            count += 1
        if not count:
            raise ValueError("source is empty (no data rows)")
        if _signature(source) != signature:
            raise ValueError("source changed while decoding")
        _verify(source, sha256, size, signature)
    return {"source_sha256": sha256, "source_bytes": size, "expected_subject": subject,
            "row_count": count, "target_token_counts": targets, "axis_finite_counts": finite,
            "axis_empty_counts": empty, "node_valid_counts": valid, "node_empty_counts": missing}


def _mode(mode: str) -> None:
    if mode not in MODES:
        raise ValueError("mode must be FULL or CHEAP")


def _event_flags(tick: int, mode: str, observed: bool) -> int:
    local = tick % 10000
    attempted = mode == "FULL" or local % 10 == 9
    return (4 if attempted else 0) | (1 if attempted and observed else 0) | (2 if local == 0 else 0)


def readout_reference_masked(packed, mode: str) -> tuple[bytes, bytes]:
    """Python oracle for masked records: OBS=1, RESET=2, ATTEMPT=4."""
    _mode(mode)
    if not isinstance(packed, (bytes, bytearray)) or len(packed) % 4:
        raise ValueError("complete four-byte events required")
    frontend, trace = CausalAccelFrontend(), bytearray()
    attempts = invalid = readouts = 0
    rows = len(packed) // 4
    for tick in range(rows):
        flags = packed[tick * 4]
        local = tick % 10000
        scheduled = (4 if mode == "FULL" or local % 10 == 9 else 0) | (2 if local == 0 else 0)
        if flags & ~7 or (flags & ~1) != scheduled or (flags & 1 and not flags & 4):
            raise ValueError("event flags differ from frozen schedule")
        observed = bool(flags & 1)
        if flags & 4:
            attempts += 1
            invalid += not observed
        codes = struct.unpack_from("bbb", packed, tick * 4 + 1) if observed else (0, 0, 0)
        frontend.step(local, codes, observed=observed, reset=bool(flags & 2))
        if local >= 99 and (local - 99) % 50 == 0:
            trace += bytes(value & 255 for value in frontend.features())
            trace += frontend.snapshot() + struct.pack("<6Q", *frontend.costs)
            readouts += 1
    return bytes(trace), struct.pack("<10Q", *frontend.costs, rows, readouts, attempts, invalid)


def prepare_masked_file(path, subject: int, sha256: str, size: int, out, binary) -> dict[str, object]:
    """Create all node/mode records while keeping unavailable triples out of state."""
    source, destination, executable = Path(path), Path(out), Path(binary)
    audit = audit_masked_csv(source, subject, sha256, size)
    unknown = set(audit["target_token_counts"]) - set(LABELS)
    if unknown:
        raise ValueError("unknown literal target tokens; no relabeling allowed")
    destination.mkdir(parents=True, exist_ok=False)
    result: dict[str, object] = {"complete": False, "subject": subject, "source_audit": audit,
                                 "frontend_binary": file_evidence(executable)}
    try:
        targets: list[int] = []
        global_rows: list[int] = []
        label_ids = {label: index for index, label in enumerate(LABELS)}
        with source.open("rb") as raw, ExitStack() as stack:
            signature = _signature(raw)
            _verify(raw, sha256, size, signature)
            streams = {(mode_index, node_index): stack.enter_context(
                (destination / f"m{mode_index}_n{node_index}.events").open("xb"))
                for mode_index in range(2) for node_index in range(4)}
            for tick, (line, row) in enumerate(_rows(raw, subject)):
                triples = [_triple(row, node, line) for node in range(4)]
                for mode_index, mode in enumerate(MODES):
                    attempted = mode == "FULL" or tick % 10000 % 10 == 9
                    for node_index, (valid, values) in enumerate(triples):
                        observed = attempted and valid
                        flags = _event_flags(tick, mode, observed)
                        codes = tuple(quantize_raw_g(value) for value in values) if observed else (0, 0, 0)
                        streams[mode_index, node_index].write(bytes([flags]) + struct.pack("bbb", *codes))
                if tick % 10000 >= 99 and (tick % 10000 - 99) % 50 == 0:
                    global_rows.append(tick)
                    targets.append(label_ids[row[-1]])
            if _signature(raw) != signature:
                raise ValueError("source changed while decoding")
            _verify(raw, sha256, size, signature)
        rows, readouts = audit["row_count"], len(global_rows)
        q = np.empty((readouts, 2, 4, 18), dtype=np.int8)
        tails = np.empty((2, 4, 10), dtype=np.uint64)
        record = np.dtype([("q", "i1", (18,)), ("state", "u1", (402,)), ("cost", "<u8", (6,))])
        for mode_index, mode in enumerate(MODES):
            for node_index in range(4):
                prefix = destination / f"m{mode_index}_n{node_index}"
                subprocess.run([str(executable), str(prefix) + ".events", str(prefix) + ".trace",
                                str(prefix) + ".tail", mode], check=True, timeout=10)
                if (Path(str(prefix) + ".trace").stat().st_size != readouts * 468
                        or Path(str(prefix) + ".tail").stat().st_size != 80
                        or Path(str(prefix) + ".events").stat().st_size != rows * 4):
                    raise ValueError("C output or input byte length mismatch")
                records = np.fromfile(str(prefix) + ".trace", dtype=record)
                tail = struct.unpack("<10Q", Path(str(prefix) + ".tail").read_bytes())
                if len(records) != readouts or tail[6:8] != (rows, readouts):
                    raise ValueError("C readout count differs from target clock")
                flags = np.fromfile(str(prefix) + ".events", dtype=np.uint8).reshape(rows, 4)[:, 0]
                ticks = np.arange(rows, dtype=np.int64)
                attempts = np.ones(rows, dtype=bool) if mode == "FULL" else ticks % 10 == 9
                scheduled = attempts.astype(np.uint8) * 4 + (ticks % 10000 == 0).astype(np.uint8) * 2
                if np.any((flags & 254) != scheduled) or np.any((flags & 1 != 0) & ~attempts):
                    raise ValueError("event schedule differs from frozen acquisition attempts")
                observed = flags & 1
                prefix_valid = np.concatenate((np.zeros(1, dtype=np.uint64), np.cumsum(observed, dtype=np.uint64)))
                indices = np.asarray(global_rows, dtype=np.int64)
                window_valid = prefix_valid[indices + 1] - prefix_valid[indices - 99]
                squares = 3 * np.cumsum(window_valid, dtype=np.uint64)
                pairs = 3 * np.cumsum(np.maximum(window_valid.astype(np.int64) - 1, 0), dtype=np.uint64)
                expected_cost = np.column_stack((prefix_valid[indices + 1], 4 * (indices + 1),
                    402 * (2 + indices // 10000), 100 * np.arange(1, readouts + 1), squares, pairs)).astype(np.uint64)
                if not np.array_equal(records["cost"], expected_cost):
                    raise ValueError("C readout cost counters differ from events")
                expected_coverage = (254 * window_valid + 100) // 200
                if not np.array_equal(records["q"][:, 15], expected_coverage):
                    raise ValueError("C coverage differs from paid valid observations")
                total_valid = int(prefix_valid[-1]); total_attempts = int(attempts.sum())
                expected_tail = (total_valid, 4 * rows, 402 * (1 + (rows + 9999) // 10000),
                    100 * readouts, int(squares[-1]) if readouts else 0, int(pairs[-1]) if readouts else 0,
                    rows, readouts, total_attempts, total_attempts - total_valid)
                if tail != expected_tail:
                    raise ValueError("C complete-tail counters differ from events and attempts")
                q[:, mode_index, node_index] = records["q"]
                tails[mode_index, node_index] = tail
        current = file_evidence(source)
        if current["sha256"] != sha256 or current["size_bytes"] != size:
            raise ValueError("source path changed while preparing events")
        with (destination / "features.npz").open("xb") as stream:
            np.savez_compressed(stream, q=q, y=np.asarray(targets, dtype=np.int16),
                                global_rows=np.asarray(global_rows, dtype=np.int64), tail_counts=tails)
        result.update(complete=True, rows=rows, readouts=readouts, features=file_evidence(destination / "features.npz"),
                      no_label_orID_actor_fields=True)
    except Exception as error:
        result["terminal_error"] = f"{type(error).__name__}: {error}"
        write_exclusive_json(destination / "result.json", result)
        raise
    write_exclusive_json(destination / "result.json", result)
    return result


__all__ = ["audit_masked_csv", "prepare_masked_file", "readout_reference_masked"]
