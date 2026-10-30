"""Fail-closed audit of one fully acquired, identity-bound WEAR CSV source."""
from __future__ import annotations

import csv
import hashlib
import io
import math
import os
import re
from pathlib import Path

from autorole.data.wear_logical import WEAR_DECLARED_HEADER, validate_wear_header


_AXIS_NAMES = WEAR_DECLARED_HEADER[1:-1]
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")


def _require_expected_identity(expected_subject: int, expected_sha256: str, expected_size: int) -> None:
    if isinstance(expected_subject, bool) or not isinstance(expected_subject, int):
        raise ValueError("expected subject must be an integer")
    if not isinstance(expected_sha256, str) or not _SHA256.fullmatch(expected_sha256):
        raise ValueError("expected SHA-256 must be 64 lowercase hexadecimal characters")
    if isinstance(expected_size, bool) or not isinstance(expected_size, int) or expected_size < 0:
        raise ValueError("expected size must be a nonnegative integer")


def _signature(source) -> tuple[int, int, int, int]:
    """Return the descriptor identity fields needed to reject replacement races."""
    metadata = os.fstat(source.fileno())
    return metadata.st_dev, metadata.st_ino, metadata.st_size, metadata.st_mtime_ns


def _verified_source_identity(source, expected_sha256: str, expected_size: int,
                              initial_signature: tuple[int, int, int, int]) -> tuple[str, int]:
    """Authenticate one open descriptor before its bytes are text-decoded."""
    digest = hashlib.sha256()
    size = 0
    source.seek(0)
    while block := source.read(1024 * 1024):
        size += len(block)
        digest.update(block)
    if _signature(source) != initial_signature:
        raise ValueError("source changed while verifying identity")
    observed_sha256 = digest.hexdigest()
    if size != expected_size:
        raise ValueError(f"source size mismatch: expected {expected_size}, got {size}")
    if observed_sha256 != expected_sha256:
        raise ValueError("source SHA-256 mismatch")
    if size == 0:
        raise ValueError("source file is empty")
    source.seek(0)
    return observed_sha256, size


def audit_wear_csv(path, expected_subject: int, expected_sha256: str, expected_size: int) -> dict[str, object]:
    """Audit an already acquired WEAR CSV without inferring labels, units, or policy.

    The raw byte size and SHA-256 are fully checked before UTF-8 or CSV decoding.
    Returned values are JSON-safe scalars and mappings; no samples are retained.
    """
    _require_expected_identity(expected_subject, expected_sha256, expected_size)
    source_path = Path(os.fspath(path))
    with source_path.open("rb") as source:
        signature = _signature(source)
        observed_sha256, observed_size = _verified_source_identity(
            source, expected_sha256, expected_size, signature
        )

        minimums = {name: math.inf for name in _AXIS_NAMES}
        maximums = {name: -math.inf for name in _AXIS_NAMES}
        outside_counts = {name: 0 for name in _AXIS_NAMES}
        at_bound_counts = {name: 0 for name in _AXIS_NAMES}
        target_counts: dict[str, int] = {}
        row_count = 0
        text = io.TextIOWrapper(source, encoding="utf-8", newline="")
        try:
            reader = csv.reader(text, strict=True)
            try:
                header = next(reader)
            except StopIteration as error:
                raise ValueError("source file is empty") from error
            try:
                validate_wear_header(header)
            except ValueError as error:
                raise ValueError("invalid WEAR header") from error

            expected_id = str(expected_subject)
            for line_number, row in enumerate(reader, start=2):
                if not row:
                    raise ValueError(f"empty row at line {line_number}")
                if len(row) != len(WEAR_DECLARED_HEADER):
                    raise ValueError(f"row at line {line_number} must have 14 columns")
                if row[0] != expected_id:
                    raise ValueError(f"subject ID at line {line_number} must be exact integer {expected_id}")
                for axis_name, token in zip(_AXIS_NAMES, row[1:-1]):
                    try:
                        value = float(token)
                    except ValueError as error:
                        raise ValueError(f"axis {axis_name} at line {line_number} must be finite") from error
                    if not math.isfinite(value):
                        raise ValueError(f"axis {axis_name} at line {line_number} must be finite")
                    minimums[axis_name] = min(minimums[axis_name], value)
                    maximums[axis_name] = max(maximums[axis_name], value)
                    if abs(value) > 8.0:
                        outside_counts[axis_name] += 1
                    elif abs(value) == 8.0:
                        at_bound_counts[axis_name] += 1
                target = row[-1]
                target_counts[target] = target_counts.get(target, 0) + 1
                row_count += 1
        except UnicodeDecodeError as error:
            raise ValueError("source is not valid UTF-8") from error
        except csv.Error as error:
            raise ValueError("source has malformed CSV syntax") from error
        finally:
            text.detach()
        if _signature(source) != signature:
            raise ValueError("source changed while decoding")
        final_sha256, final_size = _verified_source_identity(
            source, expected_sha256, expected_size, signature
        )
        if final_sha256 != observed_sha256 or final_size != observed_size:
            raise ValueError("source changed during audit")

    if row_count == 0:
        raise ValueError("source is empty (no data rows)")
    return {
        "source_sha256": observed_sha256,
        "source_bytes": observed_size,
        "expected_subject": expected_subject,
        "row_count": row_count,
        "target_token_counts": target_counts,
        "axis_min_nominal_g": minimums,
        "axis_max_nominal_g": maximums,
        "axis_outside_nominal_g_counts": outside_counts,
        "axis_at_nominal_g_bound_counts": at_bound_counts,
        "units": "nominal_g_not_physical_calibration",
    }


__all__ = ["audit_wear_csv"]
