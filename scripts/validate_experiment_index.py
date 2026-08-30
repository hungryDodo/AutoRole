#!/usr/bin/env python3
"""Validate the single AutoRole experiment/evidence JSONL ledger."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant: {value}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _safe_file(relative: str, *, field: str, row_id: str) -> Path:
    if not relative or Path(relative).is_absolute():
        raise ValueError(f"{row_id}: {field} must be a non-empty relative path")
    path = ROOT / relative
    resolved = path.resolve()
    if path.is_symlink() or not resolved.is_relative_to(ROOT) or not resolved.is_file():
        raise ValueError(f"{row_id}: unsafe or missing {field}: {relative}")
    return path


def _validate_artifact(artifact: Any, *, row_id: str) -> tuple[str, int]:
    if not isinstance(artifact, dict):
        raise ValueError(f"{row_id}: artifact is not an object")
    kind = artifact.get("kind")
    relative = artifact.get("path")
    expected_sha = artifact.get("sha256")
    expected_size = artifact.get("size_bytes")
    if not isinstance(kind, str) or not kind:
        raise ValueError(f"{row_id}: artifact kind is missing")
    if not isinstance(relative, str):
        raise ValueError(f"{row_id}: artifact path is missing")
    if not isinstance(expected_sha, str) or not SHA256_RE.fullmatch(expected_sha):
        raise ValueError(f"{row_id}: artifact SHA-256 is invalid: {relative}")
    if not isinstance(expected_size, int) or expected_size < 0:
        raise ValueError(f"{row_id}: artifact size is invalid: {relative}")
    path = _safe_file(relative, field="artifact", row_id=row_id)
    actual_size = path.stat().st_size
    if actual_size != expected_size or _sha256(path) != expected_sha:
        raise ValueError(f"{row_id}: artifact identity mismatch: {relative}")
    return relative, actual_size


def validate_index(index_path: Path, *, expect_rows: int | None = None) -> dict[str, int]:
    ids: set[str] = set()
    artifact_paths: set[str] = set()
    contract_ids: set[str] = set()
    rows = 0
    artifact_bytes = 0
    with index_path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                raise ValueError(f"blank index line: {line_number}")
            row = json.loads(line, parse_constant=_reject_constant)
            if not isinstance(row, dict):
                raise ValueError(f"index row {line_number} is not an object")
            row_id = row.get("id")
            if not isinstance(row_id, str) or not row_id or row_id in ids:
                raise ValueError(f"invalid or duplicate id on line {line_number}: {row_id}")
            ids.add(row_id)
            for field in ("evidence_class", "lifecycle", "status", "summary"):
                if not isinstance(row.get(field), str) or not row[field]:
                    raise ValueError(f"{row_id}: required field {field} is missing")
            date = row.get("date")
            if date is not None and (
                not isinstance(date, str)
                or re.fullmatch(r"\d{4}-\d{2}-\d{2}", date) is None
            ):
                raise ValueError(f"{row_id}: date is not ISO YYYY-MM-DD or null")
            config = row.get("config")
            config_sha = row.get("config_sha256")
            if not isinstance(config, str) or not isinstance(config_sha, str):
                raise ValueError(f"{row_id}: config identity is missing")
            if "terminal_namespace_registry_v" in config:
                raise ValueError(f"{row_id}: chained registry cannot be an experiment config")
            config_path = _safe_file(config, field="config", row_id=row_id)
            if _sha256(config_path) != config_sha:
                raise ValueError(f"{row_id}: config SHA-256 mismatch")
            contract_id = row.get("contract_id")
            if contract_id is not None:
                if not isinstance(contract_id, str) or not contract_id:
                    raise ValueError(f"{row_id}: contract_id is invalid")
                contract_ids.add(contract_id)
            artifacts = row.get("artifacts")
            if not isinstance(artifacts, list) or not artifacts:
                raise ValueError(f"{row_id}: artifacts must be a non-empty list")
            row_paths: set[str] = set()
            for artifact in artifacts:
                relative, size = _validate_artifact(artifact, row_id=row_id)
                if relative in row_paths:
                    raise ValueError(f"{row_id}: duplicate artifact path: {relative}")
                row_paths.add(relative)
                artifact_paths.add(relative)
                artifact_bytes += size
            raw_result = row.get("raw_result")
            if raw_result is not None:
                if raw_result not in row_paths:
                    raise ValueError(f"{row_id}: raw_result is not present in artifacts")
                raw_sha = row.get("raw_result_sha256")
                matching = [a for a in artifacts if a["path"] == raw_result]
                if raw_sha != matching[0]["sha256"]:
                    raise ValueError(f"{row_id}: raw_result_sha256 mismatch")
            rows += 1
    if expect_rows is not None and rows != expect_rows:
        raise ValueError(f"expected {expect_rows} rows, found {rows}")
    return {
        "rows": rows,
        "unique_ids": len(ids),
        "unique_contract_ids": len(contract_ids),
        "unique_artifacts": len(artifact_paths),
        "verified_artifact_bytes_with_references": artifact_bytes,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=ROOT / "EXPERIMENT_INDEX.jsonl")
    parser.add_argument("--expect-rows", type=int)
    args = parser.parse_args()
    print(json.dumps(validate_index(args.index, expect_rows=args.expect_rows), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
