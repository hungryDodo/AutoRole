#!/usr/bin/env python3
"""Validate the single compact AutoRole experiment/evidence JSONL index."""

from __future__ import annotations

import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
ARTIFACT_ROOTS = {".researchops", "artifacts", "data", "outputs", "runs"}
ROW_FIELDS = {
    "artifacts",
    "boundaries",
    "command",
    "commit",
    "config",
    "config_sha256",
    "contract_id",
    "date",
    "evidence_class",
    "id",
    "lifecycle",
    "raw_result",
    "raw_result_sha256",
    "related_artifacts",
    "seed",
    "seeds",
    "status",
    "summary",
}
ARTIFACT_FIELDS = {"kind", "path", "sha256", "size_bytes"}


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant: {value}")


def _reject_duplicates(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@lru_cache(maxsize=None)
def _historical_digests(relative: str) -> frozenset[str]:
    """Hash each historical blob once per path, with a single Git reader."""
    listing = subprocess.check_output(
        ["git", "rev-list", "--objects", "--all", "--", relative],
        cwd=ROOT,
        text=True,
    )
    object_ids = {
        line.split(" ", 1)[0]
        for line in listing.splitlines()
        if " " in line and line.split(" ", 1)[1] == relative
    }
    digests = set()
    with subprocess.Popen(["git", "cat-file", "--batch"], cwd=ROOT,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as git:
        assert git.stdin is not None and git.stdout is not None
        for oid in sorted(object_ids):
            git.stdin.write(oid.encode("ascii") + b"\n")
            git.stdin.flush()
            header = git.stdout.readline().split()
            if len(header) != 3 or header[:2] != [oid.encode("ascii"), b"blob"]:
                raise ValueError(f"invalid Git object for {relative}")
            remaining = int(header[2])
            digest = hashlib.sha256()
            while remaining:
                chunk = git.stdout.read(min(remaining, 1 << 20))
                if not chunk:
                    raise ValueError(f"truncated Git object for {relative}")
                digest.update(chunk)
                remaining -= len(chunk)
            if git.stdout.read(1) != b"\n":
                raise ValueError(f"invalid Git response for {relative}")
            digests.add(digest.hexdigest())
        git.stdin.close()
        if git.wait():
            raise ValueError(f"Git history read failed for {relative}")
    return frozenset(digests)


def _git_history_has_config(relative: str, expected_sha256: str) -> bool:
    return expected_sha256 in _historical_digests(relative)


def _relative_path(relative: Any, *, field: str, row_id: str) -> PurePosixPath:
    if not isinstance(relative, str) or not relative:
        raise ValueError(f"{row_id}: {field} must be a non-empty relative path")
    pure = PurePosixPath(relative)
    if pure.is_absolute() or "." in pure.parts or ".." in pure.parts:
        raise ValueError(f"{row_id}: unsafe {field}: {relative}")
    return pure


def _local_file(
    relative: str, *, field: str, row_id: str, required: bool
) -> Path | None:
    pure = _relative_path(relative, field=field, row_id=row_id)
    path = ROOT.joinpath(*pure.parts)
    if not path.exists():
        if required:
            raise ValueError(f"{row_id}: missing {field}: {relative}")
        return None
    resolved = path.resolve()
    if path.is_symlink() or not resolved.is_relative_to(ROOT) or not resolved.is_file():
        raise ValueError(f"{row_id}: unsafe {field}: {relative}")
    return path


def _artifact_identity(artifact: Any, *, row_id: str) -> tuple[str, str, int]:
    if not isinstance(artifact, dict) or set(artifact) != ARTIFACT_FIELDS:
        raise ValueError(f"{row_id}: artifact must use the compact four-field schema")
    kind = artifact["kind"]
    relative = artifact["path"]
    sha256 = artifact["sha256"]
    size_bytes = artifact["size_bytes"]
    pure = _relative_path(relative, field="artifact", row_id=row_id)
    if pure.parts[0] not in ARTIFACT_ROOTS:
        raise ValueError(f"{row_id}: artifact is outside retained evidence stores: {relative}")
    if not isinstance(kind, str) or not kind:
        raise ValueError(f"{row_id}: artifact kind is missing")
    if not isinstance(sha256, str) or not SHA256_RE.fullmatch(sha256):
        raise ValueError(f"{row_id}: artifact SHA-256 is invalid: {relative}")
    if not isinstance(size_bytes, int) or isinstance(size_bytes, bool) or size_bytes < 0:
        raise ValueError(f"{row_id}: artifact size is invalid: {relative}")
    return relative, sha256, size_bytes


def validate_index(
    index_path: Path,
    *,
    expect_rows: int | None = None,
    require_local: bool = False,
) -> dict[str, int]:
    ids: set[str] = set()
    contract_ids: set[str] = set()
    artifact_identities: dict[str, tuple[str, int]] = {}
    verified_local: set[str] = set()
    missing_local: set[str] = set()
    present_configs: set[str] = set()
    missing_configs: set[str] = set()
    rows = 0

    with index_path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                raise ValueError(f"blank index line: {line_number}")
            row = json.loads(
                line,
                object_pairs_hook=_reject_duplicates,
                parse_constant=_reject_constant,
            )
            if not isinstance(row, dict) or not set(row).issubset(ROW_FIELDS):
                raise ValueError(f"index row {line_number} does not use the compact schema")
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
            _relative_path(config, field="historical config", row_id=row_id)
            if not isinstance(config_sha, str) or not SHA256_RE.fullmatch(config_sha):
                raise ValueError(f"{row_id}: config SHA-256 is invalid")
            config_file = _local_file(
                config, field="historical config", row_id=row_id, required=False
            )
            if config_file is None:
                missing_configs.add(config)
            else:
                if _sha256(config_file) != config_sha:
                    if not _git_history_has_config(config, config_sha):
                        raise ValueError(f"{row_id}: config SHA-256 mismatch")
                    missing_configs.add(config)
                else:
                    present_configs.add(config)

            contract_id = row.get("contract_id")
            if contract_id is not None:
                if not isinstance(contract_id, str) or not contract_id:
                    raise ValueError(f"{row_id}: contract_id is invalid")
                contract_ids.add(contract_id)

            boundaries = row.get("boundaries")
            if boundaries is not None and (
                not isinstance(boundaries, dict)
                or not boundaries
                or any(not isinstance(value, bool) for value in boundaries.values())
            ):
                raise ValueError(f"{row_id}: boundaries must be a non-empty boolean map")

            artifacts = row.get("artifacts")
            if not isinstance(artifacts, list) or not artifacts:
                raise ValueError(f"{row_id}: artifacts must be a non-empty list")
            row_paths: set[str] = set()
            for artifact in artifacts:
                relative, expected_sha, expected_size = _artifact_identity(
                    artifact, row_id=row_id
                )
                if relative in row_paths:
                    raise ValueError(f"{row_id}: duplicate artifact path: {relative}")
                row_paths.add(relative)
                identity = (expected_sha, expected_size)
                if relative in artifact_identities and artifact_identities[relative] != identity:
                    raise ValueError(f"{row_id}: conflicting artifact identity: {relative}")
                artifact_identities[relative] = identity
                local = _local_file(
                    relative, field="artifact", row_id=row_id, required=require_local
                )
                if local is None:
                    missing_local.add(relative)
                else:
                    if local.stat().st_size != expected_size or _sha256(local) != expected_sha:
                        raise ValueError(f"{row_id}: artifact identity mismatch: {relative}")
                    verified_local.add(relative)

            raw_result = row.get("raw_result")
            if raw_result is not None:
                if raw_result not in row_paths:
                    raise ValueError(f"{row_id}: raw_result is not present in artifacts")
                matching = next(a for a in artifacts if a["path"] == raw_result)
                if row.get("raw_result_sha256") != matching["sha256"]:
                    raise ValueError(f"{row_id}: raw_result_sha256 mismatch")
            elif "raw_result_sha256" in row:
                raise ValueError(f"{row_id}: raw_result_sha256 has no raw_result")

            related = row.get("related_artifacts")
            if related is not None and (
                not isinstance(related, dict)
                or not related
                or any(path not in row_paths for path in related.values())
            ):
                raise ValueError(f"{row_id}: related_artifacts are not bound to the row")
            rows += 1

    if expect_rows is not None and rows != expect_rows:
        raise ValueError(f"expected {expect_rows} rows, found {rows}")
    return {
        "rows": rows,
        "unique_ids": len(ids),
        "unique_contract_ids": len(contract_ids),
        "unique_artifacts": len(artifact_identities),
        "declared_unique_artifact_bytes": sum(size for _, size in artifact_identities.values()),
        "verified_local_artifacts": len(verified_local),
        "missing_local_artifacts": len(missing_local),
        "present_historical_configs": len(present_configs),
        "git_history_configs": len(missing_configs),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=ROOT / "EXPERIMENT_INDEX.jsonl")
    parser.add_argument("--expect-rows", type=int)
    parser.add_argument(
        "--require-local",
        action="store_true",
        help="require every ignored raw evidence file to be present and hash-valid",
    )
    args = parser.parse_args()
    print(
        json.dumps(
            validate_index(
                args.index,
                expect_rows=args.expect_rows,
                require_local=args.require_local,
            ),
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
