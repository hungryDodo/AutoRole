from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import tempfile
from typing import Any

from autorole.experiment.evidence_git import git_path_state
from autorole.experiment.evidence_policy import (
    ALLOW_CLAIMS,
    CANONICAL_SCHEMA_SHA256,
    CANONICAL_SEED_RECORD_SHA256,
    DENY_CLAIMS,
    EVIDENCE_ID,
    LOCAL_STATES,
    MAX_JSON_BYTES,
    MAX_LIST_ITEMS,
    MAX_PATH_LENGTH,
    MAX_RECORDS,
    MAX_TRACKED_ARTIFACT_BYTES,
    RECOVERABILITY_STATES,
    REGISTRY_ID,
    REQUIRED_DENIALS,
    RETENTION_STATES,
    SCHEMA_ID,
    SENSITIVE_PATH_PARTS,
    SENSITIVE_TRACKED_SUFFIXES,
    SHA256,
    STATUS_TRANSITIONS,
    TOKEN,
)


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SCHEMA = ROOT / "configs/evidence/registry.schema.json"
DEFAULT_REGISTRY = ROOT / "configs/evidence/registry.json"


class EvidenceRegistryError(ValueError):
    """Raised when registry evidence is ambiguous or violates its contract."""


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise EvidenceRegistryError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _load_json(path: str | Path) -> Any:
    path = Path(path)
    try:
        if path.stat().st_size > MAX_JSON_BYTES:
            raise EvidenceRegistryError(f"JSON exceeds {MAX_JSON_BYTES} bytes: {path}")
        return json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=_reject_duplicate_keys,
        )
    except EvidenceRegistryError:
        raise
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise EvidenceRegistryError(f"cannot load JSON {path}: {error}") from error


def _semantic_sha256(value: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _require_mapping(value: Any, context: str, keys: set[str]) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise EvidenceRegistryError(f"{context} must be an object")
    actual = set(value)
    if actual != keys:
        raise EvidenceRegistryError(
            f"{context} keys must be {sorted(keys)}; got {sorted(actual)}"
        )
    return value


def _require_string(value: Any, context: str, pattern: re.Pattern[str] | None = None) -> str:
    if not isinstance(value, str) or not value:
        raise EvidenceRegistryError(f"{context} must be a non-empty string")
    if pattern is not None and pattern.fullmatch(value) is None:
        raise EvidenceRegistryError(f"{context} has invalid format: {value!r}")
    return value


def _require_sha256(value: Any, context: str) -> str:
    return _require_string(value, context, SHA256)


def _require_list(value: Any, context: str, *, nonempty: bool) -> list[Any]:
    if not isinstance(value, list) or (nonempty and not value):
        qualifier = "non-empty " if nonempty else ""
        raise EvidenceRegistryError(f"{context} must be a {qualifier}list")
    return value


def _require_unique_strings(
    value: Any,
    context: str,
    *,
    pattern: re.Pattern[str],
    nonempty: bool,
) -> list[str]:
    rows = _require_list(value, context, nonempty=nonempty)
    if len(rows) > MAX_LIST_ITEMS:
        raise EvidenceRegistryError(f"{context} exceeds {MAX_LIST_ITEMS} items")
    strings = [_require_string(row, f"{context} item", pattern) for row in rows]
    if len(strings) != len(set(strings)):
        raise EvidenceRegistryError(f"{context} contains duplicates")
    return strings


def _require_relative_path(value: Any, context: str, *, nullable: bool) -> str | None:
    if value is None and nullable:
        return None
    text = _require_string(value, context)
    if len(text) > MAX_PATH_LENGTH:
        raise EvidenceRegistryError(f"{context} path exceeds {MAX_PATH_LENGTH} characters")
    if any(ord(character) < 32 or ord(character) == 127 for character in text):
        raise EvidenceRegistryError(f"{context} contains control characters")
    if "\\" in text:
        raise EvidenceRegistryError(f"{context} must use POSIX separators")
    path = PurePosixPath(text)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in text.split("/")):
        raise EvidenceRegistryError(f"{context} must be a contained relative path")
    return text


def _validate_schema(schema: Any) -> Mapping[str, Any]:
    if not isinstance(schema, Mapping) or schema.get("$id") != SCHEMA_ID:
        raise EvidenceRegistryError(f"registry schema $id must be {SCHEMA_ID!r}")
    if _semantic_sha256(schema) != CANONICAL_SCHEMA_SHA256:
        raise EvidenceRegistryError("registry schema differs from canonical policy")
    return schema


def load_schema(path: str | Path = DEFAULT_SCHEMA) -> Mapping[str, Any]:
    return _validate_schema(_load_json(path))


def _validate_claims(value: Any, context: str, *, require_global_denials: bool) -> None:
    claims = _require_mapping(value, context, {"allow", "deny"})
    allowed = set(
        _require_unique_strings(
            claims["allow"], f"{context}.allow", pattern=TOKEN, nonempty=True
        )
    )
    denied = set(
        _require_unique_strings(
            claims["deny"], f"{context}.deny", pattern=TOKEN, nonempty=True
        )
    )
    if allowed & denied:
        raise EvidenceRegistryError(f"{context} allow and deny scopes overlap")
    unknown_allowed = allowed - ALLOW_CLAIMS
    unknown_denied = denied - DENY_CLAIMS
    if unknown_allowed or unknown_denied:
        raise EvidenceRegistryError(
            f"{context} contains unknown claim tokens: "
            f"allow={sorted(unknown_allowed)}, deny={sorted(unknown_denied)}"
        )
    if require_global_denials and not REQUIRED_DENIALS <= denied:
        missing = sorted(REQUIRED_DENIALS - denied)
        raise EvidenceRegistryError(f"{context}.deny is missing global denials: {missing}")


def _validate_record(record: Any, index: int) -> None:
    context = f"records[{index}]"
    row = _require_mapping(
        record,
        context,
        {
            "id",
            "title",
            "status",
            "supersedes",
            "artifact",
            "retention",
            "local",
            "claims",
            "paper_eligibility",
        },
    )
    _require_string(row["id"], f"{context}.id", EVIDENCE_ID)
    title = _require_string(row["title"], f"{context}.title")
    if len(title) > 160:
        raise EvidenceRegistryError(f"{context}.title exceeds 160 characters")
    status = _require_string(row["status"], f"{context}.status")
    if status not in STATUS_TRANSITIONS:
        raise EvidenceRegistryError(f"{context}.status is not recognized")
    _require_unique_strings(
        row["supersedes"], f"{context}.supersedes", pattern=EVIDENCE_ID, nonempty=False
    )

    artifact = _require_mapping(
        row["artifact"],
        f"{context}.artifact",
        {"path", "sha256", "source_report_snapshot_sha256"},
    )
    artifact_path = _require_relative_path(
        artifact["path"], f"{context}.artifact.path", nullable=True
    )
    artifact_sha = _require_sha256(artifact["sha256"], f"{context}.artifact.sha256")
    if artifact["source_report_snapshot_sha256"] is not None:
        raise EvidenceRegistryError(
            f"{context}.artifact source report snapshot is unavailable in schema v1"
        )

    retention = _require_mapping(
        row["retention"],
        f"{context}.retention",
        {"state", "recoverability", "tombstone_path"},
    )
    retention_state = _require_string(retention["state"], f"{context}.retention.state")
    if retention_state not in RETENTION_STATES:
        raise EvidenceRegistryError(f"{context}.retention.state is not recognized")
    recoverability = _require_string(
        retention["recoverability"], f"{context}.retention.recoverability"
    )
    if recoverability not in RECOVERABILITY_STATES:
        raise EvidenceRegistryError(f"{context}.retention.recoverability is not recognized")
    tombstone = _require_relative_path(
        retention["tombstone_path"], f"{context}.retention.tombstone_path", nullable=True
    )
    for evidence_path in (artifact_path, tombstone):
        if evidence_path is None:
            continue
        parts = {part.lower() for part in PurePosixPath(evidence_path).parts}
        suffix = PurePosixPath(evidence_path).suffix.lower()
        if parts & SENSITIVE_PATH_PARTS or suffix in SENSITIVE_TRACKED_SUFFIXES:
            raise EvidenceRegistryError(
                f"{context} paths may not reference sensitive or bulky data"
            )

    local = _require_mapping(
        row["local"], f"{context}.local", {"state", "observed_sha256"}
    )
    local_state = _require_string(local["state"], f"{context}.local.state")
    if local_state not in LOCAL_STATES:
        raise EvidenceRegistryError(f"{context}.local.state is not recognized")
    observed = local["observed_sha256"]
    if observed is not None:
        observed = _require_sha256(observed, f"{context}.local.observed_sha256")

    if local["state"] in {"missing", "not_checked"} and observed is not None:
        raise EvidenceRegistryError(f"{context}.local observed hash must be null")
    if local["state"] == "present_hash_verified" and observed != artifact_sha:
        raise EvidenceRegistryError(f"{context}.local verified hash must equal artifact hash")
    if local["state"] == "hash_mismatch" and (observed is None or observed == artifact_sha):
        raise EvidenceRegistryError(f"{context}.local hash_mismatch needs a different observed hash")
    if artifact_path is None and local["state"] in {"present_hash_verified", "hash_mismatch"}:
        raise EvidenceRegistryError(f"{context}.local cannot describe a present artifact without a path")

    if retention_state == "tracked":
        if (
            artifact_path is None
            or recoverability != "fresh_clone"
            or tombstone is not None
            or local["state"] != "present_hash_verified"
        ):
            raise EvidenceRegistryError(
                f"{context}.retention tracked requires a verified fresh-clone artifact"
            )
    elif retention_state == "local_ignored":
        if artifact_path is None or recoverability != "local_only" or tombstone is not None:
            raise EvidenceRegistryError(
                f"{context}.retention local_ignored requires a local-only artifact path"
            )
    elif retention_state == "external_archive":
        if recoverability != "external_required" or tombstone is not None:
            raise EvidenceRegistryError(
                f"{context}.retention external_archive requires external recovery"
            )
    elif retention_state == "deleted_with_tombstone":
        if (
            artifact_path is not None
            or tombstone is None
            or recoverability != "fresh_clone"
            or local["state"] != "missing"
        ):
            raise EvidenceRegistryError(
                f"{context}.retention deleted_with_tombstone requires a fresh-clone tombstone"
            )
    elif retention_state == "deleted_after_diagnosis":
        if (
            artifact_path is not None
            or tombstone is not None
            or recoverability != "not_recoverable"
            or local["state"] != "missing"
        ):
            raise EvidenceRegistryError(
                f"{context}.retention deleted diagnosis is not recoverable"
            )
    elif retention_state == "metadata_only":
        if (
            artifact_path is not None
            or tombstone is not None
            or recoverability not in {"external_required", "not_recoverable"}
            or local["state"] not in {"missing", "not_checked"}
        ):
            raise EvidenceRegistryError(
                f"{context}.retention metadata_only cannot claim a local artifact"
            )

    _validate_claims(row["claims"], f"{context}.claims", require_global_denials=True)
    paper = _require_mapping(
        row["paper_eligibility"],
        f"{context}.paper_eligibility",
        {"status", "authority_sha256"},
    )
    if paper["status"] != "not_assessed" or paper["authority_sha256"] is not None:
        raise EvidenceRegistryError(
            f"{context}.paper_eligibility must remain not_assessed without authority in schema v1"
        )


def validate_registry(payload: Any, schema: Mapping[str, Any] | None = None) -> None:
    if schema is None:
        load_schema()
    else:
        _validate_schema(schema)
    registry = _require_mapping(
        payload, "registry", {"schema", "registry_id", "claim_policy", "records"}
    )
    if registry["schema"] != SCHEMA_ID:
        raise EvidenceRegistryError(f"registry.schema must be {SCHEMA_ID!r}")
    if registry["registry_id"] != REGISTRY_ID:
        raise EvidenceRegistryError(f"registry.registry_id must be {REGISTRY_ID!r}")
    _validate_claims(registry["claim_policy"], "registry.claim_policy", require_global_denials=True)
    if registry["claim_policy"]["allow"] != ["evidence_governance"]:
        raise EvidenceRegistryError("registry.claim_policy.allow must contain only evidence_governance")
    if set(registry["claim_policy"]["deny"]) != REQUIRED_DENIALS:
        raise EvidenceRegistryError("registry.claim_policy.deny must equal the canonical denials")

    records = _require_list(registry["records"], "registry.records", nonempty=True)
    if len(records) > MAX_RECORDS:
        raise EvidenceRegistryError(f"registry.records exceeds {MAX_RECORDS} entries")
    ids: dict[str, Mapping[str, Any]] = {}
    artifact_hashes: dict[str, str] = {}
    artifact_paths: dict[str, str] = {}
    for index, record in enumerate(records):
        _validate_record(record, index)
        record_id = record["id"]
        if record_id in ids:
            raise EvidenceRegistryError(f"duplicate evidence id: {record_id}")
        pinned = CANONICAL_SEED_RECORD_SHA256.get(record_id)
        if pinned is not None and _semantic_sha256(record) != pinned:
            raise EvidenceRegistryError(f"canonical seed {record_id} was modified")
        artifact_sha = record["artifact"]["sha256"]
        predecessor_for_hash = artifact_hashes.get(artifact_sha)
        artifact_path = record["artifact"]["path"]
        predecessor_for_path = artifact_paths.get(artifact_path) if artifact_path else None
        implicit_predecessors = {
            predecessor
            for predecessor in (predecessor_for_hash, predecessor_for_path)
            if predecessor is not None
        }
        if not implicit_predecessors <= set(record["supersedes"]):
            raise EvidenceRegistryError(
                f"{record_id} reuses an artifact identity without explicit supersession"
            )
        for predecessor_id in record["supersedes"]:
            predecessor = ids.get(predecessor_id)
            if predecessor is None:
                raise EvidenceRegistryError(
                    f"{record_id} supersedes unknown or later evidence id {predecessor_id}"
                )
            transition = (predecessor["status"], record["status"])
            if record["status"] not in STATUS_TRANSITIONS[predecessor["status"]]:
                raise EvidenceRegistryError(
                    f"forbidden status transition {transition[0]} -> {transition[1]}"
                )
        ids[record_id] = record
        artifact_hashes[artifact_sha] = record_id
        if artifact_path is not None:
            artifact_paths[artifact_path] = record_id
    missing_seeds = sorted(set(CANONICAL_SEED_RECORD_SHA256) - set(ids))
    if missing_seeds:
        raise EvidenceRegistryError(f"canonical seed records are missing: {missing_seeds}")
    canonical_order = list(CANONICAL_SEED_RECORD_SHA256)
    if [record["id"] for record in records[: len(canonical_order)]] != canonical_order:
        raise EvidenceRegistryError("canonical seed records must remain the registry prefix")


def load_registry(
    path: str | Path = DEFAULT_REGISTRY,
    *,
    schema_path: str | Path = DEFAULT_SCHEMA,
) -> dict[str, Any]:
    schema = load_schema(schema_path)
    payload = _load_json(path)
    validate_registry(payload, schema)
    return dict(payload)


def load_record(path: str | Path) -> dict[str, Any]:
    payload = _load_json(path)
    if not isinstance(payload, Mapping):
        raise EvidenceRegistryError("record JSON must contain one object")
    return dict(payload)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_local_artifact(
    record: Mapping[str, Any],
    *,
    workspace_root: str | Path,
) -> dict[str, str | None]:
    artifact = record.get("artifact")
    if not isinstance(artifact, Mapping):
        raise EvidenceRegistryError("record.artifact must be an object")
    relative = artifact.get("path")
    if relative is None:
        return {"state": "missing", "observed_sha256": None}
    relative = _require_relative_path(relative, "record.artifact.path", nullable=False)
    expected = _require_sha256(artifact.get("sha256"), "record.artifact.sha256")

    root = Path(workspace_root).resolve()
    unresolved = root / relative
    current = root
    for part in PurePosixPath(relative).parts:
        current /= part
        if current.is_symlink():
            raise EvidenceRegistryError(f"artifact path may not traverse a symlink: {relative}")
    candidate = unresolved.resolve()
    try:
        candidate.relative_to(root)
    except ValueError as error:
        raise EvidenceRegistryError("artifact path escapes workspace root") from error
    if not candidate.exists():
        return {"state": "missing", "observed_sha256": None}
    if not candidate.is_file():
        raise EvidenceRegistryError(f"artifact path is not a regular file: {relative}")
    observed = _sha256_file(candidate)
    state = "present_hash_verified" if observed == expected else "hash_mismatch"
    return {"state": state, "observed_sha256": observed}


def audit_local_artifacts(
    payload: Mapping[str, Any],
    *,
    workspace_root: str | Path,
) -> list[dict[str, Any]]:
    validate_registry(payload)
    audit = []
    for record in payload["records"]:
        actual = inspect_local_artifact(record, workspace_root=workspace_root)
        declared = record["local"]
        declaration_matches = declared["state"] == "not_checked" or declared == actual
        retention = record["retention"]
        checked_path = (
            retention["tombstone_path"]
            if retention["state"] == "deleted_with_tombstone"
            else record["artifact"]["path"]
        )
        git_state = git_path_state(checked_path, workspace_root=workspace_root)
        expected_git_state = {
            "tracked": "tracked",
            "local_ignored": "ignored",
            "deleted_with_tombstone": "tracked",
        }.get(retention["state"], "not_applicable")
        retention_matches = (
            expected_git_state == "not_applicable" or git_state == expected_git_state
        )
        size_bytes = None
        compact = True
        if record["artifact"]["path"] is not None and actual["state"] != "missing":
            candidate = Path(workspace_root).resolve() / record["artifact"]["path"]
            size_bytes = candidate.stat().st_size
            if retention["state"] == "tracked":
                compact = size_bytes <= MAX_TRACKED_ARTIFACT_BYTES
        audit.append(
            {
                "id": record["id"],
                "declared": declared,
                "actual": actual,
                "declaration_matches": declaration_matches,
                "git_state": git_state,
                "retention_matches": retention_matches,
                "size_bytes": size_bytes,
                "compact": compact,
                "usable": actual["state"] == "present_hash_verified",
            }
        )
    return audit


def local_audit_passed(audit: list[Mapping[str, Any]]) -> bool:
    return all(
        row["declaration_matches"]
        and row["actual"]["state"] != "hash_mismatch"
        and row["retention_matches"]
        and row["compact"]
        for row in audit
    )


def _canonical_bytes(payload: Mapping[str, Any]) -> bytes:
    return (json.dumps(payload, indent=2, sort_keys=False) + "\n").encode("utf-8")


def add_record_once(
    registry_path: str | Path,
    record: Mapping[str, Any],
    *,
    schema_path: str | Path = DEFAULT_SCHEMA,
    dry_run: bool = False,
    workspace_root: str | Path | None = None,
) -> dict[str, Any]:
    if not isinstance(record, Mapping):
        raise EvidenceRegistryError("record must be an object")
    registry_path = Path(registry_path)
    lock_path = registry_path.with_name(f".{registry_path.name}.lock")
    try:
        lock_fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as error:
        raise EvidenceRegistryError(f"registry update already in progress: {lock_path}") from error

    temporary: Path | None = None
    try:
        os.close(lock_fd)
        original = registry_path.read_bytes()
        payload = load_registry(registry_path, schema_path=schema_path)
        if any(existing["id"] == record.get("id") for existing in payload["records"]):
            raise EvidenceRegistryError(f"duplicate evidence id: {record.get('id')}")
        updated = {**payload, "records": [*payload["records"], dict(record)]}
        validate_registry(updated, load_schema(schema_path))
        if workspace_root is not None:
            audit = audit_local_artifacts(updated, workspace_root=workspace_root)
            if not local_audit_passed(audit):
                raise EvidenceRegistryError("registry local/Git retention audit failed")
        if dry_run:
            return updated
        if registry_path.read_bytes() != original:
            raise EvidenceRegistryError("registry changed during create-once update")

        registry_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=registry_path.parent, prefix=f".{registry_path.name}.", delete=False
        ) as handle:
            temporary = Path(handle.name)
            handle.write(_canonical_bytes(updated))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, registry_path)
        temporary = None
        return updated
    except OSError as error:
        raise EvidenceRegistryError(f"cannot update registry {registry_path}: {error}") from error
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        lock_path.unlink(missing_ok=True)
