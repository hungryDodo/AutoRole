"""Fail-closed retention checks for large analyzed PPK2 raw captures."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Sequence


@dataclass(frozen=True)
class RawPruneCandidate:
    run_dir: str
    raw_path: str
    analysis_path: str
    raw_bytes: int
    raw_sha256: str

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def _load_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read valid JSON from {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object in {path}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _analysis_path(run_dir: Path) -> Path:
    candidates = (run_dir / "role_energy.json", run_dir / "summary.json")
    found = [path for path in candidates if path.is_file()]
    if len(found) != 1:
        raise ValueError(
            f"{run_dir} must contain exactly one role_energy.json or summary.json"
        )
    return found[0]


def validate_raw_prune_candidate(run_dir: str | Path) -> RawPruneCandidate:
    """Prove that a raw capture has a complete, hash-matched derived analysis."""
    directory = Path(run_dir)
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError(f"capture directory is missing or is a symlink: {directory}")
    directory = directory.resolve()
    raw_path = directory / "samples.raw32le"
    if raw_path.is_symlink() or not raw_path.is_file():
        raise ValueError(f"raw capture is missing or is a symlink: {raw_path}")

    manifest_path = directory / "manifest.json"
    analysis_path = _analysis_path(directory)
    manifest = _load_json(manifest_path)
    analysis = _load_json(analysis_path)
    raw_bytes = raw_path.stat().st_size

    if manifest.get("schema") != "autorole.ppk2-source-capture":
        raise ValueError(f"unsupported capture manifest schema in {manifest_path}")
    if manifest.get("status") != "complete":
        raise ValueError(f"capture is not complete: {directory}")
    if not manifest.get("raw_integrity", {}).get("valid"):
        raise ValueError(f"capture manifest raw-integrity gate failed: {directory}")
    if int(manifest.get("raw_bytes", -1)) != raw_bytes:
        raise ValueError(f"capture byte count no longer matches its manifest: {directory}")

    if analysis.get("schema") != "autorole.ppk2-role-energy":
        raise ValueError(f"unsupported role-energy schema in {analysis_path}")
    if analysis.get("capture_status") != "complete":
        raise ValueError(f"derived role analysis is not complete: {directory}")
    if not analysis.get("raw_integrity", {}).get("valid"):
        raise ValueError(f"derived raw-integrity gate failed: {directory}")
    if not analysis.get("markers", {}).get("valid"):
        raise ValueError(f"derived marker gate failed: {directory}")

    raw_sha256 = _sha256(raw_path)
    if analysis.get("raw_sha256") != raw_sha256:
        raise ValueError(f"raw SHA-256 no longer matches role analysis: {directory}")
    return RawPruneCandidate(
        run_dir=str(directory),
        raw_path=str(raw_path),
        analysis_path=str(analysis_path),
        raw_bytes=raw_bytes,
        raw_sha256=raw_sha256,
    )


def prune_analyzed_raw(
    run_dirs: Sequence[str | Path], *, delete: bool = False
) -> dict[str, object]:
    """Plan or explicitly delete only raw files whose analyses pass all gates."""
    if not run_dirs:
        raise ValueError("at least one capture directory is required")
    candidates = [validate_raw_prune_candidate(path) for path in run_dirs]
    resolved = [candidate.run_dir for candidate in candidates]
    if len(set(resolved)) != len(resolved):
        raise ValueError("duplicate capture directories are not allowed")

    deleted = []
    if delete:
        for candidate in candidates:
            raw_path = Path(candidate.raw_path)
            tombstone = raw_path.parent / "raw_retention.json"
            payload = {
                "schema": "autorole.ppk2-raw-retention",
                "schema_version": 1,
                "status": "verified_analysis_retained_raw_deleted",
                "deleted_at_utc": datetime.now(timezone.utc).isoformat(),
                **candidate.as_dict(),
            }
            temporary = tombstone.with_suffix(".json.tmp")
            try:
                temporary.write_text(
                    json.dumps(payload, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
                raw_path.unlink()
                temporary.replace(tombstone)
            finally:
                temporary.unlink(missing_ok=True)
            deleted.append(candidate.raw_path)

    return {
        "operation": "prune_verified_ppk2_raw",
        "dry_run": not delete,
        "candidate_count": len(candidates),
        "reclaimable_bytes": sum(item.raw_bytes for item in candidates),
        "deleted_count": len(deleted),
        "deleted": deleted,
        "candidates": [candidate.as_dict() for candidate in candidates],
    }


__all__ = ["RawPruneCandidate", "prune_analyzed_raw", "validate_raw_prune_candidate"]
