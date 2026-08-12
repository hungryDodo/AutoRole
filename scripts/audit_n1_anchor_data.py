#!/usr/bin/env python3
"""Read-only N1 roster audit; never prepares data, writes manifests, or trains."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from autorole.data.n1_anchor_manifests import (
    PREPARED_ROOTS,
    PROJECT_DATA_ROOT,
    RAW_ROOT_NAMES,
    build_source_manifest,
    sha256_file,
)
from autorole.data.paths import resolve_data_root


def _canonical_project_root(value: Path) -> Path:
    if value.resolve() != PROJECT_DATA_ROOT.resolve():
        raise ValueError("data root must be the canonical project data root")
    return PROJECT_DATA_ROOT


def _default_external_raw_root() -> Path:
    """Use only the repository's configured data path; no arbitrary absolute root."""

    return resolve_data_root().resolve()


def _allowlisted_raw_root(value: Path | None) -> Path:
    allowed = _default_external_raw_root()
    candidate = allowed if value is None else value.resolve()
    if candidate != allowed:
        raise ValueError("external raw root is not the configured read-only data root")
    return allowed


def _record(root: Path, relative_path: str, expected_sha256: str) -> dict[str, object]:
    relative = Path(relative_path)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("roster relative path is unsafe")
    candidate = root / relative
    try:
        candidate.resolve(strict=False).relative_to(root.resolve())
    except ValueError as error:
        raise ValueError("roster path escapes its root") from error
    cursor = candidate
    safe_chain = True
    while cursor != root:
        if cursor.is_symlink():
            safe_chain = False
            break
        cursor = cursor.parent
    found = safe_chain and candidate.exists() and not candidate.is_symlink() and candidate.is_file()
    actual = sha256_file(candidate) if found else None
    return {
        "relative_path": relative_path, "found": found, "is_regular_nofollow": found,
        "expected_sha256": expected_sha256, "actual_sha256": actual, "matches_expected": actual == expected_sha256,
    }


def _roster(root: Path, files: list[dict[str, str]]) -> dict[str, object]:
    rows = [_record(root, item["relative_path"], item["sha256"]) for item in files]
    return {"root": str(root), "files": rows, "all_expected_files_match": bool(rows) and all(row["matches_expected"] for row in rows)}


def build_report(data_root: Path = PROJECT_DATA_ROOT, external_raw_root: Path | None = None) -> dict[str, object]:
    """Audit exact prepared/raw rosters separately; readiness stays conservative."""

    project_root = _canonical_project_root(data_root)
    raw_root = _allowlisted_raw_root(external_raw_root)
    anchors: list[dict[str, object]] = []
    base_gaps = {
        "uci_hydraulic_ps1": ["group_split_manifest", "static_graph_manifest", "fold_local_normalization"],
        "indoor_fire": ["groups_by_time", "full_window_binding", "group_split_manifest", "static_graph_manifest", "fold_local_normalization"],
        "intel_lab": ["group_reset", "group_split_manifest", "coordinate_graph_manifest", "fold_local_normalization"],
    }
    for dataset_id in RAW_ROOT_NAMES:
        manifest = build_source_manifest(dataset_id)
        prepared = _roster(project_root / manifest["prepared_relative_root"], manifest["prepared_files"])
        raw = _roster(raw_root / manifest["raw_root_name"], manifest["raw_files"])
        gaps = list(base_gaps[dataset_id])
        if not prepared["all_expected_files_match"]:
            gaps.insert(0, "prepared_roster_missing_or_mismatched")
        if not raw["all_expected_files_match"]:
            gaps.insert(0, "raw_official_roster_missing_or_mismatched")
        anchors.append({
            "dataset_id": dataset_id, "status": "NOT_READY", "source_manifest_sha256": manifest["manifest_sha256"],
            "prepared": prepared, "raw": raw, "missing_evidence": gaps,
        })
    return {"schema": "autorole.n1.read-only-audit.v2", "mode": "dry_read_only_no_training", "anchors": anchors}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=PROJECT_DATA_ROOT)
    parser.add_argument("--external-raw-root", type=Path)
    args = parser.parse_args()
    print(json.dumps(build_report(args.data_root, args.external_raw_root), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
