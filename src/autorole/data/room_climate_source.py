"""Selective, commit-pinned acquisition for the Room Climate source.

The development path intentionally excludes location C.  This module deals only
with source bytes and identity; parsing scientific values belongs to the adapter.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
from typing import Callable, Mapping

import requests
import yaml


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_BOUNDARY = ROOT / "configs" / "tasks" / "room_climate_native_event_boundary.yaml"
DEFAULT_DATA_ROOT = Path.home() / "projects" / "datasets" / "room_climate"
API_TREE = "https://api.github.com/repos/IoTsec/Room-Climate-Datasets/git/trees/{tree}?recursive=1"
RAW_FILE = "https://raw.githubusercontent.com/IoTsec/Room-Climate-Datasets/{commit}/{path}"


@dataclass(frozen=True)
class SourceBlob:
    path: str
    size: int
    git_blob_sha1: str

    def __post_init__(self) -> None:
        candidate = PurePosixPath(self.path)
        if candidate.is_absolute() or ".." in candidate.parts:
            raise ValueError(f"unsafe source path: {self.path}")
        if self.size < 0 or len(self.git_blob_sha1) != 40:
            raise ValueError(f"invalid source identity: {self.path}")


def load_boundary(path: str | Path = DEFAULT_BOUNDARY) -> dict:
    payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if payload.get("schema") != "autorole.room_climate_native_event_boundary":
        raise ValueError("unsupported Room Climate boundary")
    if payload.get("stage") not in {
        "metadata_frozen_before_value_acquisition",
        "development_schema_audited_before_mechanism_execution",
    }:
        raise ValueError("Room Climate boundary is not at a supported frozen stage")
    source = payload.get("source", {})
    if len(str(source.get("commit", ""))) != 40 or len(str(source.get("tree", ""))) != 40:
        raise ValueError("Room Climate source identity is incomplete")
    structure = payload.get("source_structure", {})
    expected = {"location_A": 60, "location_B": 44, "location_C": 40}
    for key, count in expected.items():
        if structure.get(key, {}).get("measurements") != count:
            raise ValueError(f"Room Climate {key} count changed")
    if payload.get("acquisition_boundary", {}).get("development_open", {}).get("forbidden") != [
        "location_C_CSVs",
        "floorplan_C",
    ]:
        raise ValueError("Room Climate held-location boundary changed")
    return json.loads(json.dumps(payload, default=str))


def git_blob_sha1(data: bytes) -> str:
    prefix = f"blob {len(data)}\0".encode("ascii")
    return hashlib.sha1(prefix + data, usedforsecurity=False).hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def parse_tree(payload: Mapping[str, object], boundary: Mapping[str, object]) -> tuple[SourceBlob, ...]:
    source = boundary["source"]
    if payload.get("sha") != source["tree"] or payload.get("truncated") is not False:
        raise ValueError("GitHub tree does not match the frozen complete tree")
    rows = payload.get("tree")
    if not isinstance(rows, list):
        raise ValueError("GitHub tree lacks rows")
    blobs = tuple(
        SourceBlob(str(row["path"]), int(row["size"]), str(row["sha"]))
        for row in rows
        if isinstance(row, dict) and row.get("type") == "blob"
    )
    if len(blobs) != int(source["blobs"]) or sum(item.size for item in blobs) != int(
        source["blob_bytes"]
    ):
        raise ValueError("GitHub tree blob count or bytes changed")
    expected_counts = {"datasets-location_A": 60, "datasets-location_B": 44, "datasets-location_C": 40}
    actual_counts = {
        prefix: sum(item.path.startswith(f"{prefix}/") for item in blobs)
        for prefix in expected_counts
    }
    if actual_counts != expected_counts:
        raise ValueError("GitHub location file counts changed")
    return blobs


def select_development(blobs: tuple[SourceBlob, ...]) -> tuple[SourceBlob, ...]:
    prefixes = ("datasets-location_A/", "datasets-location_B/")
    exact = {"README.md", "floor-plan-location_A.pdf", "floor-plan-location_B.pdf"}
    selected = tuple(item for item in blobs if item.path.startswith(prefixes) or item.path in exact)
    if len(selected) != 107 or any(
        item.path.startswith("datasets-location_C/") or item.path == "floor-plan-location_C.pdf"
        for item in selected
    ):
        raise ValueError("development selection crossed the held-location boundary")
    return selected


def _response_bytes(url: str) -> bytes:
    response = requests.get(url, timeout=(15, 120))
    response.raise_for_status()
    return response.content


def fetch_tree(boundary: Mapping[str, object]) -> dict:
    url = API_TREE.format(tree=boundary["source"]["tree"])
    response = requests.get(url, timeout=(15, 120))
    response.raise_for_status()
    return response.json()


def _target(root: Path, relative: str) -> Path:
    target = (root / relative).resolve()
    try:
        target.relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError(f"target escapes source root: {relative}") from exc
    return target


def _materialize(
    blob: SourceBlob,
    *,
    commit: str,
    root: Path,
    fetch_bytes: Callable[[str], bytes],
) -> dict:
    target = _target(root, blob.path)
    status = "verified_existing"
    if target.is_file() and not target.is_symlink():
        data = target.read_bytes()
    else:
        if target.exists() or target.is_symlink():
            raise ValueError(f"unsafe existing target: {target}")
        data = fetch_bytes(RAW_FILE.format(commit=commit, path=blob.path))
        status = "downloaded"
    if len(data) != blob.size or git_blob_sha1(data) != blob.git_blob_sha1:
        raise ValueError(f"source blob identity mismatch: {blob.path}")
    if status == "downloaded":
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(f".{target.name}.part")
        try:
            with temporary.open("xb") as sink:
                sink.write(data)
                sink.flush()
                os.fsync(sink.fileno())
            os.replace(temporary, target)
        finally:
            if temporary.exists():
                temporary.unlink()
    return {
        "path": blob.path,
        "bytes": blob.size,
        "git_blob_sha1": blob.git_blob_sha1,
        "sha256": sha256_bytes(data),
        "status": status,
    }


def development_plan(boundary: Mapping[str, object], tree_payload: Mapping[str, object]) -> dict:
    selected = select_development(parse_tree(tree_payload, boundary))
    return {
        "schema": "autorole.room_climate_development_acquisition",
        "schema_version": 1,
        "source_commit": boundary["source"]["commit"],
        "source_tree": boundary["source"]["tree"],
        "subset": "locations_A_B_only",
        "held_location_C_opened": False,
        "file_count": len(selected),
        "total_bytes": sum(item.size for item in selected),
        "files": [item.__dict__ for item in selected],
    }


def acquire_development(
    boundary: Mapping[str, object],
    tree_payload: Mapping[str, object],
    *,
    root: Path = DEFAULT_DATA_ROOT,
    fetch_bytes: Callable[[str], bytes] = _response_bytes,
    workers: int = 8,
) -> dict:
    if workers < 1 or workers > 16:
        raise ValueError("workers must be in [1,16]")
    blobs = select_development(parse_tree(tree_payload, boundary))
    commit = str(boundary["source"]["commit"])
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(_materialize, item, commit=commit, root=root, fetch_bytes=fetch_bytes)
            for item in blobs
        ]
        records = [future.result() for future in futures]
    records.sort(key=lambda item: item["path"])
    manifest = {
        "schema": "autorole.room_climate_development_acquisition",
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_commit": commit,
        "source_tree": boundary["source"]["tree"],
        "subset": "locations_A_B_only",
        "held_location_C_opened": False,
        "file_count": len(records),
        "total_bytes": sum(item["bytes"] for item in records),
        "files": records,
    }
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "development_manifest.json"
    temporary = root / ".development_manifest.json.part"
    temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(temporary, manifest_path)
    return manifest


__all__ = [
    "DEFAULT_BOUNDARY",
    "DEFAULT_DATA_ROOT",
    "SourceBlob",
    "acquire_development",
    "development_plan",
    "fetch_tree",
    "git_blob_sha1",
    "load_boundary",
    "parse_tree",
    "select_development",
]
