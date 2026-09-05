"""Pinned, development-only acquisition for the UWA underground-farm source."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
from typing import Callable, Iterable

import requests
import yaml


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_BOUNDARY = ROOT / "configs/tasks/uwa_underground_farm_joint_boundary.yaml"
DEFAULT_SOURCES = ROOT / "configs/datasets/sources.yaml"
DEFAULT_DATA_ROOT = Path.home() / "projects/datasets/uwa_underground_farm"
SOURCE_ID = "uwa_underground_farm"
EXPECTED_FILES = {
    "logger_clean": (
        56061949,
        "loggerClean.csv",
        20_239_002,
        "b912ba60b8a3e96a62013a70ecbf1878cb20df41f4a9da337deb2cf9cc1c2c20",
    ),
    "receiver2_measurement_clean": (
        56061957,
        "Rx2measurementClean.csv",
        16_732_104,
        "21ebe469e1cd7d0777ad6a7e8c487d3e968c0b1c51770538f38fe74b089b2d9c",
    ),
    "receiver2_channel_clean": (
        56061953,
        "Rx2channelClean.csv",
        4_118_039,
        "d6b007e1124b02a44d3296e7813759c821ce0fc1a428d7fce8536809ee3ee65d",
    ),
}


@dataclass(frozen=True)
class SourceFile:
    name: str
    file_id: int
    filename: str
    url: str
    bytes: int
    sha256: str
    destination: str


def sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_catalog(path: Path) -> None:
    catalog = yaml.safe_load(path.read_text(encoding="utf-8"))["datasets"][SOURCE_ID]
    if catalog != {
        "title": "LoRa Underground Farm Sensor Network",
        "root_dir": SOURCE_ID,
        "access": "deferred_selective",
        "source_page": (
            "https://research-repository.uwa.edu.au/en/datasets/"
            "lora-underground-farm-sensor-network/"
        ),
        "rights_note": (
            "CC BY; UWA dataset DOI 10.26182/5d8036e5c4ca7; DATA 2019 DOI "
            "10.1145/3359427.3361912; development-only."
        ),
        "manual_instruction": (
            "Generic download is disabled; use the selective adapter and "
            "configs/tasks/uwa_underground_farm_joint_boundary.yaml."
        ),
        "boundary": "configs/tasks/uwa_underground_farm_joint_boundary.yaml",
        "files": [],
    }:
        raise ValueError("UWA catalog identity drift")


def load_boundary(
    path: Path = DEFAULT_BOUNDARY, *, sources_path: Path = DEFAULT_SOURCES
) -> tuple[dict, tuple[SourceFile, ...]]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if raw.get("schema") != "autorole.uwa-underground-farm-joint-boundary.v1":
        raise ValueError("unexpected UWA boundary schema")
    if raw.get("stage") != "exact_raw_identity_frozen_before_value_decode":
        raise ValueError("UWA raw identity is not frozen")
    source = raw.get("source", {})
    if source.get("catalog_id") != SOURCE_ID or source.get("license") != "CC-BY":
        raise ValueError("UWA source or rights drift")
    acquisition = raw.get("acquisition_boundary", {})
    required_flags = (
        "generic_catalog_files_must_be_empty",
        "exact_official_file_ids_urls_and_sizes_frozen",
        "sha256_captured_from_official_bytes_before_content_decode",
        "sha256_must_be_frozen_before_atomic_publish_or_value_decode",
        "only_development_files_above_may_be_acquired",
        "no_glob_or_whole_record_download",
    )
    if acquisition.get("sha256_capture_pending") is not False:
        raise ValueError("UWA SHA-256 capture remains pending")
    if not all(acquisition.get(flag) is True for flag in required_flags):
        raise ValueError("UWA acquisition boundary drift")
    rows = raw.get("development_files", [])
    if [row.get("name") for row in rows] != list(EXPECTED_FILES):
        raise ValueError("UWA development file order or roster drift")
    files = tuple(SourceFile(**row) for row in rows)
    for item in files:
        file_id, filename, size, digest = EXPECTED_FILES[item.name]
        expected_url = (
            "https://api.research-repository.uwa.edu.au/ws/portalfiles/portal/"
            f"{file_id}/{filename}"
        )
        if (item.file_id, item.filename, item.bytes, item.sha256) != (
            file_id,
            filename,
            size,
            digest,
        ):
            raise ValueError(f"UWA identity drift for {item.name}")
        if item.url != expected_url or item.destination != f"_downloads/{filename}":
            raise ValueError(f"UWA path drift for {item.name}")
        if re.fullmatch(r"[0-9a-f]{64}", item.sha256) is None:
            raise ValueError(f"invalid SHA-256 for {item.name}")
    _validate_catalog(sources_path)
    return raw, files


def development_plan(
    path: Path = DEFAULT_BOUNDARY, *, sources_path: Path = DEFAULT_SOURCES
) -> dict:
    boundary, files = load_boundary(path, sources_path=sources_path)
    return {
        "source": SOURCE_ID,
        "stage": boundary["stage"],
        "development_only": True,
        "uses_network": False,
        "writes_output": False,
        "opens_source": False,
        "files": [asdict(item) for item in files],
    }


def _safe_target(root: Path, destination: str) -> Path:
    relative = PurePosixPath(destination)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"unsafe UWA destination: {destination}")
    target = root.joinpath(*relative.parts)
    root_resolved = root.resolve()
    try:
        target.resolve().relative_to(root_resolved)
    except ValueError as exc:
        raise ValueError(f"UWA destination escapes data root: {destination}") from exc
    if target.is_symlink():
        raise ValueError(f"refusing symlink destination: {target}")
    return target


def _network_chunks(url: str) -> Iterable[bytes]:
    with requests.get(url, stream=True, timeout=(15, 120)) as response:
        response.raise_for_status()
        yield from (chunk for chunk in response.iter_content(1024 * 1024) if chunk)


def acquire_files(
    files: tuple[SourceFile, ...],
    data_root: Path,
    *,
    fetch: Callable[[str], bytes] | None = None,
) -> list[dict]:
    pending: list[tuple[Path, Path]] = []
    records: list[dict] = []
    try:
        for item in files:
            target = _safe_target(data_root, item.destination)
            if target.exists():
                if not target.is_file() or target.stat().st_size != item.bytes:
                    raise ValueError(f"existing UWA size mismatch: {target}")
                digest = sha256_path(target)
                if digest != item.sha256:
                    raise ValueError(f"existing UWA hash mismatch: {target}")
                records.append({"name": item.name, "path": str(target), "status": "verified_existing"})
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_name(f".{target.name}.part")
            if partial.exists() or partial.is_symlink():
                raise ValueError(f"stale or unsafe partial UWA file: {partial}")
            digest = hashlib.sha256()
            size = 0
            chunks = (fetch(item.url),) if fetch is not None else _network_chunks(item.url)
            with partial.open("xb") as sink:
                for chunk in chunks:
                    sink.write(chunk)
                    digest.update(chunk)
                    size += len(chunk)
            if size != item.bytes or digest.hexdigest() != item.sha256:
                raise ValueError(f"download identity mismatch for {item.name}")
            pending.append((partial, target))
            records.append({"name": item.name, "path": str(target), "status": "downloaded"})
        for partial, target in pending:
            os.replace(partial, target)
        return records
    except Exception:
        for partial, _ in pending:
            partial.unlink(missing_ok=True)
        for item in files:
            target = _safe_target(data_root, item.destination)
            target.with_name(f".{target.name}.part").unlink(missing_ok=True)
        raise


def acquire_development(
    data_root: Path = DEFAULT_DATA_ROOT,
    *,
    boundary_path: Path = DEFAULT_BOUNDARY,
    sources_path: Path = DEFAULT_SOURCES,
    fetch: Callable[[str], bytes] | None = None,
) -> dict:
    boundary, files = load_boundary(boundary_path, sources_path=sources_path)
    records = acquire_files(files, data_root, fetch=fetch)
    manifest = {
        "schema": "autorole.uwa-underground-farm-acquisition.v1",
        "source": SOURCE_ID,
        "development_only": True,
        "acquired_at": datetime.now(timezone.utc).isoformat(),
        "boundary_id": boundary["id"],
        "files": [
            {**asdict(item), **next(row for row in records if row["name"] == item.name)}
            for item in files
        ],
    }
    data_root.mkdir(parents=True, exist_ok=True)
    destination = data_root / "download_manifest.json"
    partial = destination.with_name(".download_manifest.json.part")
    partial.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(partial, destination)
    return {**manifest, "manifest": str(destination)}


def verify_files(files: tuple[SourceFile, ...], data_root: Path) -> list[dict]:
    records = []
    for item in files:
        target = _safe_target(data_root, item.destination)
        if not target.is_file() or target.is_symlink():
            raise FileNotFoundError(target)
        if target.stat().st_size != item.bytes:
            raise ValueError(f"existing UWA size mismatch: {target}")
        if sha256_path(target) != item.sha256:
            raise ValueError(f"existing UWA hash mismatch: {target}")
        records.append({"name": item.name, "path": str(target), "status": "verified_existing"})
    return records


def verify_development(
    data_root: Path = DEFAULT_DATA_ROOT,
    *,
    boundary_path: Path = DEFAULT_BOUNDARY,
    sources_path: Path = DEFAULT_SOURCES,
) -> dict:
    _, files = load_boundary(boundary_path, sources_path=sources_path)
    records = verify_files(files, data_root)
    return {"source": SOURCE_ID, "verified": True, "files": records}
