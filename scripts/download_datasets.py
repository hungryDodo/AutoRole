#!/usr/bin/env python3
"""Download public AutoRole datasets with pinned source hashes and provenance."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import zipfile

import requests
import yaml


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs/datasets/sources.yaml"
DEFAULT_DATA_ROOT = Path.home() / "projects/datasets"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_inside(root: Path, relative: str) -> Path:
    target = (root / relative).resolve()
    try:
        target.relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError(f"dataset path escapes root: {relative}") from exc
    return target


def _download(url: str, destination: Path, expected_sha256: str, force: bool) -> dict:
    if destination.exists() and not force:
        actual = sha256_file(destination)
        if actual != expected_sha256:
            raise ValueError(
                f"existing file hash mismatch for {destination}; use --force to replace it"
            )
        return {"status": "verified_existing", "bytes": destination.stat().st_size, "sha256": actual}

    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(f".{destination.name}.part")
    if force and partial.exists():
        partial.unlink()
    offset = partial.stat().st_size if partial.exists() else 0
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    with requests.get(url, stream=True, timeout=(15, 120), headers=headers) as response:
        response.raise_for_status()
        resumed = offset > 0 and response.status_code == 206
        mode = "ab" if resumed else "wb"
        if offset and not resumed:
            offset = 0
        with partial.open(mode) as sink:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    sink.write(chunk)
    actual = sha256_file(partial)
    if actual != expected_sha256:
        partial.unlink()
        raise ValueError(f"download hash mismatch for {url}: {actual}")
    os.replace(partial, destination)
    return {
        "status": "resumed" if resumed else "downloaded",
        "bytes": destination.stat().st_size,
        "sha256": actual,
    }


def _extract_gzip(archive: Path, destination: Path, force: bool) -> list[dict]:
    if destination.exists() and not force:
        return [{"path": str(destination), "status": "existing", "sha256": sha256_file(destination)}]
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.part")
    try:
        with gzip.open(archive, "rb") as source, temporary.open("wb") as sink:
            shutil.copyfileobj(source, sink, length=1024 * 1024)
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    return [{"path": str(destination), "status": "extracted", "sha256": sha256_file(destination)}]


def _safe_zip_members(archive: zipfile.ZipFile) -> list[zipfile.ZipInfo]:
    members = []
    for member in archive.infolist():
        path = PurePosixPath(member.filename)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(f"unsafe path in zip: {member.filename}")
        members.append(member)
    return members


def _extract_zip(archive_path: Path, destination: Path, force: bool) -> list[dict]:
    outputs = []
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path) as archive:
        for member in _safe_zip_members(archive):
            target = _resolve_inside(destination, member.filename)
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if target.exists() and not force:
                status = "existing"
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member) as source, target.open("wb") as sink:
                    shutil.copyfileobj(source, sink)
                status = "extracted"
            outputs.append({"path": str(target), "status": status, "sha256": sha256_file(target)})
    return outputs


def _extract(file_cfg: dict, archive: Path, dataset_root: Path, force: bool) -> list[dict]:
    extraction = file_cfg.get("extract")
    if not extraction:
        return []
    destination = _resolve_inside(dataset_root, str(extraction["destination"]))
    if extraction["kind"] == "gzip":
        return _extract_gzip(archive, destination, force)
    if extraction["kind"] == "zip":
        return _extract_zip(archive, destination, force)
    raise ValueError(f"unknown extraction kind: {extraction['kind']}")


def _verify_extraction(file_cfg: dict, archive_path: Path, dataset_root: Path) -> list[dict]:
    extraction = file_cfg.get("extract")
    if not extraction:
        return []
    destination = _resolve_inside(dataset_root, str(extraction["destination"]))
    if extraction["kind"] == "gzip":
        if not destination.is_file():
            raise FileNotFoundError(destination)
        return [{"path": str(destination), "status": "verified", "sha256": sha256_file(destination)}]
    if extraction["kind"] == "zip":
        outputs = []
        with zipfile.ZipFile(archive_path) as archive:
            for member in _safe_zip_members(archive):
                if member.is_dir():
                    continue
                target = _resolve_inside(destination, member.filename)
                if not target.is_file():
                    raise FileNotFoundError(target)
                outputs.append(
                    {"path": str(target), "status": "verified", "sha256": sha256_file(target)}
                )
        return outputs
    raise ValueError(f"unknown extraction kind: {extraction['kind']}")


def process_dataset(name: str, cfg: dict, data_root: Path, args: argparse.Namespace) -> dict:
    dataset_root = _resolve_inside(data_root, str(cfg["root_dir"]))
    base = {
        "dataset": name,
        "title": cfg["title"],
        "root": str(dataset_root),
        "source_page": cfg["source_page"],
        "rights_note": cfg["rights_note"],
    }
    if cfg["access"] != "automatic":
        return {**base, "status": "manual_required", "instruction": cfg["manual_instruction"]}
    if args.dry_run:
        return {
            **base,
            "status": "dry_run",
            "files": [{"url": item["url"], "destination": item["destination"]} for item in cfg["files"]],
        }

    records = []
    for file_cfg in cfg["files"]:
        destination = _resolve_inside(dataset_root, str(file_cfg["destination"]))
        if args.verify_only:
            if not destination.exists():
                raise FileNotFoundError(destination)
            actual = sha256_file(destination)
            if actual != file_cfg["sha256"]:
                raise ValueError(f"hash mismatch for {destination}: {actual}")
            download = {"status": "verified_existing", "bytes": destination.stat().st_size, "sha256": actual}
        else:
            download = _download(file_cfg["url"], destination, file_cfg["sha256"], args.force)
        expected_bytes = file_cfg.get("bytes")
        if expected_bytes is not None and download["bytes"] != int(expected_bytes):
            raise ValueError(
                f"file size mismatch for {destination}: {download['bytes']} != {expected_bytes}"
            )
        outputs = (
            _verify_extraction(file_cfg, destination, dataset_root)
            if args.verify_only
            else _extract(file_cfg, destination, dataset_root, args.force)
        )
        records.append({"name": file_cfg["name"], "url": file_cfg["url"], "path": str(destination), **download, "outputs": outputs})

    manifest = {
        **base,
        "status": "verified" if args.verify_only else "ready",
        "verified_at": datetime.now(timezone.utc).isoformat(),
        "files": records,
    }
    manifest_path = dataset_root / "download_manifest.json"
    if not args.verify_only:
        dataset_root.mkdir(parents=True, exist_ok=True)
        temporary = manifest_path.with_suffix(".json.part")
        temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(temporary, manifest_path)
    return {**manifest, "manifest": str(manifest_path)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", nargs="+", default=["intel", "lwsndr"])
    parser.add_argument("--root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if sum((args.force, args.verify_only, args.dry_run)) > 1:
        parser.error("--force, --verify-only and --dry-run are mutually exclusive")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))["datasets"]
    selected = list(config) if args.dataset == ["all"] else args.dataset
    unknown = sorted(set(selected) - set(config))
    if unknown:
        parser.error(f"unknown datasets: {', '.join(unknown)}")
    for name in selected:
        result = process_dataset(name, config[name], args.root, args)
        if args.dry_run or result["status"] == "manual_required":
            output = result
        else:
            output = {
                "dataset": result["dataset"],
                "status": result["status"],
                "root": result["root"],
                "manifest": result["manifest"],
                "file_count": len(result["files"]),
            }
        print(json.dumps(output, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
