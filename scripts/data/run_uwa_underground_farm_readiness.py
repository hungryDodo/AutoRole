#!/usr/bin/env python3
"""Profile the pinned UWA source without fitting a scientific mechanism."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import yaml

from autorole.data.uwa_underground_farm import load_joint_source, profile_joint_source
from autorole.data.uwa_underground_farm_source import (
    DEFAULT_BOUNDARY,
    DEFAULT_DATA_ROOT,
    load_boundary,
    verify_development,
)


ROOT = Path(__file__).resolve().parents[2]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=ROOT, check=True, text=True, capture_output=True
    ).stdout.strip()


def _publish(path: Path, payload: dict) -> None:
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.part")
    try:
        with temporary.open("x", encoding="utf-8") as sink:
            json.dump(payload, sink, indent=2, sort_keys=True, allow_nan=False)
            sink.write("\n")
        os.chmod(temporary, 0o600)
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actual", action="store_true")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--boundary", type=Path, default=DEFAULT_BOUNDARY)
    args = parser.parse_args(argv)
    boundary, files = load_boundary(args.boundary)
    output = ROOT / boundary["readiness_profile"]["output_json"]
    if not args.actual:
        print(json.dumps({
            "ready": True, "actual": False, "opens_source": False, "writes_output": False,
            "development_only": True, "output": str(output), "files": len(files),
        }, sort_keys=True))
        return 0
    status = _git("status", "--porcelain=v1", "--untracked-files=all")
    if status:
        raise RuntimeError("actual UWA readiness requires a clean worktree")
    verify_development(args.data_root, boundary_path=args.boundary)
    profile = profile_joint_source(load_joint_source(args.data_root / "_downloads"))
    payload = {
        "schema": "autorole.uwa-underground-farm-readiness-result.v1",
        "config": str(args.boundary.relative_to(ROOT)),
        "config_sha256": _sha256(args.boundary),
        "command": [str(Path(sys.argv[0]).resolve().relative_to(ROOT)), *sys.argv[1:]],
        "provenance": {"commit": _git("rev-parse", "HEAD"), "git_clean": True},
        "source_files": [
            {"name": row.name, "bytes": row.bytes, "sha256": row.sha256}
            for row in files
        ],
        **profile,
    }
    _publish(output, payload)
    print(json.dumps({
        "actual": True, "decision": payload["decision"], "output": str(output),
        "common_packet_keys": payload["join"]["common_packet_keys"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
