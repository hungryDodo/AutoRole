#!/usr/bin/env python3
"""Run the bounded corrected-clock Intel event-frontier matrix."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Mapping


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs/tasks/intel_wall_clock_event_frontier.yaml"
OUTPUT_ROOT = ROOT / "outputs/p1r_intel"


def _repository_state() -> tuple[str, tuple[str, ...]]:
    return (
        subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        tuple(subprocess.check_output(
            ["git", "status", "--porcelain=v1", "--untracked-files=all"],
            cwd=ROOT,
            text=True,
        ).splitlines()),
    )


LAUNCH_STATE = _repository_state()
for _variable in (
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
):
    os.environ[_variable] = "1"
sys.path.insert(0, str(ROOT / "src"))

from autorole.data.intel import intel_root, parse_coordinates, parse_readings  # noqa: E402
from autorole.data.intel_event_frontier import (  # noqa: E402
    load_intel_event_frontier_config,
    run_intel_event_frontier,
)
from autorole.data.paths import resolve_data_root  # noqa: E402


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _repository_bytes(path: Path) -> bytes:
    relative = path.resolve().relative_to(ROOT)
    if path.is_symlink():
        raise ValueError("Intel event-frontier config cannot be a symlink")
    raw = path.read_bytes()
    committed = subprocess.check_output(
        ["git", "show", f"{LAUNCH_STATE[0]}:{relative.as_posix()}"], cwd=ROOT,
    )
    if raw != committed:
        raise RuntimeError("Intel event-frontier config differs from launch commit")
    return raw


def _safe_output(path: Path) -> Path:
    resolved = path.resolve(strict=False)
    ignored = subprocess.run(
        ["git", "check-ignore", "-q", str(path)], cwd=ROOT, check=False,
    ).returncode == 0
    if resolved.parent != OUTPUT_ROOT.resolve() or path.exists() or path.is_symlink() or not ignored:
        raise FileExistsError(f"unsafe, tracked, or existing output: {path}")
    return resolved


def _exclusive_json(path: Path, value: Mapping[str, Any]) -> None:
    raw = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(path, flags, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(raw)
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def run(config_path: Path, data_root: Path) -> dict:
    if LAUNCH_STATE[1]:
        raise RuntimeError(f"Intel event frontier requires a clean tree: {LAUNCH_STATE[1]}")
    config_raw = _repository_bytes(config_path)
    config = load_intel_event_frontier_config(config_path)
    output = _safe_output(ROOT / str(config["output_json"]))
    source_root = intel_root(data_root)
    data_path = source_root / "data.txt"
    coordinate_path = source_root / "mote_locs.txt"
    before = {
        str(path): (path.stat().st_size, _sha256(path))
        for path in (data_path, coordinate_path)
    }
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed before Intel event-frontier compute")
    started = time.monotonic()
    readings = parse_readings(data_path)
    coordinates = parse_coordinates(coordinate_path)
    result = run_intel_event_frontier(readings, coordinates, config)
    elapsed = time.monotonic() - started
    after = {
        str(path): (path.stat().st_size, _sha256(path))
        for path in (data_path, coordinate_path)
    }
    if (
        _repository_state() != LAUNCH_STATE
        or config_path.read_bytes() != config_raw
        or after != before
    ):
        raise RuntimeError("repository or Intel inputs changed during compute")
    retained = {
        **result,
        "config": config,
        "provenance": {
            "git_commit": LAUNCH_STATE[0],
            "git_status_short": list(LAUNCH_STATE[1]),
            "command": sys.argv,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "wall_time_seconds": elapsed,
            "config_sha256": hashlib.sha256(config_raw).hexdigest(),
            "source_files": {
                path: {"size_bytes": size, "sha256": digest}
                for path, (size, digest) in before.items()
            },
            "repository_and_inputs_verified_before_and_after": True,
            "numerical_threads": 1,
        },
    }
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed before Intel event-frontier publication")
    _exclusive_json(output, retained)
    return retained


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--actual", action="store_true")
    args = parser.parse_args(argv)
    config = load_intel_event_frontier_config(args.config.resolve())
    if not args.actual:
        print(json.dumps({
            "channels": list(config["task"]["channels"]),
            "hardware": False,
            "matrix_rows": len(config["task"]["channels"])
            * len(config["task"]["bin_minutes"])
            * config["matrix"]["expected_arms_per_cell"],
            "ready": True,
            "scientific_run": False,
            "training": False,
            "writes_output": False,
        }, sort_keys=True))
        return 0
    result = run(args.config.resolve(), resolve_data_root(args.data_root).resolve())
    print(json.dumps({
        "decision": result["decision"],
        "output": config["output_json"],
        "primary_cells_passing": result["primary_cells_passing"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
