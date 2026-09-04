#!/usr/bin/env python3
"""Run the continuous, native-missingness Beijing event frontier."""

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
DEFAULT_CONFIG = ROOT / "configs/tasks/beijing_pm25_continuous_event_frontier.yaml"
OUTPUT_ROOT = ROOT / "outputs/p1r_beijing"


def _repository_state() -> tuple[str, tuple[str, ...]]:
    return (
        subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        tuple(subprocess.check_output(
            ["git", "status", "--porcelain=v1", "--untracked-files=all"],
            cwd=ROOT, text=True,
        ).splitlines()),
    )


LAUNCH_STATE = _repository_state()
for _variable in (
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
):
    os.environ[_variable] = "1"
sys.path.insert(0, str(ROOT / "src"))

from autorole.data.beijing_pm25 import ARCHIVE_SHA256, load_beijing_pm25  # noqa: E402
from autorole.data.beijing_pm25_event_frontier import (  # noqa: E402
    load_event_frontier_config,
    run_event_frontier,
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
        raise ValueError("Beijing event-frontier input cannot be a symlink")
    raw = path.read_bytes()
    committed = subprocess.check_output(
        ["git", "show", f"{LAUNCH_STATE[0]}:{relative.as_posix()}"], cwd=ROOT
    )
    if raw != committed:
        raise RuntimeError("Beijing event-frontier input differs from launch commit")
    return raw


def _safe_output(path: Path) -> Path:
    resolved = path.resolve(strict=False)
    ignored = subprocess.run(
        ["git", "check-ignore", "-q", str(path)], cwd=ROOT, check=False,
    ).returncode == 0
    if (
        resolved.parent != OUTPUT_ROOT.resolve()
        or path.exists()
        or path.is_symlink()
        or not ignored
    ):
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
        raise RuntimeError(f"Beijing event frontier requires a clean tree: {LAUNCH_STATE[1]}")
    config_raw = _repository_bytes(config_path)
    config = load_event_frontier_config(config_path)
    output = _safe_output(ROOT / str(config["output_json"]))
    parent_path = ROOT / str(config["parent"]["result"])
    parent_raw = parent_path.read_bytes()
    if hashlib.sha256(parent_raw).hexdigest() != config["parent"]["sha256"]:
        raise RuntimeError("Beijing event-frontier parent result changed")
    parent = json.loads(parent_raw)
    archive = data_root / str(config["source"]["archive_relative_to_data_root"])
    archive_before = (archive.stat().st_size, _sha256(archive))
    if archive_before[1] != ARCHIVE_SHA256:
        raise RuntimeError("Beijing event-frontier source archive changed")
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed before Beijing event-frontier compute")
    started = time.monotonic()
    design = load_beijing_pm25(
        archive, start=datetime(2013, 3, 1), stop=datetime(2015, 3, 1),
    )
    consumed = load_beijing_pm25(
        archive, start=datetime(2015, 3, 1), stop=datetime(2016, 3, 1),
    )
    result = run_event_frontier(design, consumed, config, parent)
    elapsed = time.monotonic() - started
    if (
        _repository_state() != LAUNCH_STATE
        or config_path.read_bytes() != config_raw
        or parent_path.read_bytes() != parent_raw
        or (archive.stat().st_size, _sha256(archive)) != archive_before
    ):
        raise RuntimeError("repository or Beijing event-frontier inputs changed during compute")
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
            "parent_result_sha256": hashlib.sha256(parent_raw).hexdigest(),
            "source_archive_sha256": archive_before[1],
            "repository_and_inputs_verified_before_and_after": True,
            "numerical_threads": 1,
        },
    }
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed before Beijing event-frontier publication")
    _exclusive_json(output, retained)
    return retained


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--actual", action="store_true")
    args = parser.parse_args(argv)
    config = load_event_frontier_config(args.config.resolve())
    if not args.actual:
        print(json.dumps({
            "ready": True,
            "scientific_run": False,
            "writes_output": False,
            "matrix_rows": config["matrix"]["expected_rows"],
            "native_time_axis": True,
            "reserved_evaluation_opened": False,
            "training": False,
            "hardware": False,
        }, sort_keys=True))
        return 0
    result = run(args.config.resolve(), resolve_data_root(args.data_root).resolve())
    comparison = result["consumed_audit"]["selected_comparison"]
    print(json.dumps({
        "decision": result["decision"],
        "candidate": comparison["candidate"],
        "reference": comparison["reference"],
        "relative_gain": comparison["relative_full_field_mse_gain"],
        "output": config["output_json"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
