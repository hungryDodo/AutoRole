#!/usr/bin/env python3
"""Run the source-aligned Room Climate one-byte delta schedule frontier."""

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
DEFAULT_CONFIG = ROOT / "configs/tasks/room_climate_delta_frontier_audit.yaml"
OUTPUT_ROOT = ROOT / "outputs/p1r_room_climate"


def _repository_state() -> tuple[str, tuple[str, ...]]:
    return (
        subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        tuple(
            subprocess.check_output(
                ["git", "status", "--porcelain=v1", "--untracked-files=all"],
                cwd=ROOT,
                text=True,
            ).splitlines()
        ),
    )


LAUNCH_STATE = _repository_state()
for _variable in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_variable] = "1"
sys.path.insert(0, str(ROOT / "src"))

from autorole.data.room_climate import (  # noqa: E402
    load_development_manifest,
    load_development_measurements,
)
from autorole.data.room_climate_delta_frontier import (  # noqa: E402
    load_delta_frontier_config,
    run_delta_frontier_audit,
)
from autorole.data.room_climate_event_code import load_event_code_config  # noqa: E402
from autorole.data.room_climate_reporting import load_reporting_config  # noqa: E402
from autorole.data.room_climate_residual_burst import (  # noqa: E402
    load_residual_burst_config,
)
from autorole.data.room_climate_source import DEFAULT_DATA_ROOT  # noqa: E402
from autorole.data.room_climate_task_domain import load_task_domain_config  # noqa: E402


def _repository_bytes(path: Path) -> bytes:
    relative = path.resolve().relative_to(ROOT)
    if path.is_symlink():
        raise ValueError("Room Climate delta-frontier input cannot be a symlink")
    raw = path.read_bytes()
    committed = subprocess.check_output(
        ["git", "show", f"{LAUNCH_STATE[0]}:{relative.as_posix()}"], cwd=ROOT
    )
    if raw != committed:
        raise RuntimeError("Room Climate delta-frontier input differs from launch commit")
    return raw


def _bound_repository_input(path: Path, expected_sha256: str) -> bytes:
    raw = _repository_bytes(path)
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise RuntimeError(f"Room Climate delta-frontier input hash changed: {path}")
    return raw


def _safe_output(path: Path) -> Path:
    resolved = path.resolve(strict=False)
    ignored = subprocess.run(
        ["git", "check-ignore", "-q", str(path)], cwd=ROOT, check=False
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
        raise RuntimeError(
            f"Room Climate delta-frontier audit requires a clean tree: {LAUNCH_STATE[1]}"
        )
    config_raw = _repository_bytes(config_path)
    config = load_delta_frontier_config(config_path)
    output = _safe_output(ROOT / str(config["output_json"]))
    parent_path = ROOT / str(config["parent"]["result"])
    parent_raw = parent_path.read_bytes()
    if hashlib.sha256(parent_raw).hexdigest() != config["parent"]["sha256"]:
        raise RuntimeError("Room Climate delta-frontier parent result changed")
    parent = json.loads(parent_raw)
    task_path = ROOT / str(config["parent"]["config"])
    task_raw = _bound_repository_input(
        task_path, str(config["parent"]["config_sha256"])
    )
    load_task_domain_config(task_path)
    residual_path = ROOT / str(config["parent"]["residual_config"])
    residual_raw = _bound_repository_input(
        residual_path, str(config["parent"]["residual_config_sha256"])
    )
    residual_config = load_residual_burst_config(residual_path)
    event_path = ROOT / str(config["parent"]["event_code_config"])
    event_raw = _bound_repository_input(
        event_path, str(config["parent"]["event_code_config_sha256"])
    )
    event_config = load_event_code_config(event_path)
    reporting_path = ROOT / str(config["parent"]["reporting_config"])
    reporting_raw = _bound_repository_input(
        reporting_path, str(config["parent"]["reporting_config_sha256"])
    )
    reporting_config = load_reporting_config(reporting_path)
    manifest_path = data_root / "development_manifest.json"
    manifest_raw = manifest_path.read_bytes()
    load_development_manifest(data_root)
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed before Room Climate delta-frontier compute")
    started = time.monotonic()
    result = run_delta_frontier_audit(
        load_development_measurements(data_root),
        config,
        parent,
        residual_config,
        event_config,
        reporting_config,
    )
    elapsed = time.monotonic() - started
    if (
        _repository_state() != LAUNCH_STATE
        or config_path.read_bytes() != config_raw
        or parent_path.read_bytes() != parent_raw
        or task_path.read_bytes() != task_raw
        or residual_path.read_bytes() != residual_raw
        or event_path.read_bytes() != event_raw
        or reporting_path.read_bytes() != reporting_raw
        or manifest_path.read_bytes() != manifest_raw
    ):
        raise RuntimeError("repository or inputs changed during delta-frontier compute")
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
            "task_domain_config_sha256": hashlib.sha256(task_raw).hexdigest(),
            "residual_config_sha256": hashlib.sha256(residual_raw).hexdigest(),
            "event_code_config_sha256": hashlib.sha256(event_raw).hexdigest(),
            "reporting_config_sha256": hashlib.sha256(reporting_raw).hexdigest(),
            "development_manifest_sha256": hashlib.sha256(manifest_raw).hexdigest(),
            "repository_and_inputs_verified_before_and_after": True,
            "numerical_threads": 1,
        },
    }
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed before Room Climate delta-frontier publication")
    _exclusive_json(output, retained)
    return retained


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--actual", action="store_true")
    args = parser.parse_args(argv)
    config = load_delta_frontier_config(args.config.resolve())
    if not args.actual:
        print(
            json.dumps(
                {
                    "ready": True,
                    "scientific_run": False,
                    "writes_output": False,
                    "arms": config["matrix"]["expected_arms"],
                    "window_seconds": config["task"]["stable_trailing_window_seconds"],
                    "decoder_fits": config["limits"]["maximum_decoder_fits"],
                    "held_location_C_opened": False,
                    "hardware": False,
                },
                sort_keys=True,
            )
        )
        return 0
    result = run(args.config.resolve(), args.data_root.resolve())
    print(
        json.dumps(
            {
                "decision": result["decision"],
                "passing_rates": result["passing_rates"],
                "perfect_ceiling_below_project_gain": result[
                    "all_rate_split_perfect_ceiling_below_project_gain"
                ],
                "output": config["output_json"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
