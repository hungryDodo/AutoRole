#!/usr/bin/env python3
"""Run the consumed-data Exathlon sequential root-cause matrix."""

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
DEFAULT_CONFIG = ROOT / "configs/tasks/exathlon_sequential_root_cause_development.yaml"
OUTPUT_ROOT = ROOT / "outputs/p1r_exathlon"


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

from autorole.data.exathlon import load_exathlon_cases  # noqa: E402
from autorole.data.exathlon_sequential_root_cause import (  # noqa: E402
    CASE_IDS,
    load_exathlon_sequential_config,
    load_exathlon_sequential_config_text,
    run_exathlon_sequential_root_cause,
)
from autorole.data.paths import resolve_data_root  # noqa: E402


def _repository_bytes(path: Path, *, require_committed: bool) -> bytes:
    resolved = path.resolve()
    try:
        relative = resolved.relative_to(ROOT)
    except ValueError as error:
        raise ValueError("Exathlon sequential inputs must remain in the repository") from error
    if resolved.is_symlink():
        raise ValueError("Exathlon sequential input cannot be a symlink")
    raw = resolved.read_bytes()
    if require_committed:
        committed = subprocess.check_output(
            ["git", "show", f"{LAUNCH_STATE[0]}:{relative.as_posix()}"], cwd=ROOT
        )
        if raw != committed:
            raise RuntimeError(f"{relative} differs from the launch commit")
    return raw


def _safe_output(path: Path) -> Path:
    resolved = path.resolve(strict=False)
    ignored = subprocess.run(
        ["git", "check-ignore", "-q", str(path)], cwd=ROOT, check=False
    ).returncode == 0
    if resolved.parent != OUTPUT_ROOT.resolve() or path.exists() or path.is_symlink() or not ignored:
        raise FileExistsError(f"unsafe, tracked, or existing output: {path}")
    return resolved


def _exclusive_json(path: Path, value: Mapping[str, Any]) -> None:
    raw = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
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


def run(config_path: Path, data_root: Path) -> dict[str, Any]:
    if LAUNCH_STATE[1]:
        raise RuntimeError(f"Exathlon sequential matrix requires a clean tree: {LAUNCH_STATE[1]}")
    config_raw = _repository_bytes(config_path, require_committed=True)
    config = load_exathlon_sequential_config_text(config_raw.decode("utf-8"))
    source_path = ROOT / str(config["source"]["source_catalog"])
    source_raw = _repository_bytes(source_path, require_committed=True)
    inputs = ((config_path, config_raw), (source_path, source_raw))
    output = _safe_output(ROOT / str(config["output_json"]))
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed before Exathlon sequential compute")
    data = load_exathlon_cases(data_root, config)
    started = time.monotonic()
    result = run_exathlon_sequential_root_cause(data, config)
    elapsed = time.monotonic() - started
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed during Exathlon sequential compute")
    if any(path.read_bytes() != raw for path, raw in inputs):
        raise RuntimeError("Exathlon sequential inputs changed during compute")
    retained = {
        **result,
        "config": config,
        "input_file_sha256": {
            path.relative_to(ROOT).as_posix(): hashlib.sha256(raw).hexdigest()
            for path, raw in inputs
        },
        "provenance": {
            "git_commit": LAUNCH_STATE[0],
            "git_status_short": list(LAUNCH_STATE[1]),
            "command": sys.argv,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "wall_time_seconds": elapsed,
            "repository_inputs_verified_before_and_after": True,
            "all_six_values_and_labels_consumed_before_this_root_cause_matrix": True,
            "parallel_mechanism_families": 3,
            "fresh_confirmation": False,
            "numerical_threads": 1,
            "learner_simulator_firmware_radio_energy_or_hardware_used": False,
        },
    }
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed before Exathlon sequential publication")
    _exclusive_json(output, retained)
    return retained


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--actual", action="store_true")
    args = parser.parse_args(argv)
    config = load_exathlon_sequential_config(args.config.resolve())
    if not args.actual:
        print(
            json.dumps(
                {
                    "ready": True,
                    "scientific_run": False,
                    "writes_output": False,
                    "cases": len(CASE_IDS),
                    "parallel_mechanism_families": 3,
                    "all_values_consumed": True,
                    "fresh_confirmation": False,
                    "learner": False,
                    "hardware": False,
                },
                sort_keys=True,
            )
        )
        return 0
    result = run(args.config.resolve(), resolve_data_root(args.data_root))
    print(
        json.dumps(
            {
                "decision": result["decision"],
                "output": config["output_json"],
                "selected_page": result["page_selection"]["selected"],
                "consumed_whole_case_wins": result["consumed_transfer_diagnostic"][
                    "whole_case_wins"
                ],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
