#!/usr/bin/env python3
"""Run the bounded parallel Örebro duplicate-alarm suppression pilot."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Mapping


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs/tasks/orebro_release_duplicate_suppression.yaml"
OUTPUT_ROOT = ROOT / "outputs/p1r_orebro"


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
for _thread_variable in (
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
):
    os.environ[_thread_variable] = "1"
sys.path.insert(0, str(ROOT / "src"))

from autorole.data.orebro_3dsen import load_orebro_3dsen  # noqa: E402
from autorole.data.orebro_release_detection_config import (  # noqa: E402
    load_orebro_release_detection_config_text,
)
from autorole.data.orebro_release_duplicate_suppression import (  # noqa: E402
    run_orebro_release_duplicate_suppression,
)
from autorole.data.orebro_release_duplicate_suppression_config import (  # noqa: E402
    load_orebro_release_suppression_config_text,
)
from autorole.data.paths import resolve_data_root  # noqa: E402


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _repository_bytes(path: Path, *, require_committed: bool) -> bytes:
    resolved = path.resolve()
    try:
        relative = resolved.relative_to(ROOT)
    except ValueError as error:
        raise ValueError("Örebro suppression configs must remain in the repository") from error
    raw = resolved.read_bytes()
    if require_committed:
        committed = subprocess.check_output(
            ["git", "show", f"{LAUNCH_STATE[0]}:{relative.as_posix()}"], cwd=ROOT
        )
        if raw != committed:
            raise RuntimeError(f"{relative} differs from the launch commit")
    return raw


def load_inputs(
    path: Path, *, require_committed: bool
) -> tuple[dict[str, Any], dict[str, Any], list[tuple[Path, bytes]]]:
    raw = _repository_bytes(path, require_committed=require_committed)
    config = load_orebro_release_suppression_config_text(raw.decode("utf-8"))
    parent_path = ROOT / config["parent"]["config"]
    parent_raw = _repository_bytes(parent_path, require_committed=require_committed)
    parent = load_orebro_release_detection_config_text(parent_raw.decode("utf-8"))
    if _sha(parent_raw) != config["parent"]["config_sha256"]:
        raise ValueError("Örebro suppression parent config hash changed")
    parent_result = ROOT / config["parent"]["raw_result"]
    if not parent_result.is_file() or parent_result.is_symlink():
        raise FileNotFoundError("Örebro suppression parent result is unavailable")
    parent_result_raw = parent_result.read_bytes()
    if _sha(parent_result_raw) != config["parent"]["raw_result_sha256"]:
        raise ValueError("Örebro suppression parent result hash changed")
    return config, parent, [
        (path, raw), (parent_path, parent_raw), (parent_result, parent_result_raw)
    ]


def _safe_output(path: Path) -> Path:
    resolved = path.resolve(strict=False)
    ignored = subprocess.run(
        ["git", "check-ignore", "-q", str(path)], cwd=ROOT, check=False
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


def run(config_path: Path, data_root: Path) -> dict[str, Any]:
    if LAUNCH_STATE[1]:
        raise RuntimeError(f"Örebro suppression requires a clean tree: {LAUNCH_STATE[1]}")
    config, parent, files = load_inputs(config_path, require_committed=True)
    output = _safe_output(ROOT / config["output_json"])
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed before Örebro suppression compute")
    data = load_orebro_3dsen(data_root, partitions=("train", "validation"))
    result = run_orebro_release_duplicate_suppression(data, config, parent)
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed during Örebro suppression compute")
    if any(path.read_bytes() != raw for path, raw in files):
        raise RuntimeError("Örebro suppression inputs changed during compute")
    retained = {
        **result,
        "config": config,
        "config_file_sha256": _sha(files[0][1]),
        "parent_config_file_sha256": _sha(files[1][1]),
        "parent_result_sha256": _sha(files[2][1]),
        "provenance": {
            "git_commit": LAUNCH_STATE[0],
            "git_status_short": list(LAUNCH_STATE[1]),
            "command": sys.argv,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "repository_inputs_verified_before_and_after": True,
            "source_identity": data.source_manifest,
            "test_experiments_used": [],
            "numerical_threads": 1,
            "learner_simulator_firmware_or_hardware_used": False,
        },
    }
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed before Örebro suppression publication")
    _exclusive_json(output, retained)
    return retained


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--actual", action="store_true")
    args = parser.parse_args(argv)
    config, _, _ = load_inputs(args.config.resolve(), require_committed=False)
    if not args.actual:
        print(json.dumps({
            "ready": True,
            "scientific_run": False,
            "writes_output": False,
            "parallel_backoff_specs": (
                len(config["transport"]["shared_contention_window_slots"])
                * len(config["mechanisms"]["weighted_backoff_exponents"])
            ),
            "test_experiments_opened": False,
            "measured_radio_or_energy": False,
        }, sort_keys=True))
        return 0
    result = run(args.config.resolve(), resolve_data_root(args.data_root))
    print(json.dumps({
        "decision": result["decision"],
        "primary_gate": result["consumed_validation"]["primary_gate"]["decision"],
        "selected_backoff": result["train_parallel_screen"]["selected_backoff"],
        "output": config["output_json"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
