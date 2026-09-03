#!/usr/bin/env python3
"""Run the bounded parallel Orebro native-release detector matrix."""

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
DEFAULT_CONFIG = ROOT / "configs/tasks/orebro_release_detection_root_cause.yaml"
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
from autorole.data.orebro_release_detection import (  # noqa: E402
    run_orebro_release_detection_root_cause,
)
from autorole.data.orebro_release_detection_config import (  # noqa: E402
    load_orebro_release_detection_config_text,
)
from autorole.data.orebro_release_semantics_audit_config import (  # noqa: E402
    load_orebro_release_semantics_audit_config_text,
)
from autorole.data.paths import resolve_data_root  # noqa: E402


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _repository_bytes(path: Path, *, require_committed: bool) -> bytes:
    resolved = path.resolve()
    try:
        relative = resolved.relative_to(ROOT)
    except ValueError as error:
        raise ValueError("Orebro release configs must remain inside the repository") from error
    raw = resolved.read_bytes()
    if require_committed:
        committed = subprocess.check_output(
            ["git", "show", f"{LAUNCH_STATE[0]}:{relative.as_posix()}"], cwd=ROOT,
        )
        if raw != committed:
            raise RuntimeError(f"{relative} differs from the launch commit")
    return raw


def load_inputs(
    path: Path, *, require_committed: bool
) -> tuple[dict[str, Any], list[tuple[Path, bytes]]]:
    raw = _repository_bytes(path, require_committed=require_committed)
    config = load_orebro_release_detection_config_text(raw.decode("utf-8"))
    quality_path = ROOT / config["split"]["quality_rule_source"]
    quality_raw = _repository_bytes(quality_path, require_committed=require_committed)
    quality = load_orebro_release_semantics_audit_config_text(quality_raw.decode("utf-8"))
    if quality["quality_rule"]["name"] != "pre_release_network_value_hold":
        raise ValueError("Orebro release quality rule changed")
    return config, [(path, raw), (quality_path, quality_raw)]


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


def run(config_path: Path, data_root: Path) -> dict[str, Any]:
    if LAUNCH_STATE[1]:
        raise RuntimeError(f"Orebro release matrix requires a clean tree: {LAUNCH_STATE[1]}")
    config, files = load_inputs(config_path, require_committed=True)
    output = _safe_output(ROOT / config["output_json"])
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed before Orebro release compute")
    data = load_orebro_3dsen(data_root, partitions=("train", "validation"))
    result = run_orebro_release_detection_root_cause(data, config)
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed during Orebro release compute")
    if any(path.read_bytes() != raw for path, raw in files):
        raise RuntimeError("Orebro release inputs changed during compute")
    retained = {
        **result,
        "config": config,
        "config_file_sha256": _sha(files[0][1]),
        "quality_rule_config_sha256": _sha(files[1][1]),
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
        raise RuntimeError("repository changed before Orebro release publication")
    _exclusive_json(output, retained)
    return retained


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--actual", action="store_true")
    args = parser.parse_args(argv)
    config, _ = load_inputs(args.config.resolve(), require_committed=False)
    if not args.actual:
        print(json.dumps({
            "ready": True,
            "scientific_run": False,
            "writes_output": False,
            "parallel_detector_specs": config["detectors"]["expected_parallel_spec_count"],
            "root_cause_axes": config["root_cause"]["axes"],
            "test_experiments_opened": False,
        }, sort_keys=True))
        return 0
    result = run(args.config.resolve(), resolve_data_root(args.data_root))
    print(json.dumps({
        "decision": result["decision"],
        "gate": result["consumed_validation"]["gate"]["decision"],
        "selected_detector": result["selected_detector"]["identity"],
        "output": config["output_json"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
