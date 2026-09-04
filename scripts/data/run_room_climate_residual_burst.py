#!/usr/bin/env python3
"""Run the bounded one-byte Room Climate residual/schedule factorial."""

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
DEFAULT_CONFIG = ROOT / "configs/tasks/room_climate_residual_burst_factorial.yaml"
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
from autorole.data.room_climate_causal_decoder import load_causal_decoder_config  # noqa: E402
from autorole.data.room_climate_event_code import load_event_code_config  # noqa: E402
from autorole.data.room_climate_reporting import load_reporting_config  # noqa: E402
from autorole.data.room_climate_residual_burst import (  # noqa: E402
    load_residual_burst_config,
)
from autorole.data.room_climate_residual_burst_evaluation import (  # noqa: E402
    run_residual_burst_matrix,
)
from autorole.data.room_climate_source import DEFAULT_DATA_ROOT  # noqa: E402


def _repository_bytes(path: Path) -> bytes:
    relative = path.resolve().relative_to(ROOT)
    if path.is_symlink():
        raise ValueError("Room Climate residual-burst input cannot be a symlink")
    raw = path.read_bytes()
    committed = subprocess.check_output(
        ["git", "show", f"{LAUNCH_STATE[0]}:{relative.as_posix()}"], cwd=ROOT
    )
    if raw != committed:
        raise RuntimeError("Room Climate residual-burst input differs from launch commit")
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


def _bound_input(path: Path, expected_sha256: str) -> tuple[bytes, dict]:
    raw = _repository_bytes(path)
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise RuntimeError(f"Room Climate residual-burst input hash changed: {path}")
    return raw, json.loads(raw)


def run(config_path: Path, data_root: Path) -> dict:
    if LAUNCH_STATE[1]:
        raise RuntimeError(
            f"Room Climate residual-burst matrix requires a clean tree: {LAUNCH_STATE[1]}"
        )
    config_raw = _repository_bytes(config_path)
    config = load_residual_burst_config(config_path)
    output = _safe_output(ROOT / str(config["output_json"]))
    parent_path = ROOT / str(config["parent"]["result"])
    parent_raw = parent_path.read_bytes()
    if hashlib.sha256(parent_raw).hexdigest() != config["parent"]["sha256"]:
        raise RuntimeError("Room Climate residual-burst parent result changed")
    parent = json.loads(parent_raw)
    causal_path = ROOT / str(config["parent"]["causal_decoder_config"])
    causal_raw = _repository_bytes(causal_path)
    if hashlib.sha256(causal_raw).hexdigest() != config["parent"]["causal_decoder_config_sha256"]:
        raise RuntimeError("Room Climate causal-decoder config changed")
    load_causal_decoder_config(causal_path)
    event_path = ROOT / str(config["parent"]["event_code_config"])
    event_raw = _repository_bytes(event_path)
    if hashlib.sha256(event_raw).hexdigest() != config["parent"]["event_code_config_sha256"]:
        raise RuntimeError("Room Climate event-code config changed")
    event_config = load_event_code_config(event_path)
    reporting_path = ROOT / str(config["parent"]["reporting_config"])
    reporting_raw = _repository_bytes(reporting_path)
    if hashlib.sha256(reporting_raw).hexdigest() != config["parent"]["reporting_config_sha256"]:
        raise RuntimeError("Room Climate reporting config changed")
    reporting_config = load_reporting_config(reporting_path)
    manifest_path = data_root / "development_manifest.json"
    manifest_raw = manifest_path.read_bytes()
    load_development_manifest(data_root)
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed before Room Climate residual-burst compute")
    started = time.monotonic()
    result = run_residual_burst_matrix(
        load_development_measurements(data_root),
        config,
        parent,
        event_config,
        reporting_config,
    )
    elapsed = time.monotonic() - started
    if (
        _repository_state() != LAUNCH_STATE
        or config_path.read_bytes() != config_raw
        or parent_path.read_bytes() != parent_raw
        or causal_path.read_bytes() != causal_raw
        or event_path.read_bytes() != event_raw
        or reporting_path.read_bytes() != reporting_raw
        or manifest_path.read_bytes() != manifest_raw
    ):
        raise RuntimeError("repository or Room Climate inputs changed during residual compute")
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
            "causal_decoder_config_sha256": hashlib.sha256(causal_raw).hexdigest(),
            "event_code_config_sha256": hashlib.sha256(event_raw).hexdigest(),
            "reporting_config_sha256": hashlib.sha256(reporting_raw).hexdigest(),
            "development_manifest_sha256": hashlib.sha256(manifest_raw).hexdigest(),
            "repository_and_inputs_verified_before_and_after": True,
            "numerical_threads": 1,
        },
    }
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed before Room Climate residual-burst publication")
    _exclusive_json(output, retained)
    return retained


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--actual", action="store_true")
    args = parser.parse_args(argv)
    config = load_residual_burst_config(args.config.resolve())
    if not args.actual:
        print(
            json.dumps(
                {
                    "ready": True,
                    "scientific_run": False,
                    "writes_output": False,
                    "representations": config["representations"]["roster"],
                    "schedules": config["schedules"]["roster"],
                    "rate_ceilings": config["budget"]["report_rate_ceilings"],
                    "factorial_arms": config["limits"]["maximum_factorial_arms"],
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
                "output": config["output_json"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
