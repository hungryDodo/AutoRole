#!/usr/bin/env python3
"""Run the fit-selected persistent-reporter lease pilot."""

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
DEFAULT_CONFIG = ROOT / "configs/tasks/spatial_event_reporter_lease_pilot.yaml"
OUTPUT_ROOT = ROOT / "outputs/p1r_spatial"


def _repository_state() -> tuple[str, tuple[str, ...]]:
    return (
        subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        tuple(subprocess.check_output(
            ["git", "status", "--porcelain=v1", "--untracked-files=all"],
            cwd=ROOT, text=True,
        ).splitlines()),
    )


LAUNCH_STATE = _repository_state()
for _thread_variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_thread_variable] = "1"
sys.path.insert(0, str(ROOT / "src"))

import yaml  # noqa: E402
from autorole.data.freiburg_weather import load_freiburg_weather_dataset  # noqa: E402
from autorole.data.paths import resolve_data_root  # noqa: E402
from autorole.data.spatial_event_finite_hop import validate_finite_hop_config  # noqa: E402
from autorole.data.spatial_event_reporter_lease import (  # noqa: E402
    run_reporter_lease_pilot,
    validate_reporter_lease_config,
)
from autorole.data.spatial_event_task import prepare_spatial_source  # noqa: E402


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _repository_bytes(path: Path, *, require_committed: bool) -> bytes:
    resolved = path.resolve()
    try:
        relative = resolved.relative_to(ROOT)
    except ValueError as error:
        raise ValueError("reporter-lease configs must be inside the repository") from error
    raw = resolved.read_bytes()
    if require_committed:
        committed = subprocess.check_output(
            ["git", "show", f"{LAUNCH_STATE[0]}:{relative.as_posix()}"], cwd=ROOT,
        )
        if raw != committed:
            raise RuntimeError(f"{relative} differs from the launch commit")
    return raw


def load_configs(
    path: Path, *, require_committed: bool,
) -> tuple[dict[str, Any], bytes, dict[str, Any], bytes, Path, dict[str, Any], bytes, Path]:
    raw = _repository_bytes(path, require_committed=require_committed)
    parsed = yaml.safe_load(raw)
    if not isinstance(parsed, Mapping):
        raise ValueError("reporter-lease config must be a mapping")
    config = validate_reporter_lease_config(parsed)
    base_path = ROOT / config["base_pilot"]["path"]
    base_raw = _repository_bytes(base_path, require_committed=require_committed)
    if _sha256(base_raw) != config["base_pilot"]["sha256"]:
        raise ValueError("reporter-lease base config digest changed")
    base_parsed = yaml.safe_load(base_raw)
    if not isinstance(base_parsed, Mapping):
        raise ValueError("finite-hop base config must be a mapping")
    base = validate_finite_hop_config(base_parsed)
    parent_path = ROOT / base["parent_task"]["path"]
    parent_raw = _repository_bytes(parent_path, require_committed=require_committed)
    if _sha256(parent_raw) != base["parent_task"]["sha256"]:
        raise ValueError("reporter-lease parent config digest changed")
    parent_parsed = yaml.safe_load(parent_raw)
    if (
        not isinstance(parent_parsed, Mapping)
        or parent_parsed.get("schema") != "autorole.spatial-event-opportunity-pilot.v2"
        or parent_parsed.get("sources", {}).get("freiburg_weather", {}).get("channel")
        != "Ta_deg_C"
        or parent_parsed.get("split", {}).get("test_partition_used") is not False
    ):
        raise ValueError("reporter-lease parent task boundary changed")
    return (
        config, raw, base, base_raw, base_path,
        dict(parent_parsed), parent_raw, parent_path,
    )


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
        raise RuntimeError(f"reporter-lease pilot requires a clean tree: {LAUNCH_STATE[1]}")
    loaded = load_configs(config_path, require_committed=True)
    config, config_raw, base, base_raw, base_path, parent, parent_raw, parent_path = loaded
    output = _safe_output(ROOT / config["output_json"])
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed before reporter-lease compute")
    dataset = load_freiburg_weather_dataset(data_root)
    source = prepare_spatial_source(
        dataset, "freiburg_weather", "Ta_deg_C", parent["preprocessing"],
        resample_seed=int(parent["event_process"]["background_resample_seed"]),
        native_change_threshold=float(
            parent["native_change_diagnostic"]["threshold_abs_standardized_innovation"]
        ),
    )
    result = run_reporter_lease_pilot(source, config, base, parent)
    if (
        _repository_state() != LAUNCH_STATE or config_path.read_bytes() != config_raw
        or base_path.read_bytes() != base_raw or parent_path.read_bytes() != parent_raw
    ):
        raise RuntimeError("repository or configs changed during reporter-lease compute")
    retained = {
        **result, "config": config, "config_file_sha256": _sha256(config_raw),
        "base_config_file_sha256": _sha256(base_raw),
        "parent_config_file_sha256": _sha256(parent_raw),
        "provenance": {
            "git_commit": LAUNCH_STATE[0], "git_status_short": list(LAUNCH_STATE[1]),
            "command": sys.argv, "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "repository_and_configs_verified_before_and_after": True,
            "source_identity": dataset.metadata["source"], "test_partition_used": False,
            "numerical_threads": 1, "analytic_transport_only": True,
            "simulator_firmware_or_hardware_used": False,
        },
    }
    _exclusive_json(output, retained)
    return retained


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--actual", action="store_true")
    args = parser.parse_args(argv)
    try:
        config, *_ = load_configs(args.config.resolve(), require_committed=False)
        if not args.actual:
            print(json.dumps({
                "ready": True, "scientific_run": False, "writes_output": False,
                "fit_seeds": 3, "validation_cells": 30, "arms_per_cell": 9,
                "source": "freiburg_weather", "test_partition_used": False,
                "analytic_transport_only": True, "simulator_firmware_or_hardware_used": False,
            }, sort_keys=True))
            return 0
        retained = run(args.config.resolve(), resolve_data_root(args.data_root))
        print(json.dumps({
            "decision": retained["gate"]["decision"],
            "selected_cadence": retained.get("selected_cadence"),
            "primary_means": retained["gate"].get("primary_means"),
            "output_json": config["output_json"],
        }, sort_keys=True, allow_nan=False))
        return 0
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, yaml.YAMLError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
