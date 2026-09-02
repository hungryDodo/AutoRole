#!/usr/bin/env python3
"""Run the no-refit onset-phase audit for the eight-step reporter lease."""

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
DEFAULT_CONFIG = ROOT / "configs/tasks/spatial_event_reporter_lease_phase_pilot.yaml"
OUTPUT_ROOT = ROOT / "outputs/p1r_spatial"


def _repository_state() -> tuple[str, tuple[str, ...]]:
    return (
        subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        tuple(subprocess.check_output(
            ["git", "status", "--porcelain=v1", "--untracked-files=all"], cwd=ROOT, text=True,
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
from autorole.data.spatial_event_reporter_lease import validate_reporter_lease_config  # noqa: E402
from autorole.data.spatial_event_reporter_lease_phase import (  # noqa: E402
    run_reporter_lease_phase_pilot,
    validate_reporter_lease_phase_config,
)
from autorole.data.spatial_event_task import prepare_spatial_source  # noqa: E402


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _repository_bytes(path: Path, *, require_committed: bool) -> bytes:
    resolved = path.resolve()
    try:
        relative = resolved.relative_to(ROOT)
    except ValueError as error:
        raise ValueError("phase-audit configs must be inside the repository") from error
    raw = resolved.read_bytes()
    if require_committed:
        committed = subprocess.check_output(
            ["git", "show", f"{LAUNCH_STATE[0]}:{relative.as_posix()}"], cwd=ROOT,
        )
        if raw != committed:
            raise RuntimeError(f"{relative} differs from the launch commit")
    return raw


def _yaml_mapping(raw: bytes, label: str) -> dict[str, Any]:
    parsed = yaml.safe_load(raw)
    if not isinstance(parsed, Mapping):
        raise ValueError(f"{label} must be a mapping")
    return dict(parsed)


def load_configs(
    path: Path, *, require_committed: bool,
) -> tuple[dict[str, Any], list[tuple[Path, bytes]], dict[str, Any], dict[str, Any], dict[str, Any]]:
    raw = _repository_bytes(path, require_committed=require_committed)
    config = validate_reporter_lease_phase_config(_yaml_mapping(raw, "phase config"))
    lease_path = ROOT / config["parent_lease"]["config_path"]
    lease_raw = _repository_bytes(lease_path, require_committed=require_committed)
    if _sha256(lease_raw) != config["parent_lease"]["config_sha256"]:
        raise ValueError("phase parent lease config digest changed")
    lease = validate_reporter_lease_config(_yaml_mapping(lease_raw, "lease config"))
    base_path = ROOT / lease["base_pilot"]["path"]
    base_raw = _repository_bytes(base_path, require_committed=require_committed)
    if _sha256(base_raw) != lease["base_pilot"]["sha256"]:
        raise ValueError("phase finite-hop base config digest changed")
    base = validate_finite_hop_config(_yaml_mapping(base_raw, "finite-hop config"))
    parent_path = ROOT / base["parent_task"]["path"]
    parent_raw = _repository_bytes(parent_path, require_committed=require_committed)
    if _sha256(parent_raw) != base["parent_task"]["sha256"]:
        raise ValueError("phase task parent config digest changed")
    parent = _yaml_mapping(parent_raw, "spatial-event parent config")
    if (
        parent.get("schema") != "autorole.spatial-event-opportunity-pilot.v2"
        or parent.get("sources", {}).get("freiburg_weather", {}).get("channel") != "Ta_deg_C"
        or parent.get("split", {}).get("test_partition_used") is not False
    ):
        raise ValueError("phase spatial-event parent boundary changed")
    return config, [
        (path, raw), (lease_path, lease_raw), (base_path, base_raw), (parent_path, parent_raw),
    ], lease, base, parent


def _load_parent_result(config: Mapping[str, Any]) -> tuple[Path, bytes, dict[str, Any]]:
    path = ROOT / str(config["parent_lease"]["result_path"])
    raw = path.read_bytes()
    if _sha256(raw) != config["parent_lease"]["result_sha256"]:
        raise ValueError("phase parent lease raw result digest changed")
    parsed = json.loads(raw)
    if (
        not isinstance(parsed, Mapping)
        or parsed.get("selected_cadence") != config["parent_lease"]["selected_cadence"]
        or parsed.get("gate", {}).get("decision") != "GO_PERSISTENT_REPORTER_LEASE"
        or parsed.get("config_file_sha256") != config["parent_lease"]["config_sha256"]
    ):
        raise ValueError("phase parent lease evidence identity changed")
    return path, raw, dict(parsed)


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
        raise RuntimeError(f"phase audit requires a clean tree: {LAUNCH_STATE[1]}")
    config, files, lease, base, parent = load_configs(config_path, require_committed=True)
    parent_path, parent_raw, _ = _load_parent_result(config)
    output = _safe_output(ROOT / config["output_json"])
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed before phase-audit compute")
    dataset = load_freiburg_weather_dataset(data_root)
    source = prepare_spatial_source(
        dataset, "freiburg_weather", "Ta_deg_C", parent["preprocessing"],
        resample_seed=int(parent["event_process"]["background_resample_seed"]),
        native_change_threshold=float(
            parent["native_change_diagnostic"]["threshold_abs_standardized_innovation"]
        ),
    )
    result = run_reporter_lease_phase_pilot(source, config, lease, base, parent)
    if (
        _repository_state() != LAUNCH_STATE
        or any(path.read_bytes() != raw for path, raw in files)
        or parent_path.read_bytes() != parent_raw
    ):
        raise RuntimeError("repository, configs, or parent evidence changed during phase audit")
    retained = {
        **result, "config": config,
        "config_file_sha256": _sha256(files[0][1]),
        "lease_config_file_sha256": _sha256(files[1][1]),
        "base_config_file_sha256": _sha256(files[2][1]),
        "parent_config_file_sha256": _sha256(files[3][1]),
        "parent_result_sha256": _sha256(parent_raw),
        "provenance": {
            "git_commit": LAUNCH_STATE[0], "git_status_short": list(LAUNCH_STATE[1]),
            "command": sys.argv, "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "repository_configs_and_parent_verified_before_and_after": True,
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
                "phase_offsets": 8, "case_groups": 120, "arms_per_group": 8,
                "refit_or_reselection": False, "test_partition_used": False,
                "analytic_transport_only": True, "simulator_firmware_or_hardware_used": False,
            }, sort_keys=True))
            return 0
        retained = run(args.config.resolve(), resolve_data_root(args.data_root))
        print(json.dumps({
            "decision": retained["gate"]["decision"],
            "passing_phases": retained["gate"]["passing_phases"],
            "phase_rows": retained["gate"]["phase_rows"],
            "output_json": config["output_json"],
        }, sort_keys=True, allow_nan=False))
        return 0
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, yaml.YAMLError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
