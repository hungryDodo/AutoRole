#!/usr/bin/env python3
"""Run the post-fit Freiburg temporal-summary communication matrix."""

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
DEFAULT_CONFIG = ROOT / "configs/tasks/spatial_event_temporal_summary_fit_rework.yaml"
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
for _thread_variable in (
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"
):
    os.environ[_thread_variable] = "1"
sys.path.insert(0, str(ROOT / "src"))

import yaml  # noqa: E402
from autorole.data.freiburg_weather import load_freiburg_weather_dataset  # noqa: E402
from autorole.data.paths import resolve_data_root  # noqa: E402
from autorole.data.spatial_event_finite_hop import validate_finite_hop_config  # noqa: E402
from autorole.data.spatial_event_task import prepare_spatial_source  # noqa: E402
from autorole.data.spatial_event_temporal_fit import validate_temporal_fit_config  # noqa: E402
from autorole.data.spatial_event_temporal_summary_contract import (  # noqa: E402
    validate_temporal_summary_config,
)
from autorole.data.spatial_event_temporal_summary_fit import (  # noqa: E402
    run_temporal_summary_fit_matrix,
)


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _yaml(raw: bytes, label: str) -> dict[str, Any]:
    value = yaml.safe_load(raw)
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be a mapping")
    return dict(value)


def _repository_bytes(path: Path, *, require_committed: bool) -> bytes:
    resolved = path.resolve()
    try:
        relative = resolved.relative_to(ROOT)
    except ValueError as error:
        raise ValueError("temporal summary configs must remain inside the repository") from error
    raw = resolved.read_bytes()
    if require_committed:
        committed = subprocess.check_output(
            ["git", "show", f"{LAUNCH_STATE[0]}:{relative.as_posix()}"], cwd=ROOT
        )
        if raw != committed:
            raise RuntimeError(f"{relative} differs from the launch commit")
    return raw


def load_inputs(
    path: Path, *, require_committed: bool,
) -> tuple[
    dict[str, Any], dict[str, Any], dict[str, Any], Mapping[str, Any],
    list[tuple[Path, bytes]], tuple[Path, bytes],
]:
    config_raw = _repository_bytes(path, require_committed=require_committed)
    config = validate_temporal_summary_config(_yaml(config_raw, "temporal summary config"))
    parsed: dict[str, dict[str, Any]] = {}
    files = [(path, config_raw)]
    for name in ("temporal_config", "finite_hop_config", "task_config"):
        identity = config["parents"][name]
        local = ROOT / identity["path"]
        raw = _repository_bytes(local, require_committed=require_committed)
        if _sha(raw) != identity["sha256"]:
            raise ValueError(f"{name} digest changed")
        parsed[name] = _yaml(raw, name)
        files.append((local, raw))
    validate_temporal_fit_config(parsed["temporal_config"])
    base = validate_finite_hop_config(parsed["finite_hop_config"])
    task = parsed["task_config"]
    if (
        task.get("schema") != "autorole.spatial-event-opportunity-pilot.v2"
        or task.get("sources", {}).get("freiburg_weather", {}).get("channel") != "Ta_deg_C"
        or task.get("split", {}).get("test_partition_used") is not False
        or tuple(task.get("event_process", {}).get("fit_seeds", ()))
        != tuple(config["fit_matrix"]["event_seeds"])
    ):
        raise ValueError("temporal summary parent task boundary changed")
    result_identity = config["parents"]["temporal_result"]
    result_path = ROOT / result_identity["path"]
    result_raw = result_path.read_bytes()
    if _sha(result_raw) != result_identity["sha256"]:
        raise ValueError("temporal summary parent result digest changed")
    parent = json.loads(
        result_raw, parse_constant=lambda token: (_ for _ in ()).throw(ValueError(token))
    )
    if (
        not isinstance(parent, Mapping)
        or parent.get("decision") != result_identity["decision"]
        or parent.get("config_file_sha256") != config["parents"]["temporal_config"]["sha256"]
        or parent.get("native_validation_values_used") is not False
        or parent.get("validation_event_seeds_used") is not False
        or parent.get("test_partition_used") is not False
    ):
        raise ValueError("temporal summary parent result semantics changed")
    return config, base, task, parent, files, (result_path, result_raw)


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
        raise RuntimeError(f"temporal summary matrix requires a clean tree: {LAUNCH_STATE[1]}")
    config, base, task, parent, files, parent_result = load_inputs(
        config_path, require_committed=True
    )
    output = _safe_output(ROOT / config["output_json"])
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed before temporal summary compute")
    dataset = load_freiburg_weather_dataset(data_root)
    source = prepare_spatial_source(
        dataset, "freiburg_weather", "Ta_deg_C", task["preprocessing"],
        resample_seed=int(task["event_process"]["background_resample_seed"]),
        native_change_threshold=float(
            task["native_change_diagnostic"]["threshold_abs_standardized_innovation"]
        ),
    )
    result = run_temporal_summary_fit_matrix(source, config, base, task, parent)
    if (
        _repository_state() != LAUNCH_STATE
        or any(path.read_bytes() != raw for path, raw in files)
        or parent_result[0].read_bytes() != parent_result[1]
    ):
        raise RuntimeError("repository, inputs, or parent evidence changed during temporal summary run")
    retained = {
        **result, "config": config, "config_file_sha256": _sha(files[0][1]),
        "temporal_config_file_sha256": _sha(files[1][1]),
        "base_config_file_sha256": _sha(files[2][1]),
        "task_config_file_sha256": _sha(files[3][1]),
        "parent_result_sha256": _sha(parent_result[1]),
        "source_calibration": source.calibration,
        "provenance": {
            "git_commit": LAUNCH_STATE[0], "git_status_short": list(LAUNCH_STATE[1]),
            "command": sys.argv, "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "repository_inputs_and_parent_verified_before_and_after": True,
            "source_identity": dataset.metadata["source"],
            "native_validation_values_used": False, "validation_event_seeds_used": False,
            "test_partition_used": False, "numerical_threads": 1,
            "post_fit_exploratory_design": True, "analytic_no_loss_transport_only": True,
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
    config, *_ = load_inputs(args.config.resolve(), require_committed=False)
    if not args.actual:
        print(json.dumps({
            "ready": True, "scientific_run": False, "writes_output": False,
            "fit_cases": config["fit_matrix"]["expected_cases"],
            "candidate_rows": config["fit_matrix"]["expected_candidate_rows"],
            "mechanisms": [row["id"] for row in config["temporal_mechanisms"]["variants"]],
            "parallel_protocols": [row["id"] for row in config["parallel_protocols"]["variants"]],
            "native_validation_values_used": False, "validation_event_seeds_used": False,
            "test_partition_used": False, "simulator_firmware_or_hardware_used": False,
        }, sort_keys=True))
        return 0
    retained = run(args.config.resolve(), resolve_data_root(args.data_root))
    print(json.dumps({
        "decision": retained["decision"],
        "selected_task_candidate": retained["selected_task_candidate"],
        "selected_system_candidate": retained["selected_system_candidate"],
        "output": config["output_json"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
