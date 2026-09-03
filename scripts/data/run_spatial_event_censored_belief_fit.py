#!/usr/bin/env python3
"""Run the fit-only Freiburg censored-score belief diagnostic."""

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
DEFAULT_CONFIG = ROOT / "configs/tasks/spatial_event_censored_belief_fit_diagnostic.yaml"
OUTPUT_ROOT = ROOT / "outputs/p1r_spatial"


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
for _thread_variable in (
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"
):
    os.environ[_thread_variable] = "1"
sys.path.insert(0, str(ROOT / "src"))

import yaml  # noqa: E402
from autorole.data.freiburg_weather import load_freiburg_weather_dataset  # noqa: E402
from autorole.data.paths import resolve_data_root  # noqa: E402
from autorole.data.spatial_event_censored_fit import (  # noqa: E402
    run_censored_fit_diagnostic,
    validate_censored_fit_config,
)
from autorole.data.spatial_event_finite_hop import validate_finite_hop_config  # noqa: E402
from autorole.data.spatial_event_task import prepare_spatial_source  # noqa: E402
from autorole.data.spatial_event_triggered_config import (  # noqa: E402
    validate_event_triggered_config,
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
        raise ValueError("censored fit configs must be inside the repository") from error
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
    dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any],
    list[tuple[Path, bytes]], tuple[Path, bytes],
]:
    config_raw = _repository_bytes(path, require_committed=require_committed)
    config = validate_censored_fit_config(_yaml(config_raw, "censored fit config"))
    parsed: dict[str, dict[str, Any]] = {}
    files = [(path, config_raw)]
    for name in ("trigger_config", "finite_hop_config", "task_config"):
        identity = config["parents"][name]
        local = ROOT / identity["path"]
        raw = _repository_bytes(local, require_committed=require_committed)
        if _sha(raw) != identity["sha256"]:
            raise ValueError(f"{name} digest changed")
        parsed[name] = _yaml(raw, name)
        files.append((local, raw))
    trigger = validate_event_triggered_config(parsed["trigger_config"])
    base = validate_finite_hop_config(parsed["finite_hop_config"])
    task = parsed["task_config"]
    if (
        task.get("schema") != "autorole.spatial-event-opportunity-pilot.v2"
        or task.get("sources", {}).get("freiburg_weather", {}).get("channel") != "Ta_deg_C"
        or task.get("split", {}).get("test_partition_used") is not False
        or trigger["fit"]["event_seeds"] != config["fit"]["event_seeds"]
        or trigger["fit"]["phase_offsets"] != config["fit"]["phase_offsets"]
        or trigger["validation"]["effective_cells"] != config["fit"]["effective_cells"]
        or trigger["local_trigger"]["active_threshold_code"]
        != config["trigger"]["active_threshold_code"]
        or trigger["local_trigger"]["maximum_silence_while_active_steps"]
        != config["trigger"]["maximum_silence_steps"]
    ):
        raise ValueError("censored fit parent task or trigger boundary changed")
    result_identity = config["parents"]["trigger_result"]
    result_path = ROOT / result_identity["path"]
    result_raw = result_path.read_bytes()
    if _sha(result_raw) != result_identity["sha256"]:
        raise ValueError("censored fit parent result digest changed")
    result = json.loads(result_raw)
    if (
        not isinstance(result, Mapping)
        or result.get("gate", {}).get("decision") != result_identity["decision"]
        or result.get("selected_delta_code")
        != config["trigger"]["inherited_selected_delta_code"]
        or result.get("config_file_sha256")
        != config["parents"]["trigger_config"]["sha256"]
    ):
        raise ValueError("censored fit parent result semantics changed")
    return config, trigger, base, task, files, (result_path, result_raw)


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
        raise RuntimeError(f"censored fit diagnostic requires a clean tree: {LAUNCH_STATE[1]}")
    config, _, base, task, files, parent_result = load_inputs(
        config_path, require_committed=True
    )
    output = _safe_output(ROOT / config["output_json"])
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed before censored fit compute")
    dataset = load_freiburg_weather_dataset(data_root)
    source = prepare_spatial_source(
        dataset,
        "freiburg_weather",
        "Ta_deg_C",
        task["preprocessing"],
        resample_seed=int(task["event_process"]["background_resample_seed"]),
        native_change_threshold=float(
            task["native_change_diagnostic"]["threshold_abs_standardized_innovation"]
        ),
    )
    result = run_censored_fit_diagnostic(source, config, base, task)
    if (
        _repository_state() != LAUNCH_STATE
        or any(path.read_bytes() != raw for path, raw in files)
        or parent_result[0].read_bytes() != parent_result[1]
    ):
        raise RuntimeError("repository, inputs, or parent evidence changed during compute")
    retained = {
        **result,
        "config": config,
        "config_file_sha256": _sha(files[0][1]),
        "trigger_config_file_sha256": _sha(files[1][1]),
        "base_config_file_sha256": _sha(files[2][1]),
        "task_config_file_sha256": _sha(files[3][1]),
        "parent_result_sha256": _sha(parent_result[1]),
        "source_calibration": source.calibration,
        "provenance": {
            "git_commit": LAUNCH_STATE[0],
            "git_status_short": list(LAUNCH_STATE[1]),
            "command": sys.argv,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "repository_inputs_and_parent_verified_before_and_after": True,
            "source_identity": dataset.metadata["source"],
            "native_validation_values_used": False,
            "validation_event_seeds_used": False,
            "test_partition_used": False,
            "numerical_threads": 1,
            "analytic_no_loss_transport_only": True,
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
            "ready": True,
            "scientific_run": False,
            "writes_output": False,
            "fit_cases": config["fit"]["expected_cases"],
            "candidates": config["candidates"],
            "native_validation_values_used": False,
            "validation_event_seeds_used": False,
            "test_partition_used": False,
            "simulator_firmware_or_hardware_used": False,
        }, sort_keys=True))
        return 0
    retained = run(args.config.resolve(), resolve_data_root(args.data_root))
    print(json.dumps({
        "decision": retained["decision"],
        "selected_candidate": retained["selected_candidate"],
        "output": config["output_json"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
