#!/usr/bin/env python3
"""Run the bounded BattLeDIM selector-by-statistic continuous alarm matrix."""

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
DEFAULT_CONFIG = ROOT / "configs/tasks/battledim_continuous_mechanism_matrix.yaml"
OUTPUT_ROOT = ROOT / "outputs/p1r_battledim"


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
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_thread_variable] = "1"
sys.path.insert(0, str(ROOT / "src"))

from autorole.data.battledim import load_battledim_dataset  # noqa: E402
from autorole.data.battledim_continuous_matrix import (  # noqa: E402
    run_continuous_mechanism_matrix,
)
from autorole.data.battledim_continuous_matrix_config import (  # noqa: E402
    load_continuous_matrix_config_text,
)
from autorole.data.paths import resolve_data_root  # noqa: E402


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _repository_bytes(path: Path, *, require_committed: bool) -> bytes:
    resolved = path.resolve()
    try:
        relative = resolved.relative_to(ROOT)
    except ValueError as error:
        raise ValueError("BattLeDIM matrix inputs must remain in the repository") from error
    raw = resolved.read_bytes()
    if require_committed:
        committed = subprocess.check_output(
            ["git", "show", f"{LAUNCH_STATE[0]}:{relative.as_posix()}"], cwd=ROOT
        )
        if raw != committed:
            raise RuntimeError(f"{relative} differs from the launch commit")
    return raw


def _strict_json(raw: bytes, label: str) -> dict[str, Any]:
    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        value: dict[str, Any] = {}
        for key, item in items:
            if key in value:
                raise ValueError(f"duplicate JSON key in {label}: {key}")
            value[key] = item
        return value

    value = json.loads(
        raw,
        object_pairs_hook=pairs,
        parse_constant=lambda item: (_ for _ in ()).throw(ValueError(item)),
    )
    if not isinstance(value, dict):
        raise ValueError(f"{label} is not a JSON object")
    return value


def load_inputs(
    config_path: Path, *, require_committed: bool
) -> tuple[dict[str, Any], list[tuple[Path, bytes]]]:
    config_raw = _repository_bytes(config_path, require_committed=require_committed)
    config = load_continuous_matrix_config_text(config_raw.decode("utf-8"))
    source = config["source"]
    inputs = [(config_path, config_raw)]
    for path_key, hash_key in (
        ("task_semantics_config", "task_semantics_config_sha256"),
        ("task_semantics_result", "task_semantics_result_sha256"),
        ("matched_detection_result", "matched_detection_result_sha256"),
    ):
        path = ROOT / source[path_key]
        raw = (
            _repository_bytes(path, require_committed=require_committed)
            if path_key.endswith("config")
            else path.read_bytes()
        )
        if path.is_symlink() or _sha(raw) != source[hash_key]:
            raise ValueError(f"BattLeDIM matrix parent changed: {path_key}")
        inputs.append((path, raw))
    task_result = _strict_json(inputs[2][1], "task-semantics result")
    matched_result = _strict_json(inputs[3][1], "matched-detection result")
    if task_result.get("decision") != "REWORK_CONTINUOUS_MULTI_EVENT_TASK_BEFORE_MODEL_SELECTION":
        raise ValueError("BattLeDIM task-semantics decision changed")
    if matched_result.get("gate", {}).get("decision") != (
        "CLOSE_BATTLEDIM_CURRENT_LOCAL_SCORE_REPORTING_FAMILY"
    ):
        raise ValueError("BattLeDIM matched-detection decision changed")
    return config, inputs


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
        raise RuntimeError(f"BattLeDIM matrix requires a clean tree: {LAUNCH_STATE[1]}")
    config, inputs = load_inputs(config_path, require_committed=True)
    output = _safe_output(ROOT / config["output_json"])
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed before BattLeDIM matrix compute")
    started = time.monotonic()
    data = load_battledim_dataset(data_root)
    result = run_continuous_mechanism_matrix(data, config)
    elapsed = time.monotonic() - started
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed during BattLeDIM matrix compute")
    if any(path.read_bytes() != raw for path, raw in inputs):
        raise RuntimeError("BattLeDIM matrix inputs changed during compute")
    retained = {
        **result,
        "config": config,
        "input_file_sha256": {
            path.relative_to(ROOT).as_posix(): _sha(raw) for path, raw in inputs
        },
        "provenance": {
            "git_commit": LAUNCH_STATE[0],
            "git_status_short": list(LAUNCH_STATE[1]),
            "command": sys.argv,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "wall_time_seconds": elapsed,
            "repository_inputs_verified_before_and_after": True,
            "source_identity": data.sensors.metadata["source"],
            "evaluation_2019_opened": False,
            "validation_outcomes_already_consumed": True,
            "fresh_or_confirmatory_claim": False,
            "numerical_threads": 1,
            "learner_simulator_firmware_or_hardware_used": False,
        },
    }
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed before BattLeDIM matrix publication")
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
        legal_cells = len(config["selectors"]["roster"]) * len(
            config["statistics"]["legal_roster"]
        )
        grid_rows = (
            legal_cells + len(config["statistics"]["privileged_roster"])
        ) * len(config["alarm_grid"]["threshold_background_quantiles"]) * len(
            config["alarm_grid"]["persistence_steps"]
        ) * len(config["alarm_grid"]["rearm_below_steps"])
        print(
            json.dumps(
                {
                    "ready": True,
                    "scientific_run": False,
                    "writes_output": False,
                    "opens_source_data": False,
                    "evaluation_2019_opened": False,
                    "validation_already_consumed": True,
                    "legal_selector_statistic_cells": legal_cells,
                    "privileged_diagnostic_cells": len(
                        config["statistics"]["privileged_roster"]
                    ),
                    "retained_grid_rows": grid_rows,
                    "training": False,
                    "learner": False,
                    "hardware": False,
                },
                sort_keys=True,
            )
        )
        return 0
    retained = run(args.config.resolve(), resolve_data_root(args.data_root))
    print(
        json.dumps(
            {
                "decision": retained["decision"],
                "output": config["output_json"],
                "grid_cells": len(retained["complete_grid"]),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
