#!/usr/bin/env python3
"""Run the paired BattLeDIM persistent-selector by temporal-detector matrix."""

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
DEFAULT_CONFIG = ROOT / "configs/tasks/battledim_persistent_selector_detector_matrix.yaml"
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
from autorole.data.battledim_continuous_matrix_config import (  # noqa: E402
    load_continuous_matrix_config_text,
)
from autorole.data.battledim_persistent_selector_detector_config import (  # noqa: E402
    load_persistent_matrix_config_text,
)
from autorole.data.battledim_persistent_selector_detector_matrix import (  # noqa: E402
    run_persistent_selector_detector_matrix,
)
from autorole.data.paths import resolve_data_root  # noqa: E402


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _repository_bytes(path: Path, *, require_committed: bool) -> bytes:
    resolved = path.resolve()
    try:
        relative = resolved.relative_to(ROOT)
    except ValueError as error:
        raise ValueError("BattLeDIM persistent-matrix inputs must remain in the repository") from error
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

    parsed = json.loads(
        raw,
        object_pairs_hook=pairs,
        parse_constant=lambda item: (_ for _ in ()).throw(ValueError(item)),
    )
    if not isinstance(parsed, dict):
        raise ValueError(f"{label} is not a JSON object")
    return parsed


def load_inputs(
    config_path: Path, *, require_committed: bool
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], list[tuple[Path, bytes]]]:
    config_raw = _repository_bytes(config_path, require_committed=require_committed)
    config = load_persistent_matrix_config_text(config_raw.decode("utf-8"))
    parent = config["parent"]
    root_config_path = ROOT / parent["root_cause_config"]
    root_result_path = ROOT / parent["root_cause_result"]
    matrix_config_path = ROOT / parent["continuous_matrix_config"]
    root_config_raw = _repository_bytes(root_config_path, require_committed=require_committed)
    matrix_config_raw = _repository_bytes(matrix_config_path, require_committed=require_committed)
    root_result_raw = root_result_path.read_bytes()
    if root_result_path.is_symlink():
        raise ValueError("BattLeDIM root-cause result cannot be a symlink")
    for raw, expected, label in (
        (root_config_raw, parent["root_cause_config_sha256"], "root-cause config"),
        (root_result_raw, parent["root_cause_result_sha256"], "root-cause result"),
        (matrix_config_raw, parent["continuous_matrix_config_sha256"], "matrix config"),
    ):
        if _sha(raw) != expected:
            raise ValueError(f"BattLeDIM {label} changed")
    matrix_config = load_continuous_matrix_config_text(matrix_config_raw.decode("utf-8"))
    root_result = _strict_json(root_result_raw, "false-alarm root-cause result")
    return config, matrix_config, root_result, [
        (config_path, config_raw),
        (root_config_path, root_config_raw),
        (root_result_path, root_result_raw),
        (matrix_config_path, matrix_config_raw),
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
        raise RuntimeError(f"BattLeDIM persistent matrix requires a clean tree: {LAUNCH_STATE[1]}")
    config, matrix_config, root_result, inputs = load_inputs(
        config_path, require_committed=True
    )
    output = _safe_output(ROOT / config["output_json"])
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed before BattLeDIM persistent-matrix compute")
    started = time.monotonic()
    data = load_battledim_dataset(data_root)
    result = run_persistent_selector_detector_matrix(
        data, matrix_config, root_result, config
    )
    elapsed = time.monotonic() - started
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed during BattLeDIM persistent-matrix compute")
    if any(path.read_bytes() != raw for path, raw in inputs):
        raise RuntimeError("BattLeDIM persistent-matrix inputs changed during compute")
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
        raise RuntimeError("repository changed before BattLeDIM persistent-matrix publication")
    _exclusive_json(output, retained)
    return retained


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--actual", action="store_true")
    args = parser.parse_args(argv)
    config, _, _, _ = load_inputs(args.config.resolve(), require_committed=False)
    if not args.actual:
        cells = len(config["selectors"]["controls"] + config["selectors"]["diagnostic"] + config["selectors"]["causal_candidates"]) * len(config["detectors"]["roster"])
        grid = config["alarm_grid"]
        rows = cells * len(grid["threshold_background_quantiles"]) * len(
            grid["persistence_steps"]
        ) * len(grid["rearm_below_steps"])
        print(
            json.dumps(
                {
                    "ready": True,
                    "scientific_run": False,
                    "writes_output": False,
                    "opens_source_data": False,
                    "evaluation_2019_opened": False,
                    "selector_detector_cells": cells,
                    "retained_grid_rows": rows,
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
                "gate": retained["gate"],
                "output": config["output_json"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
