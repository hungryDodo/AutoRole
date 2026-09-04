#!/usr/bin/env python3
"""Run the consumed-year BattLeDIM robust-quantile root-cause matrix."""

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
DEFAULT_CONFIG = ROOT / "configs/tasks/battledim_robust_quantile_diagnostic.yaml"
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
from autorole.data.battledim_common_mode_config import (  # noqa: E402
    load_common_mode_config_text,
)
from autorole.data.battledim_held_year import load_battledim_2019  # noqa: E402
from autorole.data.battledim_online_calibration_config import (  # noqa: E402
    load_online_calibration_config_text,
)
from autorole.data.battledim_robust_quantile import (  # noqa: E402
    run_robust_quantile_diagnostic,
)
from autorole.data.battledim_robust_quantile_config import (  # noqa: E402
    load_robust_quantile_config_text,
)
from autorole.data.paths import resolve_data_root  # noqa: E402


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _repository_bytes(path: Path, *, require_committed: bool) -> bytes:
    resolved = path.resolve()
    try:
        relative = resolved.relative_to(ROOT)
    except ValueError as error:
        raise ValueError("BattLeDIM robust-quantile inputs must remain in the repository") from error
    if resolved.is_symlink():
        raise ValueError("BattLeDIM robust-quantile input cannot be a symlink")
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
        result: dict[str, Any] = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"duplicate JSON key in {label}: {key}")
            result[key] = value
        return result

    value = json.loads(
        raw,
        object_pairs_hook=pairs,
        parse_constant=lambda item: (_ for _ in ()).throw(ValueError(item)),
    )
    if not isinstance(value, dict):
        raise ValueError(f"{label} is not a JSON object")
    return value


def _load_inputs(
    config_path: Path, *, require_committed: bool
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], list[tuple[Path, bytes]]]:
    config_raw = _repository_bytes(config_path, require_committed=require_committed)
    config = load_robust_quantile_config_text(config_raw.decode("utf-8"))
    source = config["source"]
    parent_config_path = ROOT / source["parent_config"]
    parent_config_raw = _repository_bytes(parent_config_path, require_committed=require_committed)
    if _sha(parent_config_raw) != source["parent_config_sha256"]:
        raise ValueError("BattLeDIM robust-quantile parent config changed")
    online_config = load_online_calibration_config_text(parent_config_raw.decode("utf-8"))
    common_config_path = ROOT / source["common_mode_config"]
    common_config_raw = _repository_bytes(common_config_path, require_committed=require_committed)
    if _sha(common_config_raw) != source["common_mode_config_sha256"]:
        raise ValueError("BattLeDIM robust-quantile common-mode config changed")
    common_config = load_common_mode_config_text(common_config_raw.decode("utf-8"))
    if online_config["source"]["parent_config"] != source["common_mode_config"]:
        raise ValueError("BattLeDIM robust-quantile parent chain changed")
    parent_result_path = ROOT / source["parent_result"]
    parent_result_raw = _repository_bytes(parent_result_path, require_committed=False)
    if _sha(parent_result_raw) != source["parent_result_sha256"]:
        raise ValueError("BattLeDIM robust-quantile parent result changed")
    parent_result = _strict_json(parent_result_raw, "BattLeDIM online-calibration parent")
    if parent_result.get("decision") != (
        "CALIBRATION_LIMITED_ROOT_CAUSE_ON_CONSUMED_YEAR__SEEK_INDEPENDENT_CONFIRMATION"
    ):
        raise ValueError("BattLeDIM robust-quantile parent decision changed")
    return config, common_config, parent_result, [
        (config_path, config_raw),
        (parent_config_path, parent_config_raw),
        (common_config_path, common_config_raw),
        (parent_result_path, parent_result_raw),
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
        raise RuntimeError(
            f"BattLeDIM robust-quantile run requires a clean tree: {LAUNCH_STATE[1]}"
        )
    config, common_config, parent_result, inputs = _load_inputs(
        config_path, require_committed=True
    )
    output = _safe_output(ROOT / config["output_json"])
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed before BattLeDIM robust-quantile compute")
    development = load_battledim_dataset(data_root)
    held = load_battledim_2019(development, data_root)
    started = time.monotonic()
    result = run_robust_quantile_diagnostic(
        development, held, common_config, config, parent_result
    )
    elapsed = time.monotonic() - started
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed during BattLeDIM robust-quantile compute")
    if any(path.read_bytes() != raw for path, raw in inputs):
        raise RuntimeError("BattLeDIM robust-quantile inputs changed during compute")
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
            "development_2018_consumed": True,
            "diagnostic_2019_consumed": True,
            "fresh_evaluation": False,
            "parallel_mechanism_matrix": True,
            "numerical_threads": 1,
            "learner_simulator_firmware_radio_energy_or_hardware_used": False,
        },
    }
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed before BattLeDIM robust-quantile publication")
    _exclusive_json(output, retained)
    return retained


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--actual", action="store_true")
    args = parser.parse_args(argv)
    config = load_robust_quantile_config_text(
        args.config.resolve().read_text(encoding="utf-8")
    )
    if not args.actual:
        print(
            json.dumps(
                {
                    "ready": True,
                    "scientific_run": False,
                    "writes_output": False,
                    "legal_families": len(config["families"]["legal"]),
                    "privileged_families": len(config["families"]["privileged"]),
                    "development_grid_points": 34,
                    "development_cases": 8,
                    "diagnostic_cases": 6,
                    "fresh_evaluation": False,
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
                "cases_passing": result["paired_gate"]["cases_passing"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
