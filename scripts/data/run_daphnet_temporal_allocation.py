#!/usr/bin/env python3
"""Run the bounded Daphnet equal-budget temporal-allocation ceiling."""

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
DEFAULT_CONFIG = ROOT / "configs/tasks/daphnet_temporal_high_rate_allocation_ceiling.yaml"
OUTPUT_ROOT = ROOT / "outputs/p1r_daphnet"


def _repository_state() -> tuple[str, tuple[str, ...]]:
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    status = tuple(subprocess.check_output(
        ["git", "status", "--porcelain=v1", "--untracked-files=all"], cwd=ROOT, text=True,
    ).splitlines())
    return head, status


LAUNCH_STATE = _repository_state()
sys.path.insert(0, str(ROOT / "src"))

import yaml  # noqa: E402
from autorole.data.daphnet import (  # noqa: E402
    ARCHIVE_BYTES, ARCHIVE_SHA256, build_epochs, load_train_subjects,
)
from autorole.train.daphnet_temporal_allocation import (  # noqa: E402
    run_temporal_ceiling, validate_config,
)


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def load_config(path: Path) -> tuple[dict[str, Any], bytes]:
    raw = path.read_bytes()
    parsed = yaml.safe_load(raw)
    if not isinstance(parsed, Mapping):
        raise ValueError("Daphnet temporal config must be a mapping")
    config = validate_config(parsed)
    data = config["data"]
    if data["archive_sha256"] != ARCHIVE_SHA256 or data["archive_bytes"] != ARCHIVE_BYTES:
        raise ValueError("Daphnet config archive identity disagrees with source adapter")
    return config, raw


def _safe_output(path: Path) -> Path:
    resolved = path.resolve(strict=False)
    if resolved.parent != OUTPUT_ROOT.resolve():
        raise ValueError(f"output must be a direct child of {OUTPUT_ROOT}")
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"output already exists: {path}")
    return resolved


def _exclusive_json(path: Path, value: Mapping[str, Any]) -> None:
    raw = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(path, flags, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(raw)
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def run(config_path: Path, data_root: Path, output_path: Path) -> dict[str, Any]:
    if LAUNCH_STATE[1]:
        raise RuntimeError(f"Daphnet temporal run requires a clean launch tree: {LAUNCH_STATE[1]}")
    output = _safe_output(output_path)
    config, config_raw = load_config(config_path)
    historical_path = ROOT / config["historical_reproduction"]["source_evidence"]
    historical_raw = historical_path.read_bytes()
    if _sha256(historical_raw) != config["historical_reproduction"]["source_sha256"]:
        raise ValueError("retained Daphnet historical evidence changed")
    archive = data_root / config["data"]["archive_relpath"]
    if _repository_state() != LAUNCH_STATE or config_path.read_bytes() != config_raw:
        raise RuntimeError("repository or config changed before Daphnet temporal compute")
    data = load_train_subjects(archive)
    epochs = build_epochs(data, epoch_samples=config["data"]["epoch_samples"])
    result = run_temporal_ceiling(data, epochs, config)
    if _repository_state() != LAUNCH_STATE or config_path.read_bytes() != config_raw:
        raise RuntimeError("repository or config changed during Daphnet temporal compute")
    retained = {
        **result,
        "schema": "autorole.daphnet-temporal-allocation-retained.v1",
        "config": config,
        "config_file_sha256": _sha256(config_raw),
        "provenance": {
            "git_commit": LAUNCH_STATE[0],
            "git_status_short": list(LAUNCH_STATE[1]),
            "command": sys.argv,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "repository_and_config_verified_before_and_after": True,
            "historical_evidence_sha256": _sha256(historical_raw),
            "opened_members": list(data.opened_members),
            "numerical_threads": 1,
        },
    }
    _exclusive_json(output, retained)
    return retained


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-root", type=Path, default=ROOT.parent / "datasets")
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    try:
        config, _ = load_config(args.config)
        configured_output = ROOT / config["output_json"]
        output = args.output_json or configured_output
        if args.output_json is not None and args.output_json.resolve(strict=False) != configured_output.resolve(strict=False):
            raise ValueError("Daphnet temporal output must match the frozen config")
        if not args.execute:
            print(json.dumps({
                "ready": True,
                "scientific_run": False,
                "writes_output": False,
                "task_id": config["task_id"],
                "opened_subjects_on_execute": config["data"]["opened_subjects"],
                "reserved_subjects_opened": [],
                "current_label_oracle": True,
                "admission_eligible": False,
                "hardware": False,
            }, sort_keys=True, allow_nan=False))
            return 0
        retained = run(args.config, args.data_root, output)
        print(json.dumps({
            "decision": retained["decision"],
            "aggregate": retained["result"]["aggregate"],
            "output_json": str(output),
        }, sort_keys=True, allow_nan=False))
        return 0
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, yaml.YAMLError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
