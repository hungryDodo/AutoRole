#!/usr/bin/env python3
"""Run the Daphnet patient-local residual-risk pilot."""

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
DEFAULT_CONFIG = ROOT / "configs/tasks/daphnet_patient_local_residual_risk.yaml"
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
from autorole.data.daphnet import build_epochs, load_train_subjects  # noqa: E402
from autorole.train.daphnet_patient_local_residual_risk import (  # noqa: E402
    residual_recipe_grid,
    run_patient_local_residual_risk,
    validate_patient_residual_config,
)


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def load_config(path: Path) -> tuple[dict[str, Any], bytes]:
    raw = path.read_bytes()
    parsed = yaml.safe_load(raw)
    if not isinstance(parsed, Mapping):
        raise ValueError("Daphnet patient-residual config must be a mapping")
    return validate_patient_residual_config(parsed), raw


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


def _prior_results(config: Mapping[str, Any]) -> tuple[dict[str, str], dict[str, Any]]:
    digests = {}
    retained_adapter = None
    for name, binding in config["prior_evidence"].items():
        path = ROOT / binding["path"]
        raw = path.read_bytes()
        digest = _sha256(raw)
        if digest != binding["sha256"]:
            raise ValueError(f"Daphnet patient-residual prior evidence changed: {name}")
        digests[name] = digest
        if name == "shared_adapter":
            parsed = json.loads(raw)
            if not isinstance(parsed, Mapping):
                raise ValueError("Daphnet patient-residual shared adapter is invalid")
            retained_adapter = dict(parsed)
    if retained_adapter is None:
        raise ValueError("Daphnet patient-residual shared adapter is missing")
    return digests, retained_adapter


def run(config_path: Path, data_root: Path, output_path: Path) -> dict[str, Any]:
    if LAUNCH_STATE[1]:
        raise RuntimeError(f"Daphnet patient-residual run requires a clean launch tree: {LAUNCH_STATE[1]}")
    output = _safe_output(output_path)
    config, config_raw = load_config(config_path)
    prior_digests, retained_adapter = _prior_results(config)
    archive = data_root / config["data"]["archive_relpath"]
    if _repository_state() != LAUNCH_STATE or config_path.read_bytes() != config_raw:
        raise RuntimeError("repository or config changed before patient-residual compute")
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        if os.environ.get(variable) != "1":
            raise RuntimeError(f"Daphnet patient-residual run requires {variable}=1")
    data = load_train_subjects(archive)
    epochs = build_epochs(data, epoch_samples=config["data"]["epoch_samples"])
    result = run_patient_local_residual_risk(
        data, epochs, config, retained_adapter)
    if _repository_state() != LAUNCH_STATE or config_path.read_bytes() != config_raw:
        raise RuntimeError("repository or config changed during patient-residual compute")
    retained = {
        **result,
        "schema": "autorole.daphnet-patient-local-residual-risk-retained.v1",
        "config": config,
        "config_file_sha256": _sha256(config_raw),
        "provenance": {
            "git_commit": LAUNCH_STATE[0],
            "git_status_short": list(LAUNCH_STATE[1]),
            "command": sys.argv,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "repository_and_config_verified_before_and_after": True,
            "prior_evidence_sha256": prior_digests,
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
        configured = ROOT / config["output_json"]
        output = args.output_json or configured
        if args.output_json is not None and output.resolve(strict=False) != configured.resolve(strict=False):
            raise ValueError("Daphnet patient-residual output must match the config")
        if not args.execute:
            print(json.dumps({
                "ready": True,
                "scientific_run": False,
                "writes_output": False,
                "task_id": config["task_id"],
                "candidate_recipes": len(residual_recipe_grid(config)),
                "blocked_calibration_folds": config["patient_residual"]["blocked_folds"],
                "network_admission_eligible": False,
                "reserved_subjects_opened": [],
                "hardware": False,
            }, sort_keys=True, allow_nan=False))
            return 0
        result = run(args.config, args.data_root, output)
        print(json.dumps({
            "decision": result["decision"],
            "aggregate": result["result"]["aggregate"],
            "output_json": str(output),
        }, sort_keys=True, allow_nan=False))
        return 0
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, yaml.YAMLError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
