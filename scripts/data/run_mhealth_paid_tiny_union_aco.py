#!/usr/bin/env python3
"""Run the bounded MHEALTH paid-tiny-union ACO reference."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Mapping


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs/tasks/mhealth_paid_tiny_union_aco_pilot.yaml"
OUTPUT_ROOT = ROOT / "outputs/p1r_compute"


def _repository_state() -> tuple[str, tuple[str, ...]]:
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    status = tuple(
        subprocess.check_output(
            ["git", "status", "--porcelain=v1", "--untracked-files=all"],
            cwd=ROOT,
            text=True,
        ).splitlines()
    )
    return head, status


LAUNCH_STATE = _repository_state()

import yaml  # noqa: E402

from autorole.train.mhealth_compute_acquisition import validate_pilot_config  # noqa: E402
from autorole.train.mhealth_paid_tiny_union_aco import (  # noqa: E402
    BASE_RECIPE_PATH,
    BASE_RECIPE_SHA256,
    run_mhealth_paid_tiny_union_aco,
    validate_aco_config,
)


def _sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if hasattr(value, "item"):
        return value.item()
    if hasattr(value, "tolist"):
        return value.tolist()
    return value


def _load_yaml(path: Path) -> tuple[dict[str, Any], bytes]:
    raw = path.read_bytes()
    value = yaml.safe_load(raw)
    if not isinstance(value, Mapping):
        raise ValueError(f"config must be a mapping: {path}")
    return dict(value), raw


def load_configs(path: Path = DEFAULT_CONFIG) -> tuple[dict[str, Any], bytes, dict[str, Any], bytes]:
    config, raw = _load_yaml(path)
    parsed = validate_aco_config(config)
    base_path = ROOT / BASE_RECIPE_PATH
    base, base_raw = _load_yaml(base_path)
    if _sha256(base_raw) != BASE_RECIPE_SHA256:
        raise ValueError("ACO base recipe file SHA-256 changed")
    return parsed, raw, validate_pilot_config(base), base_raw


def _safe_output(path: Path) -> Path:
    resolved = path.resolve(strict=False)
    if resolved.parent != OUTPUT_ROOT.resolve():
        raise ValueError(f"output must be a direct child of {OUTPUT_ROOT}")
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"output already exists: {path}")
    return resolved


def _exclusive_json(path: Path, value: Mapping[str, Any]) -> None:
    payload = (json.dumps(_plain(value), indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(path, flags, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def run(config_path: Path, data_root: Path, output_path: Path) -> dict[str, Any]:
    if LAUNCH_STATE[1]:
        raise RuntimeError(f"ACO pilot requires a clean launch tree: {LAUNCH_STATE[1]}")
    output = _safe_output(output_path)
    config, config_raw, base, base_raw = load_configs(config_path)
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed before ACO compute")
    completed: list[int] = []
    core = run_mhealth_paid_tiny_union_aco(
        config,
        base,
        str(data_root),
        progress=lambda subject: completed.append(int(subject)),
    )
    if (
        _repository_state() != LAUNCH_STATE
        or config_path.read_bytes() != config_raw
        or (ROOT / BASE_RECIPE_PATH).read_bytes() != base_raw
        or completed != list(base["source"]["opened_subjects"])
    ):
        raise RuntimeError("repository, config, or case roster changed during ACO pilot")
    result = {
        "schema": "autorole.mhealth_paid_tiny_union_aco_retained_result.v1",
        "decision": core["decision"],
        "config": config,
        "config_file_sha256": _sha256(config_raw),
        "base_recipe_file_sha256": _sha256(base_raw),
        "provenance": {
            "git_commit": LAUNCH_STATE[0],
            "git_status_short": list(LAUNCH_STATE[1]),
            "repository_and_configs_verified_before_and_after": True,
            "command": list(sys.argv),
            "numerical_threads": 1,
        },
        "scientific_boundary": {
            "opened_subjects": list(base["source"]["opened_subjects"]),
            "forbidden_subjects_opened": [],
            "sweep": False,
            "fresh_evaluation": False,
            "network_latency_admitted": False,
            "hardware": False,
        },
        "result": core,
    }
    _exclusive_json(output, result)
    return {"decision": core["decision"], "output": str(output), **core["summary"]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-root", type=Path, default=ROOT.parent / "datasets")
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    config, _, base, _ = load_configs(args.config)
    if args.dry_run:
        print(json.dumps({
            "ready": True,
            "task_id": config["task_id"],
            "neighbors": config["method"]["neighbors"],
            "opened_subjects": base["source"]["opened_subjects"],
            "forbidden_subjects": base["source"]["forbidden_subjects"],
            "writes_output": False,
            "sweep": False,
            "fresh_evaluation": False,
            "hardware": False,
        }, sort_keys=True))
        return 0
    if args.output_json is None:
        parser.error("--output-json is required without --dry-run")
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        if os.environ.get(name) != "1":
            parser.error(f"{name}=1 is required for the bounded ACO pilot")
    print(json.dumps(run(args.config, args.data_root, args.output_json), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
