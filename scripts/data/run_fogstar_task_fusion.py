#!/usr/bin/env python3
"""Run the fit-only FoG-STAR direct task-fusion headroom pilot."""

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
DEFAULT_CONFIG = ROOT / "configs/tasks/fogstar_direct_task_fusion_pilot.yaml"
OUTPUT_ROOT = ROOT / "outputs/p1r_fogstar"


def _repository_state() -> tuple[str, tuple[str, ...]]:
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    status = tuple(subprocess.check_output(
        ["git", "status", "--porcelain=v1", "--untracked-files=all"],
        cwd=ROOT, text=True,
    ).splitlines())
    return head, status


LAUNCH_STATE = _repository_state()
sys.path.insert(0, str(ROOT / "src"))

import yaml  # noqa: E402
from autorole.data.fog_star import (  # noqa: E402
    FIT_SUBJECTS, SOURCE_SHA256, fog_star_root, load_fog_star_fit,
)
from autorole.data.paths import resolve_data_root  # noqa: E402
from autorole.train.fogstar_event_features import build_fog_star_windows  # noqa: E402
from autorole.train.fogstar_task_fusion import (  # noqa: E402
    load_config_text, run_outer_subject_task_fusion,
)


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _committed_bytes(path: Path) -> bytes:
    resolved = path.resolve()
    relative = resolved.relative_to(ROOT)
    raw = resolved.read_bytes()
    committed = subprocess.check_output(
        ["git", "show", f"{LAUNCH_STATE[0]}:{relative.as_posix()}"], cwd=ROOT,
    )
    if raw != committed:
        raise RuntimeError(f"{relative} differs from the launch commit")
    return raw


def _parent(
    config: Mapping[str, Any], *, require_committed: bool,
) -> tuple[dict[str, Any], bytes, Path]:
    path = (ROOT / str(config["parent"]["config_path"])).resolve()
    raw = _committed_bytes(path) if require_committed else path.read_bytes()
    if _sha256(raw) != config["parent"]["config_sha256"]:
        raise RuntimeError("FoG-STAR task-fusion parent config identity changed")
    value = yaml.safe_load(raw)
    if not isinstance(value, dict) or value.get("schema") != (
        "autorole.fogstar-paid-local-bid-router-pilot.v3"
    ):
        raise ValueError("FoG-STAR task-fusion parent schema changed")
    return value, raw, path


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


def _windows(config: Mapping[str, Any], parent: Mapping[str, Any], data_root: Path) -> Any:
    data = load_fog_star_fit(fog_star_root(data_root) / config["source"]["sensor_file"])
    if set(data.subjects.tolist()) != set(FIT_SUBJECTS):
        raise RuntimeError("FoG-STAR task-fusion parser decoded a nonfit outcome")
    availability = parent["rich_features"]["node_available_if"]
    return build_fog_star_windows(
        data, history_samples=int(parent["window"]["history_samples"]),
        stride_samples=int(parent["window"]["stride_samples"]),
        target_samples=int(parent["window"]["target_samples"]),
        minimum_history_complete=float(
            availability["minimum_history_complete_row_fraction"]
        ),
        minimum_target_complete=float(
            availability["minimum_target_complete_row_fraction"]
        ),
    )


def run(config_path: Path, data_root: Path) -> dict[str, Any]:
    if LAUNCH_STATE[1]:
        raise RuntimeError(
            f"FoG-STAR task-fusion pilot requires a clean tree: {LAUNCH_STATE[1]}"
        )
    config_raw = _committed_bytes(config_path)
    config = load_config_text(config_raw.decode("utf-8"))
    parent, parent_raw, parent_path = _parent(config, require_committed=True)
    output = _safe_output(ROOT / config["output_json"])
    bound_files = ((config_path, config_raw), (parent_path, parent_raw))
    if _repository_state() != LAUNCH_STATE or any(
        path.read_bytes() != raw for path, raw in bound_files
    ):
        raise RuntimeError("repository or config changed before task-fusion compute")
    result = run_outer_subject_task_fusion(_windows(config, parent, data_root), config)
    if _repository_state() != LAUNCH_STATE or any(
        path.read_bytes() != raw for path, raw in bound_files
    ):
        raise RuntimeError("repository or config changed during task-fusion compute")
    retained = {
        **result, "config": config, "config_file_sha256": _sha256(config_raw),
        "parent_config_file_sha256": _sha256(parent_raw),
        "provenance": {
            "git_commit": LAUNCH_STATE[0], "git_status_short": list(LAUNCH_STATE[1]),
            "command": sys.argv, "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "repository_and_configs_verified_before_and_after": True,
            "source_sha256": SOURCE_SHA256, "decoded_subjects": list(FIT_SUBJECTS),
            "nonfit_outcomes_decoded": False, "numerical_threads": 1,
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
        config = load_config_text(args.config.resolve().read_text(encoding="utf-8"))
        _parent(config, require_committed=False)
        if not args.actual:
            print(json.dumps({
                "ready": True, "scientific_run": False, "writes_output": False,
                "decoded_subjects": list(FIT_SUBJECTS), "nonfit_outcomes_decoded": False,
                "outer_folds": len(FIT_SUBJECTS), "fusion_arms_admission_eligible": False,
                "hardware_used": False,
            }, sort_keys=True))
            return 0
        retained = run(args.config.resolve(), resolve_data_root(args.data_root))
        print(json.dumps({
            "decision": retained["decision"], "reference": retained["reference"],
            "gates": retained["gates"], "output_json": config["output_json"],
        }, sort_keys=True, allow_nan=False))
        return 0
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, yaml.YAMLError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
