#!/usr/bin/env python3
"""Run the bounded fit-only FoG-STAR robust raw-pooling diagnostic."""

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
DEFAULT_CONFIG = ROOT / "configs/tasks/fogstar_robust_raw_pooling_diagnostic.yaml"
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
from autorole.train.fogstar_calibrated_late_fusion_contract import (  # noqa: E402
    load_config_text as load_parent_text,
)
from autorole.train.fogstar_event_features import build_fog_star_windows  # noqa: E402
from autorole.train.fogstar_robust_raw_pooling import run_robust_raw_pooling  # noqa: E402
from autorole.train.fogstar_robust_raw_pooling_contract import (  # noqa: E402
    load_config_text,
)
from autorole.train.fogstar_task_fusion import load_config_text as load_direct_text  # noqa: E402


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


def _read(path: Path, *, committed: bool) -> bytes:
    return _committed_bytes(path) if committed else path.read_bytes()


def _inputs(
    config: Mapping[str, Any], *, committed: bool, require_raw: bool,
) -> tuple[dict[str, Any], dict[str, Any], tuple[tuple[Path, bytes], ...]]:
    parent_path = (ROOT / config["parent"]["config_path"]).resolve()
    parent_raw = _read(parent_path, committed=committed)
    if _sha256(parent_raw) != config["parent"]["config_sha256"]:
        raise RuntimeError("FoG-STAR robust-pooling parent config identity changed")
    parent = load_parent_text(parent_raw.decode("utf-8"))
    direct_path = (ROOT / parent["parent"]["config_path"]).resolve()
    direct_raw = _read(direct_path, committed=committed)
    if _sha256(direct_raw) != parent["parent"]["config_sha256"]:
        raise RuntimeError("FoG-STAR robust-pooling direct config identity changed")
    direct = load_direct_text(direct_raw.decode("utf-8"))
    base_path = (ROOT / direct["parent"]["config_path"]).resolve()
    base_raw = _read(base_path, committed=committed)
    if _sha256(base_raw) != direct["parent"]["config_sha256"]:
        raise RuntimeError("FoG-STAR robust-pooling base config identity changed")
    base = yaml.safe_load(base_raw)
    if not isinstance(base, dict) or base.get("schema") != (
        "autorole.fogstar-paid-local-bid-router-pilot.v3"
    ):
        raise ValueError("FoG-STAR robust-pooling base schema changed")
    bound: list[tuple[Path, bytes]] = [
        (parent_path, parent_raw), (direct_path, direct_raw), (base_path, base_raw),
    ]
    result: dict[str, Any] = {}
    if require_raw:
        result_path = (ROOT / config["parent"]["raw_result"]).resolve()
        result_raw = result_path.read_bytes()
        if _sha256(result_raw) != config["parent"]["raw_result_sha256"]:
            raise RuntimeError("FoG-STAR robust-pooling parent result identity changed")
        result = json.loads(result_raw)
        bound.append((result_path, result_raw))
    return base, result, tuple(bound)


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


def _windows(config: Mapping[str, Any], base: Mapping[str, Any], data_root: Path) -> Any:
    data = load_fog_star_fit(fog_star_root(data_root) / config["source"]["sensor_file"])
    if set(data.subjects.tolist()) != set(FIT_SUBJECTS):
        raise RuntimeError("FoG-STAR robust-pooling parser decoded a nonfit outcome")
    availability = base["rich_features"]["node_available_if"]
    return build_fog_star_windows(
        data, history_samples=int(base["window"]["history_samples"]),
        stride_samples=int(base["window"]["stride_samples"]),
        target_samples=int(base["window"]["target_samples"]),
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
            f"FoG-STAR robust-pooling diagnostic requires a clean tree: {LAUNCH_STATE[1]}"
        )
    config_raw = _committed_bytes(config_path)
    config = load_config_text(config_raw.decode("utf-8"))
    base, parent_result, parent_files = _inputs(
        config, committed=True, require_raw=True,
    )
    output = _safe_output(ROOT / config["output_json"])
    bound_files = ((config_path, config_raw), *parent_files)
    if _repository_state() != LAUNCH_STATE or any(
        path.read_bytes() != raw for path, raw in bound_files
    ):
        raise RuntimeError("repository or inputs changed before robust-pooling compute")
    result = run_robust_raw_pooling(
        _windows(config, base, data_root), config, parent_result,
    )
    if _repository_state() != LAUNCH_STATE or any(
        path.read_bytes() != raw for path, raw in bound_files
    ):
        raise RuntimeError("repository or inputs changed during robust-pooling compute")
    retained = {
        **result, "config": config, "config_file_sha256": _sha256(config_raw),
        "parent_config_file_sha256": _sha256(parent_files[0][1]),
        "direct_config_file_sha256": _sha256(parent_files[1][1]),
        "base_config_file_sha256": _sha256(parent_files[2][1]),
        "parent_result_file_sha256": _sha256(parent_files[3][1]),
        "provenance": {
            "git_commit": LAUNCH_STATE[0], "git_status_short": list(LAUNCH_STATE[1]),
            "command": sys.argv, "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "repository_and_inputs_verified_before_and_after": True,
            "source_sha256": SOURCE_SHA256, "decoded_subjects": list(FIT_SUBJECTS),
            "nonfit_outcomes_decoded": False, "numerical_threads": 1,
            "post_outcome_exploratory": True,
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
        _inputs(config, committed=False, require_raw=False)
        if not args.actual:
            print(json.dumps({
                "ready": True, "scientific_run": False, "writes_output": False,
                "post_outcome_exploratory": True,
                "decoded_subjects": list(FIT_SUBJECTS),
                "nonfit_outcomes_decoded": False,
                "candidate_arms": 4, "candidate_arms_admission_eligible": False,
                "hardware_used": False,
            }, sort_keys=True))
            return 0
        retained = run(args.config.resolve(), resolve_data_root(args.data_root))
        print(json.dumps({
            "decision": retained["decision"], "gates": retained["gates"],
            "output_json": config["output_json"],
        }, sort_keys=True, allow_nan=False))
        return 0
    except (
        json.JSONDecodeError, OSError, RuntimeError, ValueError, KeyError, TypeError,
        yaml.YAMLError,
    ) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
