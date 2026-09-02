#!/usr/bin/env python3
"""Run the one-shot FoG-STAR held-subject local-bid confirmation."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
from typing import Any, Mapping


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs/tasks/fogstar_paid_router_test_confirmation.yaml"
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
    SOURCE_SHA256, TEST_SUBJECTS, fog_star_root, load_fog_star_development,
    load_fog_star_frozen_test,
)
from autorole.data.paths import resolve_data_root  # noqa: E402
from autorole.train.fogstar_event_features import (  # noqa: E402
    FogStarWindows, build_fog_star_windows,
)
from autorole.train.fogstar_paid_router_confirmation import (  # noqa: E402
    load_confirmation_config_text, reproduce_frozen_parent, run_frozen_confirmation,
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


def _regular_bytes(path: Path) -> bytes:
    flags = os.O_RDONLY | os.O_CLOEXEC
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(path, flags)
    with os.fdopen(descriptor, "rb") as stream:
        before = os.fstat(stream.fileno())
        if not stat.S_ISREG(before.st_mode):
            raise ValueError(f"input is not a regular file: {path}")
        raw = stream.read()
        after = os.fstat(stream.fileno())
    if (
        before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns
    ) != (
        after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns
    ):
        raise RuntimeError(f"input changed while being read: {path}")
    return raw


def _strict_json(raw: bytes) -> dict[str, Any]:
    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"duplicate JSON key: {key}")
            result[key] = value
        return result

    value = json.loads(
        raw, object_pairs_hook=pairs,
        parse_constant=lambda token: (_ for _ in ()).throw(
            ValueError(f"nonfinite JSON value: {token}")
        ),
    )
    if not isinstance(value, dict):
        raise ValueError("FoG-STAR parent result must be a JSON object")
    return value


def _windows(data: Any, parent: Mapping[str, Any]) -> FogStarWindows:
    availability = parent["rich_features"]["node_available_if"]
    return build_fog_star_windows(
        data,
        history_samples=int(parent["window"]["history_samples"]),
        stride_samples=int(parent["window"]["stride_samples"]),
        target_samples=int(parent["window"]["target_samples"]),
        minimum_history_complete=float(
            availability["minimum_history_complete_row_fraction"]
        ),
        minimum_target_complete=float(
            availability["minimum_target_complete_row_fraction"]
        ),
    )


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


def run(config_path: Path, data_root: Path) -> dict[str, Any]:
    if LAUNCH_STATE[1]:
        raise RuntimeError(f"FoG-STAR confirmation requires a clean tree: {LAUNCH_STATE[1]}")
    config_raw = _committed_bytes(config_path)
    config = load_confirmation_config_text(config_raw.decode("utf-8"))
    parent_config_path = ROOT / config["parent"]["config_path"]
    parent_config_raw = _committed_bytes(parent_config_path)
    if _sha256(parent_config_raw) != config["parent"]["config_sha256"]:
        raise RuntimeError("FoG-STAR parent config identity changed")
    parent_config = yaml.safe_load(parent_config_raw)
    if not isinstance(parent_config, Mapping):
        raise ValueError("FoG-STAR parent config must be a mapping")
    parent_result_path = ROOT / config["parent"]["result_path"]
    parent_result_raw = _regular_bytes(parent_result_path)
    if _sha256(parent_result_raw) != config["parent"]["result_sha256"]:
        raise RuntimeError("FoG-STAR parent result identity changed")
    parent_result = _strict_json(parent_result_raw)
    output = _safe_output(ROOT / config["output_json"])

    bound_files = (
        (config_path, config_raw), (parent_config_path, parent_config_raw),
        (parent_result_path, parent_result_raw),
    )
    if _repository_state() != LAUNCH_STATE or any(
        _regular_bytes(path) != raw for path, raw in bound_files
    ):
        raise RuntimeError("repository or frozen inputs changed before parent reproduction")
    source = fog_star_root(data_root) / config["source"]["sensor_file"]
    development = _windows(load_fog_star_development(source), parent_config)
    reproduced = reproduce_frozen_parent(development, parent_config, parent_result)

    if _repository_state() != LAUNCH_STATE or any(
        _regular_bytes(path) != raw for path, raw in bound_files
    ):
        raise RuntimeError("repository or frozen inputs changed before test opening")
    test = _windows(load_fog_star_frozen_test(source), parent_config)
    result = run_frozen_confirmation(
        development, test, parent_config, parent_result, config,
        parent_reproduction=reproduced,
    )
    if _repository_state() != LAUNCH_STATE or any(
        _regular_bytes(path) != raw for path, raw in bound_files
    ):
        raise RuntimeError("repository or frozen inputs changed during confirmation")
    retained = {
        **result,
        "config": config,
        "config_file_sha256": _sha256(config_raw),
        "provenance": {
            "git_commit": LAUNCH_STATE[0],
            "git_status_short": list(LAUNCH_STATE[1]),
            "command": sys.argv,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "repository_and_inputs_verified_before_parent_before_test_and_after": True,
            "source_sha256": SOURCE_SHA256,
            "parent_reproduced_before_test_opening": True,
            "test_outcomes_decoded": True,
            "numerical_threads": 1,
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
        config = load_confirmation_config_text(
            args.config.resolve().read_text(encoding="utf-8")
        )
        if not args.actual:
            print(json.dumps({
                "ready": True,
                "scientific_run": False,
                "writes_output": False,
                "decodes_test_outcomes": False,
                "test_subjects": config["split"]["test_subjects"],
                "parent_reproduction_required_before_test_opening": True,
                "hardware_used": False,
            }, sort_keys=True))
            return 0
        retained = run(args.config.resolve(), resolve_data_root(args.data_root))
        print(json.dumps({
            "decision": retained["decision"],
            "confirmation_gate": retained["confirmation_gate"],
            "output_json": config["output_json"],
        }, sort_keys=True, allow_nan=False))
        return 0
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, yaml.YAMLError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
