#!/usr/bin/env python3
"""Run the bounded Intel receiver-driven polling architecture matrix."""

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
import time
from typing import Any, Mapping


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs/tasks/intel_receiver_polling_v1.yaml"
OUTPUT_ROOT = ROOT / "outputs/p1r_intel"


def _repository_state() -> tuple[str, tuple[str, ...]]:
    return (
        subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        tuple(subprocess.check_output(
            ["git", "status", "--porcelain=v1", "--untracked-files=all"],
            cwd=ROOT, text=True,
        ).splitlines()),
    )


LAUNCH_STATE = _repository_state()
for _variable in (
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
):
    os.environ[_variable] = "1"
sys.path.insert(0, str(ROOT / "src"))

from autorole.data.intel import (  # noqa: E402
    intel_root,
    parse_connectivity,
    parse_readings_before,
)
from autorole.data.intel_event_expected_value_config import (  # noqa: E402
    load_intel_event_expected_value_config_bytes,
)
from autorole.data.intel_event_load_feedback_config import (  # noqa: E402
    load_intel_event_load_feedback_config_bytes,
)
from autorole.data.intel_receiver_polling_experiment import (  # noqa: E402
    canonical_config_sha256,
    load_receiver_polling_config,
    load_receiver_polling_config_bytes,
    run_receiver_polling_experiment,
)
from autorole.data.paths import resolve_data_root  # noqa: E402


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _repository_bytes(path: Path) -> bytes:
    relative = path.resolve().relative_to(ROOT)
    flags = os.O_RDONLY | os.O_CLOEXEC
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(path, flags)
    try:
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode):
            raise ValueError("Intel receiver-polling config must be a regular file")
        with os.fdopen(descriptor, "rb") as stream:
            descriptor = -1
            raw = stream.read()
    finally:
        if descriptor >= 0:
            os.close(descriptor)
    committed = subprocess.check_output(
        ["git", "show", f"{LAUNCH_STATE[0]}:{relative.as_posix()}"], cwd=ROOT,
    )
    if raw != committed:
        raise RuntimeError("Intel receiver-polling config differs from launch commit")
    return raw


def _safe_output(path: Path) -> Path:
    resolved = path.resolve(strict=False)
    ignored = subprocess.run(
        ["git", "check-ignore", "-q", str(path)], cwd=ROOT, check=False,
    ).returncode == 0
    if (
        resolved.parent != OUTPUT_ROOT.resolve()
        or path.exists()
        or path.is_symlink()
        or not ignored
    ):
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


def _input_state(paths: Mapping[str, Path]) -> dict[str, dict[str, object]]:
    return {
        name: {"path": str(path), "size_bytes": path.stat().st_size, "sha256": _sha256(path)}
        for name, path in paths.items()
    }


def run(config_path: Path, data_root: Path) -> dict[str, object]:
    if LAUNCH_STATE[1]:
        raise RuntimeError(f"Intel receiver-polling run requires a clean tree: {LAUNCH_STATE[1]}")
    config_raw = _repository_bytes(config_path)
    config = load_receiver_polling_config_bytes(config_raw)
    base_path = ROOT / str(config["inputs"]["source_config"])
    recipe_path = ROOT / str(config["inputs"]["trace_recipe_config"])
    base_raw = _repository_bytes(base_path)
    recipe_raw = _repository_bytes(recipe_path)
    base = load_intel_event_load_feedback_config_bytes(base_raw)
    recipe = load_intel_event_expected_value_config_bytes(recipe_raw)
    output = _safe_output(ROOT / str(config["output_json"]))
    dataset = intel_root(data_root)
    paths = {
        "data": dataset / str(base["source"]["data_relative_to_root"]).split("/", 1)[-1],
        "connectivity": dataset / str(
            base["source"]["connectivity_relative_to_root"]
        ).split("/", 1)[-1],
    }
    before = _input_state(paths)
    expected = {
        "data": base["source"]["data_sha256"],
        "connectivity": base["source"]["connectivity_sha256"],
    }
    if any(before[name]["sha256"] != digest for name, digest in expected.items()):
        raise RuntimeError("Intel receiver-polling source identity changed")
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed before Intel receiver-polling compute")
    started = time.monotonic()
    readings = parse_readings_before(paths["data"], base["source"]["mechanism_select"][1])
    result = run_receiver_polling_experiment(
        readings, parse_connectivity(paths["connectivity"]), base, recipe, config,
    )
    elapsed = time.monotonic() - started
    after = _input_state(paths)
    state_after_compute = _repository_state()
    config_after = tuple(_repository_bytes(path) for path in (
        config_path, base_path, recipe_path,
    ))
    state_before_publish = _repository_state()
    if (
        state_after_compute != LAUNCH_STATE
        or state_before_publish != LAUNCH_STATE
        or config_after != (config_raw, base_raw, recipe_raw)
        or after != before
    ):
        raise RuntimeError("repository or inputs changed during receiver-polling compute")
    retained = {
        **result,
        "config": config,
        "provenance": {
            "git_commit": LAUNCH_STATE[0],
            "git_status_short": list(LAUNCH_STATE[1]),
            "command": sys.argv,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "wall_time_seconds": elapsed,
            "config_file_sha256": hashlib.sha256(config_raw).hexdigest(),
            "config_canonical_sha256": canonical_config_sha256(config),
            "source_config_file_sha256": hashlib.sha256(base_raw).hexdigest(),
            "trace_recipe_config_file_sha256": hashlib.sha256(recipe_raw).hexdigest(),
            "source_files": before,
            "numeric_payload_stop_exclusive": base["source"]["mechanism_select"][1],
            "repository_and_inputs_verified_before_and_after": True,
            "numerical_threads": 1,
        },
    }
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed before receiver-polling publication")
    _exclusive_json(output, retained)
    return retained


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-root", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--actual", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    config = load_receiver_polling_config(args.config.resolve())
    if not args.actual:
        print(json.dumps({
            "design_only": True,
            "downstream_grant_charged": False,
            "hardware": False,
            "opens_consumed_audit": False,
            "opens_source": False,
            "polling_rows": config["matrix"]["aggregate_iid_rows"],
            "ready": True,
            "scientific_run": False,
            "writes_output": False,
        }, sort_keys=True))
        return 0
    data_root = args.data_root or resolve_data_root()
    result = run(args.config.resolve(), data_root.resolve())
    print(json.dumps({
        "decision": result["decision"],
        "output": config["output_json"],
        "wall_time_seconds": result["provenance"]["wall_time_seconds"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
