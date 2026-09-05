#!/usr/bin/env python3
"""Run the consumed Intel material-error-age diagnostic."""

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
DEFAULT_CONFIG = ROOT / "configs/tasks/intel_material_error_age_diagnostic.yaml"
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
    parse_coordinates,
    parse_readings,
)
from autorole.data.intel_event_expected_value_config import (  # noqa: E402
    canonical_config_sha256 as parent_canonical_sha256,
    load_intel_event_expected_value_config_bytes,
)
from autorole.data.intel_event_load_feedback_config import (  # noqa: E402
    canonical_config_sha256 as base_canonical_sha256,
    load_intel_event_load_feedback_config_bytes,
)
from autorole.data.intel_material_error_age_development import (  # noqa: E402
    canonical_config_sha256,
    load_intel_material_error_age_config,
    load_intel_material_error_age_config_bytes,
    run_intel_material_error_age_diagnostic,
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
            raise ValueError("Intel material-error config must be a regular file")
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
        raise RuntimeError("Intel material-error config differs from launch commit")
    return raw


def _safe_output(path: Path) -> Path:
    resolved = path.resolve(strict=False)
    ignored = subprocess.run(
        ["git", "check-ignore", "-q", str(path)], cwd=ROOT, check=False,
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


def _strict_json(path: Path) -> dict[str, object]:
    def pairs(rows: list[tuple[str, object]]) -> dict[str, object]:
        output = {}
        for key, value in rows:
            if key in output:
                raise ValueError(f"duplicate JSON key: {key}")
            output[key] = value
        return output

    def nonfinite(value: str) -> object:
        raise ValueError(f"non-finite JSON value: {value}")

    value = json.loads(
        path.read_text(encoding="utf-8"), object_pairs_hook=pairs, parse_constant=nonfinite
    )
    if not isinstance(value, dict):
        raise ValueError("Intel material-error parent result must be an object")
    return value


def run(config_path: Path, data_root: Path) -> dict[str, object]:
    if LAUNCH_STATE[1]:
        raise RuntimeError(f"Intel material-error run requires a clean tree: {LAUNCH_STATE[1]}")
    config_raw = _repository_bytes(config_path)
    config = load_intel_material_error_age_config_bytes(config_raw)
    parent_path = ROOT / str(config["parent"]["config"])
    parent_raw = _repository_bytes(parent_path)
    parent = load_intel_event_expected_value_config_bytes(parent_raw)
    base_path = ROOT / str(parent["parent"]["config"])
    base_raw = _repository_bytes(base_path)
    base = load_intel_event_load_feedback_config_bytes(base_raw)
    if (
        hashlib.sha256(parent_raw).hexdigest() != config["parent"]["config_file_sha256"]
        or parent_canonical_sha256(parent) != config["parent"]["config_canonical_sha256"]
        or hashlib.sha256(base_raw).hexdigest() != parent["parent"]["config_file_sha256"]
        or base_canonical_sha256(base) != parent["parent"]["config_canonical_sha256"]
    ):
        raise RuntimeError("Intel material-error parent config identity changed")
    output = _safe_output(ROOT / str(config["output_json"]))
    dataset = intel_root(data_root)
    paths = {
        "data": dataset / "data.txt",
        "coordinates": dataset / "mote_locs.txt",
        "connectivity": dataset / "connectivity.txt",
        "parent_raw": ROOT / str(config["parent"]["raw_result"]),
    }
    before = {
        name: {"path": str(path), "size_bytes": path.stat().st_size, "sha256": _sha256(path)}
        for name, path in paths.items()
    }
    expected = {
        "data": base["source"]["data_sha256"],
        "coordinates": base["source"]["coordinates_sha256"],
        "connectivity": base["source"]["connectivity_sha256"],
        "parent_raw": config["parent"]["raw_sha256"],
    }
    if any(before[name]["sha256"] != digest for name, digest in expected.items()):
        raise RuntimeError("Intel material-error input hash changed")
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed before Intel material-error compute")
    parent_result = _strict_json(paths["parent_raw"])
    started = time.monotonic()
    result = run_intel_material_error_age_diagnostic(
        parse_readings(paths["data"]), parse_coordinates(paths["coordinates"]),
        parse_connectivity(paths["connectivity"]), base, parent, parent_result, config,
    )
    elapsed = time.monotonic() - started
    after = {
        name: {"path": str(path), "size_bytes": path.stat().st_size, "sha256": _sha256(path)}
        for name, path in paths.items()
    }
    state_after = _repository_state()
    config_after = _repository_bytes(config_path)
    parent_after = _repository_bytes(parent_path)
    base_after = _repository_bytes(base_path)
    state_before_publish = _repository_state()
    if (
        state_after != LAUNCH_STATE
        or state_before_publish != LAUNCH_STATE
        or config_after != config_raw
        or parent_after != parent_raw
        or base_after != base_raw
        or after != before
    ):
        raise RuntimeError("repository or Intel material-error inputs changed during compute")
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
            "parent_config_file_sha256": hashlib.sha256(parent_raw).hexdigest(),
            "parent_config_canonical_sha256": parent_canonical_sha256(parent),
            "base_config_file_sha256": hashlib.sha256(base_raw).hexdigest(),
            "base_config_canonical_sha256": base_canonical_sha256(base),
            "source_files": before,
            "repository_and_inputs_verified_before_and_after": True,
            "numerical_threads": 1,
        },
    }
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed before Intel material-error publication")
    _exclusive_json(output, retained)
    return retained


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--actual", action="store_true")
    args = parser.parse_args(argv)
    config = load_intel_material_error_age_config(args.config.resolve())
    if not args.actual:
        print(json.dumps({
            "already_consumed_data_and_outcomes_only": True,
            "hardware": False,
            "matrix_rows": config["matrix"]["expected_rows"],
            "opens_source": False,
            "ready": True,
            "scientific_run": False,
            "training": False,
            "writes_output": False,
        }, sort_keys=True))
        return 0
    result = run(args.config.resolve(), resolve_data_root(args.data_root).resolve())
    print(json.dumps({
        "decision": result["decision"],
        "output": config["output_json"],
        "supported_horizons_minutes": result["supported_horizons_minutes"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
