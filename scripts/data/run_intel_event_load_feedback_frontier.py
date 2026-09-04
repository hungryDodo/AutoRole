#!/usr/bin/env python3
"""Run the bounded Intel load-aware routing and delivery-feedback matrix."""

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
DEFAULT_CONFIG = ROOT / "configs/tasks/intel_event_load_feedback_frontier.yaml"
OUTPUT_ROOT = ROOT / "outputs/p1r_intel"


def _repository_state() -> tuple[str, tuple[str, ...]]:
    return (
        subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        tuple(subprocess.check_output(
            ["git", "status", "--porcelain=v1", "--untracked-files=all"],
            cwd=ROOT,
            text=True,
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
from autorole.data.intel_event_load_feedback_config import (  # noqa: E402
    canonical_config_sha256,
    load_intel_event_load_feedback_config,
    load_intel_event_load_feedback_config_bytes,
)
from autorole.data.intel_event_load_feedback_frontier import (  # noqa: E402
    run_intel_event_load_feedback_frontier,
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
            raise ValueError("Intel load/feedback config must be a regular file")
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
        raise RuntimeError("Intel load/feedback config differs from launch commit")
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


def _verify_parent_actions(result: Mapping[str, Any], parent_path: Path) -> None:
    parent = json.loads(parent_path.read_text(encoding="utf-8"))
    mappings = {
        "event_r20_none__full": "event_r20__received_retry1__full",
        "event_r20_none__diagonal": "event_r20__received_retry1__diagonal",
        "event_r20_attempt_h4__full": "event_r20_hb4__received_retry1__full",
        "event_r20_attempt_h4__diagonal": "event_r20_hb4__received_retry1__diagonal",
    }
    for horizon in result["horizons"]:
        prior = next(
            row for row in parent["horizons"]
            if row["bin_minutes"] == horizon["bin_minutes"]
        )
        for phase in ("validation_arms", "audit_arms"):
            prior_route = next(iter(prior[phase].values()))
            for route_rows in horizon[phase].values():
                for current, old in mappings.items():
                    if route_rows[current]["action_sha256"] != prior_route[old][
                        "action_sha256"
                    ]:
                        raise RuntimeError("Intel load/feedback source action parity failed")


def run(config_path: Path, data_root: Path) -> dict[str, object]:
    if LAUNCH_STATE[1]:
        raise RuntimeError(f"Intel load/feedback run requires a clean tree: {LAUNCH_STATE[1]}")
    config_raw = _repository_bytes(config_path)
    config = load_intel_event_load_feedback_config_bytes(config_raw)
    output = _safe_output(ROOT / str(config["output_json"]))
    dataset = intel_root(data_root)
    paths = {
        "data": dataset / "data.txt",
        "coordinates": dataset / "mote_locs.txt",
        "connectivity": dataset / "connectivity.txt",
        "parent": ROOT / str(config["parent"]["raw_result"]),
    }
    before = {
        name: {"path": str(path), "size_bytes": path.stat().st_size, "sha256": _sha256(path)}
        for name, path in paths.items()
    }
    expected = {
        "data": config["source"]["data_sha256"],
        "coordinates": config["source"]["coordinates_sha256"],
        "connectivity": config["source"]["connectivity_sha256"],
        "parent": config["parent"]["raw_sha256"],
    }
    if any(before[name]["sha256"] != digest for name, digest in expected.items()):
        raise RuntimeError("Intel load/feedback input hash changed")
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed before Intel load/feedback compute")
    started = time.monotonic()
    result = run_intel_event_load_feedback_frontier(
        parse_readings(paths["data"]),
        parse_coordinates(paths["coordinates"]),
        parse_connectivity(paths["connectivity"]),
        config,
    )
    _verify_parent_actions(result, paths["parent"])
    elapsed = time.monotonic() - started
    after = {
        name: {"path": str(path), "size_bytes": path.stat().st_size, "sha256": _sha256(path)}
        for name, path in paths.items()
    }
    state_after = _repository_state()
    config_after = _repository_bytes(config_path)
    state_before_publish = _repository_state()
    if (state_after != LAUNCH_STATE or state_before_publish != LAUNCH_STATE
            or config_after != config_raw or after != before):
        raise RuntimeError("repository or Intel load/feedback inputs changed during compute")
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
            "source_files": before,
            "repository_and_inputs_verified_before_and_after": True,
            "numerical_threads": 1,
        },
    }
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed before Intel load/feedback publication")
    _exclusive_json(output, retained)
    return retained


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--actual", action="store_true")
    args = parser.parse_args(argv)
    config = load_intel_event_load_feedback_config(args.config.resolve())
    if not args.actual:
        print(json.dumps({
            "aggregate_iid_sensitivity": True,
            "hardware": False,
            "matrix_rows": config["matrix"]["expected_total_rows"],
            "ready": True,
            "scientific_run": False,
            "training": False,
            "writes_output": False,
        }, sort_keys=True))
        return 0
    result = run(args.config.resolve(), resolve_data_root(args.data_root).resolve())
    print(json.dumps({
        "decision": result["decision"],
        "horizons_passing": result["horizons_passing"],
        "output": config["output_json"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
