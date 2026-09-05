#!/usr/bin/env python3
"""Run the consumed Intel receiver-belief and block-feedback factorial."""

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
DEFAULT_CONFIG = ROOT / "configs/tasks/intel_receiver_belief_feedback_factorial.yaml"
OUTPUT_ROOT = ROOT / "outputs/p1r_intel"


def _repository_state() -> tuple[str, tuple[str, ...]]:
    return (
        subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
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
    canonical_config_sha256 as expected_canonical_sha256,
    load_intel_event_expected_value_config_bytes,
)
from autorole.data.intel_event_load_feedback_config import (  # noqa: E402
    canonical_config_sha256 as base_canonical_sha256,
    load_intel_event_load_feedback_config_bytes,
)
from autorole.data.intel_freshness_health_config import (  # noqa: E402
    canonical_config_sha256 as freshness_canonical_sha256,
    load_intel_freshness_health_config_bytes,
)
from autorole.data.intel_material_error_age_development import (  # noqa: E402
    canonical_config_sha256 as material_canonical_sha256,
    load_intel_material_error_age_config_bytes,
)
from autorole.data.intel_material_risk_safety_config import (  # noqa: E402
    canonical_config_sha256 as risk_canonical_sha256,
    load_intel_material_risk_safety_config_bytes,
)
from autorole.data.intel_receiver_belief_config import (  # noqa: E402
    canonical_config_sha256,
    load_intel_receiver_belief_config,
    load_intel_receiver_belief_config_bytes,
)
from autorole.data.intel_receiver_belief_factorial import (  # noqa: E402
    run_intel_receiver_belief_factorial,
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
            raise ValueError("Intel receiver-belief config must be a regular file")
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
        raise RuntimeError("Intel receiver-belief config differs from launch commit")
    return raw


def _safe_output(path: Path) -> Path:
    resolved = path.resolve(strict=False)
    ignored = subprocess.run(
        ["git", "check-ignore", "-q", str(path)], cwd=ROOT, check=False,
    ).returncode == 0
    if (
        resolved.parent != OUTPUT_ROOT.resolve()
        or path.exists() or path.is_symlink() or not ignored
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
        path.read_text(encoding="utf-8"),
        object_pairs_hook=pairs,
        parse_constant=nonfinite,
    )
    if not isinstance(value, dict):
        raise ValueError("Intel receiver-belief parent result must be an object")
    return value


def _load_chain(config_path: Path):
    config_raw = _repository_bytes(config_path)
    config = load_intel_receiver_belief_config_bytes(config_raw)
    risk_path = ROOT / str(config["parent"]["config"])
    risk_raw = _repository_bytes(risk_path)
    risk = load_intel_material_risk_safety_config_bytes(risk_raw)
    freshness_path = ROOT / str(risk["parent"]["config"])
    freshness_raw = _repository_bytes(freshness_path)
    freshness = load_intel_freshness_health_config_bytes(freshness_raw)
    material_path = ROOT / str(freshness["parent"]["config"])
    material_raw = _repository_bytes(material_path)
    material = load_intel_material_error_age_config_bytes(material_raw)
    expected_path = ROOT / str(material["parent"]["config"])
    expected_raw = _repository_bytes(expected_path)
    expected = load_intel_event_expected_value_config_bytes(expected_raw)
    base_path = ROOT / str(expected["parent"]["config"])
    base_raw = _repository_bytes(base_path)
    base = load_intel_event_load_feedback_config_bytes(base_raw)
    if any((
        hashlib.sha256(risk_raw).hexdigest() != config["parent"]["config_file_sha256"],
        risk_canonical_sha256(risk) != config["parent"]["config_canonical_sha256"],
        hashlib.sha256(freshness_raw).hexdigest() != risk["parent"]["config_file_sha256"],
        freshness_canonical_sha256(freshness) != risk["parent"]["config_canonical_sha256"],
        hashlib.sha256(material_raw).hexdigest() != freshness["parent"]["config_file_sha256"],
        material_canonical_sha256(material) != freshness["parent"]["config_canonical_sha256"],
        hashlib.sha256(expected_raw).hexdigest() != material["parent"]["config_file_sha256"],
        expected_canonical_sha256(expected) != material["parent"]["config_canonical_sha256"],
        hashlib.sha256(base_raw).hexdigest() != expected["parent"]["config_file_sha256"],
        base_canonical_sha256(base) != expected["parent"]["config_canonical_sha256"],
        tuple(config["matrix"]["design_seeds"])
        != tuple(expected["transport_outcomes"]["design_seeds"]),
        tuple(config["matrix"]["audit_seeds"])
        != tuple(expected["transport_outcomes"]["sealed_confirmation_seeds"]),
    )):
        raise RuntimeError("Intel receiver-belief parent config identity changed")
    paths = (config_path, risk_path, freshness_path, material_path, expected_path, base_path)
    raws = (config_raw, risk_raw, freshness_raw, material_raw, expected_raw, base_raw)
    return config, risk, expected, material, base, paths, raws


def run(config_path: Path, data_root: Path) -> dict[str, object]:
    if LAUNCH_STATE[1]:
        raise RuntimeError(
            f"Intel receiver-belief run requires a clean tree: {LAUNCH_STATE[1]}"
        )
    config, _, expected, material, base, config_paths, config_raws = _load_chain(
        config_path
    )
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
    expected_hashes = {
        "data": base["source"]["data_sha256"],
        "coordinates": base["source"]["coordinates_sha256"],
        "connectivity": base["source"]["connectivity_sha256"],
        "parent_raw": config["parent"]["raw_sha256"],
    }
    if any(before[name]["sha256"] != digest for name, digest in expected_hashes.items()):
        raise RuntimeError("Intel receiver-belief input hash changed")
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed before Intel receiver-belief compute")
    parent_result = _strict_json(paths["parent_raw"])
    readings = parse_readings(paths["data"])
    parse_coordinates(paths["coordinates"])
    connectivity = parse_connectivity(paths["connectivity"])
    started = time.monotonic()
    result = run_intel_receiver_belief_factorial(
        readings, connectivity, base, expected, material, parent_result, config
    )
    elapsed = time.monotonic() - started
    after = {
        name: {"path": str(path), "size_bytes": path.stat().st_size, "sha256": _sha256(path)}
        for name, path in paths.items()
    }
    if (
        _repository_state() != LAUNCH_STATE
        or tuple(_repository_bytes(path) for path in config_paths) != config_raws
        or after != before
    ):
        raise RuntimeError("repository or Intel receiver-belief inputs changed during compute")
    retained = {
        **result,
        "config": config,
        "provenance": {
            "git_commit": LAUNCH_STATE[0],
            "git_status_short": list(LAUNCH_STATE[1]),
            "command": sys.argv,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "wall_time_seconds": elapsed,
            "config_file_sha256": hashlib.sha256(config_raws[0]).hexdigest(),
            "config_canonical_sha256": canonical_config_sha256(config),
            "source_files": before,
            "repository_and_inputs_verified_before_and_after": True,
            "numerical_threads": 1,
        },
    }
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed before Intel receiver-belief publication")
    _exclusive_json(output, retained)
    return retained


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--actual", action="store_true")
    args = parser.parse_args(argv)
    config = load_intel_receiver_belief_config(args.config.resolve())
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
