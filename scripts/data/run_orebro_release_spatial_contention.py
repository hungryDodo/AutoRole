#!/usr/bin/env python3
"""Run the bounded parallel Örebro spatial-contention pilot."""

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
DEFAULT_CONFIG = ROOT / "configs/tasks/orebro_release_spatial_contention.yaml"
OUTPUT_ROOT = ROOT / "outputs/p1r_orebro"


def _repository_state() -> tuple[str, tuple[str, ...]]:
    return (
        subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        tuple(
            subprocess.check_output(
                ["git", "status", "--porcelain=v1", "--untracked-files=all"],
                cwd=ROOT,
                text=True,
            ).splitlines()
        ),
    )


LAUNCH_STATE = _repository_state()
for _thread_variable in (
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
):
    os.environ[_thread_variable] = "1"
sys.path.insert(0, str(ROOT / "src"))

from autorole.data.orebro_3dsen import load_orebro_3dsen  # noqa: E402
from autorole.data.orebro_release_detection_config import (  # noqa: E402
    load_orebro_release_detection_config_text,
)
from autorole.data.orebro_release_duplicate_suppression_config import (  # noqa: E402
    load_orebro_release_suppression_config_text,
)
from autorole.data.orebro_release_spatial_contention import (  # noqa: E402
    run_orebro_release_spatial_contention,
)
from autorole.data.orebro_release_spatial_contention_config import (  # noqa: E402
    load_orebro_release_spatial_contention_config_text,
)
from autorole.data.paths import resolve_data_root  # noqa: E402


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _repository_bytes(path: Path, *, require_committed: bool) -> bytes:
    resolved = path.resolve()
    try:
        relative = resolved.relative_to(ROOT)
    except ValueError as error:
        raise ValueError("Örebro spatial-contention configs must remain in the repository") from error
    raw = resolved.read_bytes()
    if require_committed:
        committed = subprocess.check_output(
            ["git", "show", f"{LAUNCH_STATE[0]}:{relative.as_posix()}"], cwd=ROOT
        )
        if raw != committed:
            raise RuntimeError(f"{relative} differs from the launch commit")
    return raw


def load_inputs(
    path: Path, *, require_committed: bool
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], list[tuple[Path, bytes]]]:
    raw = _repository_bytes(path, require_committed=require_committed)
    config = load_orebro_release_spatial_contention_config_text(raw.decode("utf-8"))
    parent = config["parent"]
    suppression_path = ROOT / parent["config"]
    suppression_raw = _repository_bytes(suppression_path, require_committed=require_committed)
    if _sha(suppression_raw) != parent["config_sha256"]:
        raise ValueError("Örebro spatial-contention suppression config hash changed")
    suppression = load_orebro_release_suppression_config_text(suppression_raw.decode("utf-8"))
    result_path = ROOT / parent["raw_result"]
    if not result_path.is_file() or result_path.is_symlink():
        raise FileNotFoundError("Örebro spatial-contention parent result is unavailable")
    result_raw = result_path.read_bytes()
    if _sha(result_raw) != parent["raw_result_sha256"]:
        raise ValueError("Örebro spatial-contention parent result hash changed")
    detector_path = ROOT / parent["detector_config"]
    detector_raw = _repository_bytes(detector_path, require_committed=require_committed)
    if _sha(detector_raw) != parent["detector_config_sha256"]:
        raise ValueError("Örebro spatial-contention detector config hash changed")
    detector = load_orebro_release_detection_config_text(detector_raw.decode("utf-8"))
    if suppression["parent"]["config"] != parent["detector_config"]:
        raise ValueError("Örebro spatial-contention detector lineage changed")
    return config, suppression, detector, [
        (path, raw),
        (suppression_path, suppression_raw),
        (result_path, result_raw),
        (detector_path, detector_raw),
    ]


def _safe_output(path: Path) -> Path:
    resolved = path.resolve(strict=False)
    ignored = subprocess.run(
        ["git", "check-ignore", "-q", str(path)], cwd=ROOT, check=False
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


def run(config_path: Path, data_root: Path) -> dict[str, Any]:
    if LAUNCH_STATE[1]:
        raise RuntimeError(
            f"Örebro spatial contention requires a clean tree: {LAUNCH_STATE[1]}"
        )
    config, suppression, detector, files = load_inputs(
        config_path, require_committed=True
    )
    output = _safe_output(ROOT / config["output_json"])
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed before Örebro spatial-contention compute")
    data = load_orebro_3dsen(data_root, partitions=("train", "validation"))
    result = run_orebro_release_spatial_contention(data, config, suppression, detector)
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed during Örebro spatial-contention compute")
    if any(path.read_bytes() != raw for path, raw in files):
        raise RuntimeError("Örebro spatial-contention inputs changed during compute")
    retained = {
        **result,
        "config": config,
        "config_file_sha256": _sha(files[0][1]),
        "parent_config_file_sha256": _sha(files[1][1]),
        "parent_result_sha256": _sha(files[2][1]),
        "detector_config_file_sha256": _sha(files[3][1]),
        "provenance": {
            "git_commit": LAUNCH_STATE[0],
            "git_status_short": list(LAUNCH_STATE[1]),
            "command": sys.argv,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "repository_inputs_verified_before_and_after": True,
            "source_identity": data.source_manifest,
            "test_experiments_used": [],
            "numerical_threads": 1,
            "learner_simulator_firmware_or_hardware_used": False,
            "existing_ppk2_radio_included": False,
        },
    }
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed before Örebro spatial-contention publication")
    _exclusive_json(output, retained)
    return retained


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--actual", action="store_true")
    args = parser.parse_args(argv)
    config, _, _, _ = load_inputs(args.config.resolve(), require_committed=False)
    if not args.actual:
        print(json.dumps({
            "ready": True,
            "scientific_run": False,
            "writes_output": False,
            "parallel_color_specs": sum(
                config["mechanisms"]["nominal_grid_color_counts"]
            ) + len(config["mechanisms"]["public_hash_color_counts"])
            + len(config["mechanisms"]["train_cocrossing_color_counts"]),
            "datasheet_proxy_is_measured_energy": False,
            "test_experiments_opened": False,
        }, sort_keys=True))
        return 0
    result = run(args.config.resolve(), resolve_data_root(args.data_root))
    print(json.dumps({
        "decision": result["decision"],
        "selected": result["consumed_validation"]["selected_nominal_grid"],
        "gate": result["consumed_validation"]["selected_gate"]["decision"],
        "output": config["output_json"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
