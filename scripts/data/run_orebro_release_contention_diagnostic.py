#!/usr/bin/env python3
"""Run the post-test, prior-art Örebro contention diagnostic."""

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
DEFAULT_CONFIG = ROOT / "configs/tasks/orebro_release_contention_prior_art_diagnostic.yaml"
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
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_thread_variable] = "1"
sys.path.insert(0, str(ROOT / "src"))

from autorole.data.orebro_3dsen import load_orebro_3dsen  # noqa: E402
from autorole.data.orebro_release_contention_diagnostic import (  # noqa: E402
    run_orebro_contention_diagnostic,
)
from autorole.data.orebro_release_contention_diagnostic_config import (  # noqa: E402
    load_orebro_contention_diagnostic_config_text,
)
from autorole.data.orebro_release_detection_config import (  # noqa: E402
    load_orebro_release_detection_config_text,
)
from autorole.data.orebro_release_spatial_contention_config import (  # noqa: E402
    load_orebro_release_spatial_contention_config_text,
)
from autorole.data.orebro_release_spatial_contention_confirmation_config import (  # noqa: E402
    load_orebro_spatial_confirmation_config_text,
)
from autorole.data.paths import resolve_data_root  # noqa: E402


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _repository_bytes(path: Path, *, require_committed: bool) -> bytes:
    resolved = path.resolve()
    try:
        relative = resolved.relative_to(ROOT)
    except ValueError as error:
        raise ValueError("Örebro diagnostic inputs must remain in the repository") from error
    raw = resolved.read_bytes()
    if require_committed:
        committed = subprocess.check_output(
            ["git", "show", f"{LAUNCH_STATE[0]}:{relative.as_posix()}"], cwd=ROOT
        )
        if raw != committed:
            raise RuntimeError(f"{relative} differs from the launch commit")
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
        raw,
        object_pairs_hook=pairs,
        parse_constant=lambda item: (_ for _ in ()).throw(ValueError(item)),
    )
    if not isinstance(value, dict):
        raise ValueError("Örebro diagnostic parent result is not an object")
    return value


def load_inputs(
    path: Path, *, require_committed: bool
) -> tuple[
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
    list[tuple[Path, bytes]],
]:
    config_raw = _repository_bytes(path, require_committed=require_committed)
    config = load_orebro_contention_diagnostic_config_text(config_raw.decode("utf-8"))
    parent = config["parent"]

    confirmation_path = ROOT / parent["confirmation_config"]
    confirmation_raw = _repository_bytes(confirmation_path, require_committed=require_committed)
    if _sha(confirmation_raw) != parent["confirmation_config_sha256"]:
        raise ValueError("Örebro diagnostic confirmation config hash changed")
    confirmation = load_orebro_spatial_confirmation_config_text(confirmation_raw.decode("utf-8"))

    result_path = ROOT / parent["confirmation_result"]
    if not result_path.is_file() or result_path.is_symlink():
        raise FileNotFoundError("Örebro diagnostic confirmation result is unavailable")
    result_raw = result_path.read_bytes()
    if _sha(result_raw) != parent["confirmation_result_sha256"]:
        raise ValueError("Örebro diagnostic confirmation result hash changed")
    confirmation_result = _strict_json(result_raw)

    spatial_path = ROOT / parent["spatial_config"]
    spatial_raw = _repository_bytes(spatial_path, require_committed=require_committed)
    if _sha(spatial_raw) != parent["spatial_config_sha256"]:
        raise ValueError("Örebro diagnostic spatial config hash changed")
    spatial = load_orebro_release_spatial_contention_config_text(spatial_raw.decode("utf-8"))

    detector_path = ROOT / parent["detector_config"]
    detector_raw = _repository_bytes(detector_path, require_committed=require_committed)
    if _sha(detector_raw) != parent["detector_config_sha256"]:
        raise ValueError("Örebro diagnostic detector config hash changed")
    detector = load_orebro_release_detection_config_text(detector_raw.decode("utf-8"))

    if confirmation_result.get("config") != confirmation:
        raise ValueError("Örebro diagnostic confirmation config/result binding changed")
    if confirmation["parent"]["config"] != parent["spatial_config"]:
        raise ValueError("Örebro diagnostic spatial lineage changed")
    if spatial["parent"]["detector_config"] != parent["detector_config"]:
        raise ValueError("Örebro diagnostic detector lineage changed")
    return config, confirmation, confirmation_result, spatial, detector, [
        (path, config_raw),
        (confirmation_path, confirmation_raw),
        (result_path, result_raw),
        (spatial_path, spatial_raw),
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
        raise RuntimeError(f"Örebro diagnostic requires a clean tree: {LAUNCH_STATE[1]}")
    config, _, confirmation_result, _, detector, files = load_inputs(
        config_path, require_committed=True
    )
    output = _safe_output(ROOT / config["output_json"])
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed before Örebro diagnostic compute")
    data = load_orebro_3dsen(
        data_root, partitions=("train", "validation", "test"), allow_test=True
    )
    result = run_orebro_contention_diagnostic(data, config, confirmation_result, detector)
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed during Örebro diagnostic compute")
    if any(path.read_bytes() != raw for path, raw in files):
        raise RuntimeError("Örebro diagnostic inputs changed during compute")
    retained = {
        **result,
        "config": config,
        "input_file_sha256": {
            path.relative_to(ROOT).as_posix(): _sha(raw) for path, raw in files
        },
        "provenance": {
            "git_commit": LAUNCH_STATE[0],
            "git_status_short": list(LAUNCH_STATE[1]),
            "command": sys.argv,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "repository_inputs_verified_before_and_after": True,
            "source_identity": data.source_manifest,
            "opened_experiments": list(range(1, 11)),
            "all_outcomes_previously_consumed": True,
            "fresh_or_confirmatory_claim": False,
            "numerical_threads": 1,
            "learner_simulator_firmware_or_hardware_used": False,
        },
    }
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed before Örebro diagnostic publication")
    _exclusive_json(output, retained)
    return retained


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--actual", action="store_true")
    args = parser.parse_args(argv)
    config, _, _, _, _, _ = load_inputs(args.config.resolve(), require_committed=False)
    if not args.actual:
        print(
            json.dumps(
                {
                    "ready": True,
                    "scientific_run": False,
                    "writes_output": False,
                    "opens_source_data": False,
                    "all_source_outcomes_already_consumed": True,
                    "mechanisms_evaluated_in_one_paired_matrix": len(config["mechanisms"]),
                    "output_if_actual": config["output_json"],
                },
                sort_keys=True,
            )
        )
        return 0
    retained = run(args.config.resolve(), resolve_data_root(args.data_root))
    print(
        json.dumps(
            {
                "decision": retained["decision"],
                "output": config["output_json"],
                "mechanisms": len(retained["primary_consumed_diagnostic"]["arms"]),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
