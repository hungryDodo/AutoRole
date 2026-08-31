#!/usr/bin/env python3
"""Dry-check or execute the frozen train-only direct spatial-sketch tune."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys


for _thread_variable in (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_thread_variable] = "1"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
DEFAULT_CONFIG = ROOT / "configs/experiments/persistent_signed_step_end_spatial_sketch_train_v1.json"


def _git(*arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(ROOT), *arguments],
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )


def _repository_state() -> tuple[str, str]:
    before = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain=v1", "--untracked-files=all")
    after = _git("rev-parse", "HEAD")
    if (
        before.returncode
        or status.returncode
        or after.returncode
        or before.stdout.strip() != after.stdout.strip()
        or len(before.stdout.strip()) != 40
    ):
        raise RuntimeError("unable to atomically capture repository state")
    return before.stdout.strip(), status.stdout


LAUNCH_REPOSITORY_STATE = _repository_state()


from autorole.experiment.persistent_signed_spatial_sketch_contract import (  # noqa: E402
    FROZEN_DESIGN_SHA256,
    load_spatial_sketch_contract,
)
from autorole.experiment.persistent_signed_spatial_sketch_runtime import (  # noqa: E402
    dry_run_spatial_readiness,
)
from autorole.experiment.persistent_signed_spatial_sketch_tune import (  # noqa: E402
    run_direct_tune_screen,
)
from autorole.utils.provenance import sha256_path  # noqa: E402


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--run-tune", action="store_true")
    parser.add_argument("--cpu-threads", type=int, default=1)
    return parser


def _safe_output(path: Path) -> Path:
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("tune output path must be repository-relative")
    target = (ROOT / path).resolve(strict=False)
    if target.exists() or target.is_symlink():
        raise ValueError("refusing to overwrite or follow an existing tune output")
    if not target.parent.is_dir():
        raise ValueError("tune output parent directory must already exist")
    try:
        relative = target.relative_to(ROOT)
    except ValueError as error:
        raise ValueError("tune output must remain inside the repository") from error
    ignored = _git("check-ignore", "--quiet", "--no-index", "--", relative.as_posix())
    if ignored.returncode != 0:
        raise ValueError("repository tune output must be Git-ignored")
    return target


def _require_canonical_actual_config(path: Path) -> None:
    """Bind retained execution authority to the tracked canonical config path."""

    if path.is_symlink() or DEFAULT_CONFIG.is_symlink():
        raise ValueError("retained tune config must not be a symlink")
    try:
        actual = path.resolve(strict=True)
        canonical = DEFAULT_CONFIG.resolve(strict=True)
    except OSError as error:
        raise ValueError("retained tune config must exist at the canonical path") from error
    if actual != canonical:
        raise ValueError("retained tune requires the canonical repository config path")


def _exclusive_write(path: Path, document: dict[str, object]) -> None:
    encoded = json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(path, flags, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        handle.write(encoded)


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.cpu_threads != 1:
        raise ValueError("spatial tune requires exactly one CPU thread")
    if args.run_tune:
        _require_canonical_actual_config(args.config)
    contract = load_spatial_sketch_contract(args.config)
    if contract.execution.cpu_threads != 1:
        raise ValueError("the frozen contract must require one CPU thread")
    if args.dry_run:
        result = dry_run_spatial_readiness(contract)
        print(json.dumps(result, sort_keys=True, allow_nan=False))
        return 0
    contract.require_tune_screen_authority()
    if contract.execution.admission_actual_authorized:
        raise RuntimeError("the direct-tune runner refuses admission authority")
    output = _safe_output(Path(contract.execution.tune_output_path))
    commit, launch_status = LAUNCH_REPOSITORY_STATE
    if launch_status:
        raise RuntimeError("retained tune execution requires a clean Git worktree")
    if _repository_state() != LAUNCH_REPOSITORY_STATE:
        raise RuntimeError("repository changed before tune execution")
    result = run_direct_tune_screen(contract)
    if _repository_state() != LAUNCH_REPOSITORY_STATE:
        raise RuntimeError("repository changed during tune; refusing to publish")
    provenance = {
        "schema": "autorole.persistent-signed-spatial-tune-provenance.v1",
        "git_commit": commit,
        "git_clean": True,
        "worktree_status_sha256": hashlib.sha256(launch_status.encode()).hexdigest(),
        "repository_state_verified_before_and_after_compute": True,
        "config_path": str(args.config.resolve()),
        "config_file_sha256": sha256_path(args.config),
        "config_document_sha256": contract.config_sha256,
        "frozen_normalized_design_sha256": FROZEN_DESIGN_SHA256,
        "command": " ".join(shlex.quote(item) for item in sys.argv),
        "cpu_threads": 1,
        "thread_environment": {
            name: os.environ[name]
            for name in (
                "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
            )
        },
        "admission_opened": False,
        "learner_used": False,
        "fresh_evaluation_used": False,
        "q7_used": False,
        "hardware_used": False,
    }
    document = {
        "schema": "autorole.persistent-signed-spatial-direct-tune-retained.v1",
        "provenance": provenance,
        "result": result,
    }
    json.dumps(document, sort_keys=True, allow_nan=False)
    _exclusive_write(output, document)
    print(json.dumps({
        "schema": document["schema"],
        "output_json": str(output),
        "decision": result["gate"]["decision"],
        "scientific_run": True,
    }, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
