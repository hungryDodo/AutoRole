#!/usr/bin/env python3
"""Dry-check or execute the frozen low-work periodic-kernel screen."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import stat
import subprocess
import sys


for _thread_variable in (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_thread_variable] = "1"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
DEFAULT_CONFIG = ROOT / "configs/experiments/persistent_signed_periodic_kernel_pareto_train_v1.json"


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


from autorole.experiment.persistent_signed_kernel_filter_runtime import (  # noqa: E402
    dry_run_kernel_readiness,
)
from autorole.experiment.persistent_signed_periodic_kernel_contract import (  # noqa: E402
    FROZEN_DESIGN_SHA256,
    load_periodic_kernel_contract,
)
from autorole.experiment.persistent_signed_periodic_kernel_screen import (  # noqa: E402
    run_periodic_kernel_screen,
    verify_kernel_lineage,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--run-screen", action="store_true")
    parser.add_argument("--cpu-threads", type=int, default=1)
    return parser


def _safe_output(path: Path) -> Path:
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("periodic-kernel output must be repository-relative")
    target = (ROOT / path).resolve(strict=False)
    if target.exists() or target.is_symlink():
        raise ValueError("refusing to overwrite/follow an existing screen output")
    if not target.parent.is_dir():
        raise ValueError("periodic-kernel output parent must already exist")
    try:
        relative = target.relative_to(ROOT)
    except ValueError as error:
        raise ValueError("periodic-kernel output must remain inside repository") from error
    ignored = _git("check-ignore", "--quiet", "--no-index", "--", relative.as_posix())
    if ignored.returncode != 0:
        raise ValueError("retained periodic-kernel output must be Git-ignored")
    return target


def _require_canonical_config(path: Path) -> None:
    if path.is_symlink() or DEFAULT_CONFIG.is_symlink():
        raise ValueError("retained periodic-kernel config must not be a symlink")
    try:
        actual = path.resolve(strict=True)
        canonical = DEFAULT_CONFIG.resolve(strict=True)
    except OSError as error:
        raise ValueError("retained periodic-kernel config must exist") from error
    if actual != canonical:
        raise ValueError("retained screen requires the canonical config path")


def _capture_config_bytes(path: Path) -> bytes:
    flags = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(path, flags)
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("retained periodic-kernel config must be regular")
        chunks = []
        while True:
            chunk = os.read(descriptor, 65_536)
            if not chunk:
                break
            chunks.append(chunk)
        after = os.fstat(descriptor)
    finally:
        os.close(descriptor)
    identity = lambda row: (
        row.st_dev, row.st_ino, row.st_size, row.st_mtime_ns, row.st_ctime_ns
    )
    payload = b"".join(chunks)
    if identity(before) != identity(after) or len(payload) != before.st_size:
        raise RuntimeError("periodic-kernel config changed while captured")
    return payload


def _tracked_config_bytes(commit: str) -> bytes:
    relative = DEFAULT_CONFIG.resolve(strict=True).relative_to(ROOT).as_posix()
    process = subprocess.run(
        ["git", "-C", str(ROOT), "show", f"{commit}:{relative}"],
        check=False,
        capture_output=True,
        text=False,
        timeout=10,
    )
    if process.returncode != 0:
        raise RuntimeError("unable to read periodic-kernel config at launch commit")
    return process.stdout


def _exclusive_write(path: Path, document: dict[str, object]) -> None:
    encoded = json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(path, flags, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        handle.write(encoded)


def _dry(contract) -> dict[str, object]:
    verify_kernel_lineage(contract)
    result = dry_run_kernel_readiness(contract)
    for row in result["cases"]:
        if row["roster"] == "tune":
            row["roster"] = "screen"
    result.update({
        "schema": "autorole.persistent-signed-periodic-kernel-readiness.v1",
        "contract": contract.manifest(),
        "screen_authorized": contract.execution.tune_actual_authorized,
    })
    return result


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.cpu_threads != 1:
        raise ValueError("periodic-kernel screen requires exactly one CPU thread")
    if args.run_screen:
        _require_canonical_config(args.config)
        commit, launch_status = LAUNCH_REPOSITORY_STATE
        if launch_status:
            raise RuntimeError("retained periodic-kernel screen requires clean Git")
        config_bytes = _capture_config_bytes(args.config)
        if config_bytes != _tracked_config_bytes(commit):
            raise RuntimeError("periodic-kernel config differs from launch commit")
        contract = load_periodic_kernel_contract(
            args.config, snapshot_bytes=config_bytes
        )
        if _repository_state() != LAUNCH_REPOSITORY_STATE:
            raise RuntimeError("repository changed before periodic-kernel screen")
    else:
        contract = load_periodic_kernel_contract(args.config)
    if contract.execution.cpu_threads != 1:
        raise ValueError("frozen contract must require one CPU thread")
    if args.dry_run:
        print(json.dumps(_dry(contract), sort_keys=True, allow_nan=False))
        return 0
    contract.require_screen_authority()
    output = _safe_output(Path(contract.execution.tune_output_path))
    result = run_periodic_kernel_screen(contract)
    if _repository_state() != LAUNCH_REPOSITORY_STATE:
        raise RuntimeError("repository changed during periodic-kernel screen")
    if _capture_config_bytes(args.config) != config_bytes:
        raise RuntimeError("periodic-kernel config changed during screen")
    verify_kernel_lineage(contract)
    if _repository_state() != LAUNCH_REPOSITORY_STATE:
        raise RuntimeError("repository changed before periodic-kernel publication")
    provenance = {
        "schema": "autorole.persistent-signed-periodic-kernel-provenance.v1",
        "git_commit": commit,
        "git_clean": True,
        "worktree_status_sha256": hashlib.sha256(launch_status.encode()).hexdigest(),
        "repository_state_verified_before_and_after_compute": True,
        "config_path": str(args.config.resolve()),
        "config_file_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "config_document_sha256": contract.config_sha256,
        "frozen_normalized_design_sha256": FROZEN_DESIGN_SHA256,
        "source_result_sha256": contract.source_result_sha256,
        "command": " ".join(shlex.quote(item) for item in sys.argv),
        "cpu_threads": 1,
        "thread_environment": {
            name: os.environ[name]
            for name in (
                "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
            )
        },
        "learner_used": False,
        "fresh_evaluation_used": False,
        "q7_used": False,
        "hardware_used": False,
    }
    document = {
        "schema": "autorole.persistent-signed-periodic-kernel-retained.v1",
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
