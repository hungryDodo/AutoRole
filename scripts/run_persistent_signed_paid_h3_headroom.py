#!/usr/bin/env python3
"""Dry-run or execute the frozen train-only paid-H3 signed headroom matrix."""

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
DEFAULT_CONFIG = (
    ROOT / "configs/experiments/persistent_signed_paid_h3_headroom_train_v1.json"
)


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
        before.returncode or status.returncode or after.returncode
        or before.stdout.strip() != after.stdout.strip()
        or len(before.stdout.strip()) != 40
    ):
        raise RuntimeError("unable to atomically capture repository state")
    return before.stdout.strip(), status.stdout


LAUNCH_REPOSITORY_STATE = _repository_state()


from autorole.experiment.persistent_signed_headroom_contract import (  # noqa: E402
    load_signed_headroom_contract,
)
from autorole.experiment.persistent_signed_headroom_episode import (  # noqa: E402
    dry_run_readiness,
)
from autorole.experiment.persistent_signed_headroom_execution import (  # noqa: E402
    run_complete_train_experiment,
)
from autorole.utils.provenance import sha256_path  # noqa: E402


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--cpu-threads", type=int, default=1)
    return parser


def _safe_output(path: Path) -> Path:
    target = path.resolve(strict=False)
    if path.exists() or path.is_symlink():
        raise ValueError("refusing to overwrite or follow an existing output path")
    if not target.parent.is_dir():
        raise ValueError("output parent directory must already exist")
    try:
        relative = target.relative_to(ROOT)
    except ValueError:
        return target
    ignored = _git("check-ignore", "--quiet", "--no-index", "--", relative.as_posix())
    if ignored.returncode != 0:
        raise ValueError("repository-local output must be Git-ignored")
    return target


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
        raise ValueError("this bounded experiment requires --cpu-threads=1")
    if args.dry_run == args.run:
        raise ValueError("choose exactly one of --dry-run or --run")
    contract = load_signed_headroom_contract(args.config)
    if contract.execution.cpu_threads != 1:
        raise ValueError("the frozen config must require exactly one CPU thread")
    if args.dry_run:
        readiness = dry_run_readiness(contract)
        print(json.dumps(readiness, sort_keys=True, allow_nan=False))
        return 0
    contract.require_actual_authority()
    relative_output = Path(contract.execution.retained_output_path)
    if relative_output.is_absolute() or ".." in relative_output.parts:
        raise ValueError("retained_output_path must be repository-relative")
    output = _safe_output(ROOT / relative_output)
    start_commit, start_status = LAUNCH_REPOSITORY_STATE
    if start_status:
        raise RuntimeError("retained execution requires a clean Git worktree")
    if _repository_state() != LAUNCH_REPOSITORY_STATE:
        raise RuntimeError("repository changed before execution")
    result = run_complete_train_experiment(contract)
    if _repository_state() != LAUNCH_REPOSITORY_STATE:
        raise RuntimeError("repository changed during execution; refusing to publish")
    provenance = {
        "schema": "autorole.persistent-signed-run-provenance.v1",
        "git_commit": start_commit,
        "git_clean": True,
        "worktree_status_sha256": hashlib.sha256(start_status.encode()).hexdigest(),
        "repository_state_verified_before_and_after": True,
        "config_path": str(args.config.resolve()),
        "config_file_sha256": sha256_path(args.config),
        "config_document_sha256": contract.config_sha256,
        "command": " ".join(shlex.quote(item) for item in sys.argv),
        "cpu_threads": 1,
        "thread_environment": {
            name: os.environ[name]
            for name in (
                "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
            )
        },
        "hardware_used": False,
        "learner_used": False,
        "fresh_evaluation_performed": False,
    }
    document = {
        "schema": "autorole.persistent-signed-paid-h3-retained-artifact.v1",
        "provenance": provenance,
        "result": result,
    }
    json.dumps(document, sort_keys=True, allow_nan=False)
    _exclusive_write(output, document)
    if _repository_state() != LAUNCH_REPOSITORY_STATE:
        raise RuntimeError("repository changed while publishing the output")
    print(json.dumps({
        "schema": document["schema"],
        "output_json": str(output),
        "decision": result["gate"]["decision"],
    }, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
