#!/usr/bin/env python3
"""Dry-check or reviewer-authorized run of persistent event-region headroom."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _git(command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *command], cwd=ROOT, check=False, capture_output=True, text=True,
        timeout=10,
    )


def _repository_state() -> tuple[str, str]:
    before = _git(["rev-parse", "HEAD"])
    status = _git(["status", "--porcelain=v1", "--untracked-files=all"])
    after = _git(["rev-parse", "HEAD"])
    if (
        before.returncode or status.returncode or after.returncode
        or before.stdout.strip() != after.stdout.strip()
        or len(before.stdout.strip()) != 40
    ):
        raise RuntimeError("unable to atomically capture repository state")
    return before.stdout.strip(), status.stdout


# Capture the code identity before importing project code. Retained execution must
# compute and publish against this exact clean state.
LAUNCH_REPOSITORY_STATE = _repository_state()


from autorole.experiment.persistent_event_region_headroom import load_contract  # noqa: E402
from autorole.experiment.persistent_event_region_headroom_execution import (  # noqa: E402
    dry_run_plan,
    run_headroom_experiment,
)


def _require_one_thread() -> None:
    names = (
        "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    )
    wrong = tuple(name for name in names if os.environ.get(name) != "1")
    if wrong:
        raise ValueError(
            "actual execution requires explicit single-thread environment: "
            + ",".join(wrong)
        )


def _exclusive_json(path: Path, payload: dict[str, object]) -> None:
    resolved = path.resolve()
    root = (ROOT / "outputs" / "exploratory").resolve()
    if root not in resolved.parents:
        raise ValueError("output must remain below outputs/exploratory")
    encoded = (
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(descriptor, "wb") as stream:
        stream.write(encoded)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--execute-reviewed", action="store_true")
    parser.add_argument("--reviewer-go", default=None)
    args = parser.parse_args()
    try:
        contract = load_contract(args.contract)
        if args.dry_run:
            if args.reviewer_go is not None:
                raise ValueError("dry-run cannot carry a reviewer authorization token")
            print(json.dumps(dry_run_plan(contract), sort_keys=True, allow_nan=False))
            return 0
        contract.require_actual_authority()
        expected_go = f"GO:{contract.contract_id}"
        if args.reviewer_go != expected_go:
            raise ValueError(
                f"actual execution requires --reviewer-go {expected_go}"
            )
        _require_one_thread()
        commit, launch_status = LAUNCH_REPOSITORY_STATE
        if launch_status:
            raise ValueError("reviewed scientific execution requires a clean worktree")
        output = ROOT / contract.output_json
        if output.exists() or output.is_symlink():
            raise ValueError(f"experiment output already exists: {output}")
        if _repository_state() != LAUNCH_REPOSITORY_STATE:
            raise RuntimeError("repository changed before execution")
        result = run_headroom_experiment(contract)
        result["provenance"] = {
            "commit": commit,
            "contract_path": args.contract.as_posix(),
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "command": " ".join(shlex.quote(value) for value in sys.argv),
            "worktree_clean_before_run": True,
            "worktree_status_sha256": hashlib.sha256(
                launch_status.encode()
            ).hexdigest(),
            "repository_state_verified_before_and_after": True,
            "single_thread": True,
            "reviewer_go": expected_go,
        }
        if _repository_state() != LAUNCH_REPOSITORY_STATE:
            raise RuntimeError(
                "repository changed during execution; refusing to publish"
            )
        _exclusive_json(output, result)
        print(json.dumps({
            "decision": result["admission"]["decision"],
            "output_json": contract.output_json,
            "scientific_run": True,
        }, sort_keys=True))
        return 0
    except (
        OSError, KeyError, TypeError, ValueError, RuntimeError,
        json.JSONDecodeError, subprocess.CalledProcessError,
    ) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
