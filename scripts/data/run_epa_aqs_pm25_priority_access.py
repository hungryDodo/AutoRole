#!/usr/bin/env python3
"""Run the frozen development-only EPA threshold-priority access matrix."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"


def _repository_state() -> tuple[str, str]:
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True,
        capture_output=True, text=True,
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--porcelain=v1", "--untracked-files=all"],
        cwd=ROOT, check=True, capture_output=True, text=True,
    ).stdout
    return head, status


def _exclusive_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(path, flags, 0o600)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/tasks/epa_aqs_pm25_threshold_priority_access.yaml"
    )
    parser.add_argument("--data-root", default="/home/dodo/projects/datasets/epa_aqs_pm25")
    parser.add_argument("--actual", action="store_true")
    arguments = parser.parse_args(argv)
    launch_state = _repository_state()
    sys.path.insert(0, str(SRC))
    from autorole.data.epa_aqs_pm25_priority_access_experiment import (
        DEFAULT_CONFIG,
        load_priority_access_config,
        run_priority_access_experiment,
    )

    config_path = (ROOT / arguments.config).resolve()
    if config_path != DEFAULT_CONFIG.resolve():
        raise ValueError("EPA priority-access runner accepts only canonical config")
    config_bytes = config_path.read_bytes()
    config = load_priority_access_config(config_path)
    parent = (ROOT / str(config["source"]["parent_result"])).resolve()
    parent_bytes = parent.read_bytes() if arguments.actual else b""
    if not arguments.actual:
        print(json.dumps({
            "ready": True,
            "actual": False,
            "opens_source": False,
            "opens_parent_result": False,
            "opens_held_2024": False,
            "writes_output": False,
            "mechanisms": len(config["matrix"]["mechanisms"]),
            "semantic_seeds": len(config["matrix"]["semantic_seeds"]),
            "expected_rows": config["matrix"]["expected_rows"],
        }, sort_keys=True))
        return 0
    if launch_state[1]:
        raise RuntimeError("actual EPA priority-access matrix requires a clean launch worktree")
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        if os.environ.get(variable) != "1":
            raise RuntimeError(f"actual EPA priority-access matrix requires {variable}=1")
    output = (ROOT / str(config["output_json"])).resolve()
    try:
        output.relative_to(ROOT)
        parent.relative_to(ROOT)
    except ValueError as error:
        raise ValueError("EPA priority-access path escapes repository") from error
    ignored = subprocess.run(
        ["git", "check-ignore", "-q", str(output)], cwd=ROOT, check=False
    ).returncode == 0
    if not ignored or output.exists() or output.is_symlink():
        raise FileExistsError("EPA priority-access output must be absent and ignored")
    if _repository_state() != launch_state or config_path.read_bytes() != config_bytes:
        raise RuntimeError("repository or config changed before EPA priority-access matrix")
    started = time.monotonic()
    result = run_priority_access_experiment(
        config_path=config_path, data_root=Path(arguments.data_root)
    )
    elapsed = time.monotonic() - started
    if (
        _repository_state() != launch_state
        or config_path.read_bytes() != config_bytes
        or parent.read_bytes() != parent_bytes
    ):
        raise RuntimeError("repository, config or parent changed during EPA priority-access matrix")
    result["provenance"] = {
        "commit": launch_state[0],
        "worktree_clean": True,
        "config_sha256": result["config_sha256"],
        "parent_artifact_sha256": result["parent_artifact_sha256"],
        "command": list(sys.argv if argv is None else [sys.argv[0], *argv]),
        "numerical_threads": 1,
        "wall_time_seconds": elapsed,
    }
    _exclusive_json(output, result)
    print(json.dumps({
        "output": str(output),
        "decision": result["decision"],
        "selected_mechanism": result["selected_mechanism"],
        "wall_time_seconds": elapsed,
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
