#!/usr/bin/env python3
"""Run the bounded Indoor Spatial Patterns active-role development matrix."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"


def _repository_state() -> tuple[str, str]:
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--porcelain=v1", "--untracked-files=all"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return head, status


def _exclusive_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="configs/tasks/indoor_spatial_patterns_active_role_development.yaml",
    )
    parser.add_argument("--actual", action="store_true")
    arguments = parser.parse_args(argv)

    launch_head, launch_status = _repository_state()
    sys.path.insert(0, str(SRC))
    from autorole.data.indoor_spatial_patterns_active_role_development import (
        DEFAULT_CONFIG,
        load_active_role_config,
        run_active_role_development_matrix,
        sha256_path,
    )

    config_path = (ROOT / arguments.config).resolve()
    if config_path != DEFAULT_CONFIG.resolve():
        raise ValueError("active-role runner accepts only the canonical config")
    config = load_active_role_config(config_path)
    if not arguments.actual:
        print(
            json.dumps(
                {
                    "ready": True,
                    "actual": False,
                    "opens_source": False,
                    "writes_output": False,
                    "fit_campaign": "Sample00",
                    "consumed_replication": "Sample01",
                    "held_opened": False,
                    "views": list(config["task"]["views"]),
                    "arms_per_phase_and_view": len(config["arms"]["rows"]),
                },
                sort_keys=True,
            )
        )
        return 0
    if launch_status:
        raise RuntimeError("actual active-role matrix requires a clean launch worktree")
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        if os.environ.get(variable) != "1":
            raise RuntimeError(f"actual active-role matrix requires {variable}=1")
    output = (ROOT / str(config["output_json"])).resolve()
    try:
        output.relative_to(ROOT)
    except ValueError as exc:
        raise ValueError("active-role output escapes repository") from exc
    ignored = subprocess.run(
        ["git", "check-ignore", "-q", str(output)], cwd=ROOT, check=False
    ).returncode == 0
    if not ignored or output.exists() or output.is_symlink():
        raise FileExistsError("active-role output must be absent and ignored")
    config_sha = sha256_path(config_path)
    if _repository_state() != (launch_head, launch_status):
        raise RuntimeError("repository changed before active-role computation")
    result = run_active_role_development_matrix(config_path=config_path)
    if (
        _repository_state() != (launch_head, launch_status)
        or sha256_path(config_path) != config_sha
    ):
        raise RuntimeError("repository or config changed during active-role computation")
    result["provenance"] = {
        "commit": launch_head,
        "worktree_clean": True,
        "config_sha256": config_sha,
        "command": list(sys.argv if argv is None else [sys.argv[0], *argv]),
        "numerical_threads": 1,
    }
    _exclusive_json(output, result)
    print(json.dumps({"output": str(output), "decision": result["decision"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
