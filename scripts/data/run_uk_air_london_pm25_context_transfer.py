#!/usr/bin/env python3
"""Run the UK-AIR 2021-fit, 2022-select, 2023-replication matrix."""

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
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/tasks/uk_air_london_pm25_context_transfer.yaml"
    )
    parser.add_argument("--actual", action="store_true")
    arguments = parser.parse_args(argv)
    launch_state = _repository_state()
    sys.path.insert(0, str(SRC))
    from autorole.data.uk_air_london_pm25_context_experiment import (
        DEFAULT_CONFIG,
        load_context_transfer_config,
        run_context_transfer_experiment,
    )

    config_path = (ROOT / arguments.config).resolve()
    if config_path != DEFAULT_CONFIG.resolve():
        raise ValueError("UK-AIR context runner accepts only the canonical config")
    config_bytes = config_path.read_bytes()
    config = load_context_transfer_config(config_path)
    if not arguments.actual:
        print(json.dumps({
            "ready": True,
            "actual": False,
            "opens_source": False,
            "writes_output": False,
            "fit_year": 2021,
            "mechanism_selection_year": 2022,
            "development_replication_year": 2023,
            "held_year": 2024,
            "held_values_opened": False,
            "policies": len(config["matrix"]["policies"]),
            "decoders": len(config["matrix"]["decoders"]),
            "expected_rows": int(config["matrix"]["expected_rows"]),
        }, sort_keys=True))
        return 0
    if launch_state[1]:
        raise RuntimeError("actual UK-AIR matrix requires a clean launch worktree")
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        if os.environ.get(variable) != "1":
            raise RuntimeError(f"actual UK-AIR matrix requires {variable}=1")
    output = (ROOT / str(config["output_json"])).resolve()
    try:
        output.relative_to(ROOT)
    except ValueError as error:
        raise ValueError("UK-AIR context output escapes repository") from error
    ignored = subprocess.run(
        ["git", "check-ignore", "-q", str(output)], cwd=ROOT, check=False
    ).returncode == 0
    if not ignored or output.exists() or output.is_symlink():
        raise FileExistsError("UK-AIR context output must be absent and ignored")
    if _repository_state() != launch_state or config_path.read_bytes() != config_bytes:
        raise RuntimeError("repository or config changed before UK-AIR computation")
    result = run_context_transfer_experiment(config_path=config_path)
    if _repository_state() != launch_state or config_path.read_bytes() != config_bytes:
        raise RuntimeError("repository or config changed during UK-AIR computation")
    result["provenance"] = {
        "commit": launch_state[0],
        "worktree_clean": True,
        "config_sha256": result["config_sha256"],
        "command": list(sys.argv if argv is None else [sys.argv[0], *argv]),
        "numerical_threads": 1,
    }
    _exclusive_json(output, result)
    print(json.dumps({"output": str(output), "decision": result["decision"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
