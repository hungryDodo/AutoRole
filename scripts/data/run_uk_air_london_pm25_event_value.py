#!/usr/bin/env python3
"""Run the UK-AIR matched-sensing event-value root-cause matrix."""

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
sys.path.insert(0, str(SRC))

from autorole.utils.provenance import write_exclusive_json as _exclusive_json


def _repository_state() -> tuple[str, str]:
    from autorole.utils.provenance import repository_state

    return repository_state(ROOT)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/tasks/uk_air_london_pm25_event_value.yaml"
    )
    parser.add_argument("--actual", action="store_true")
    arguments = parser.parse_args(argv)
    launch_state = _repository_state()
    from autorole.data.uk_air_london_pm25_event_value_experiment import (
        DEFAULT_CONFIG,
        load_event_value_config,
        run_event_value_experiment,
    )

    config_path = (ROOT / arguments.config).resolve()
    if config_path != DEFAULT_CONFIG.resolve():
        raise ValueError("UK-AIR event-value runner accepts only the canonical config")
    config_bytes = config_path.read_bytes()
    config = load_event_value_config(config_path)
    if not arguments.actual:
        print(json.dumps({
            "ready": True,
            "actual": False,
            "opens_source": False,
            "opens_held_2024": False,
            "writes_output": False,
            "fit_year": 2021,
            "mechanism_selection_year": 2022,
            "development_replication_year": 2023,
            "held_year": 2024,
            "policies": len(config["matrix"]["policies"]),
            "decoder": config["matrix"]["decoder"],
            "expected_rows": int(config["matrix"]["expected_rows"]),
        }, sort_keys=True))
        return 0
    if launch_state[1]:
        raise RuntimeError("actual UK-AIR event-value run requires a clean launch worktree")
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        if os.environ.get(variable) != "1":
            raise RuntimeError(f"actual UK-AIR event-value run requires {variable}=1")
    output = (ROOT / str(config["output_json"])).resolve()
    try:
        output.relative_to(ROOT)
    except ValueError as error:
        raise ValueError("UK-AIR event-value output escapes repository") from error
    ignored = subprocess.run(
        ["git", "check-ignore", "-q", str(output)], cwd=ROOT, check=False
    ).returncode == 0
    if not ignored or output.exists() or output.is_symlink():
        raise FileExistsError("UK-AIR event-value output must be absent and ignored")
    if _repository_state() != launch_state or config_path.read_bytes() != config_bytes:
        raise RuntimeError("repository or config changed before UK-AIR event-value computation")
    started = time.monotonic()
    result = run_event_value_experiment(config_path=config_path)
    elapsed = time.monotonic() - started
    if _repository_state() != launch_state or config_path.read_bytes() != config_bytes:
        raise RuntimeError("repository or config changed during UK-AIR event-value computation")
    result["provenance"] = {
        "commit": launch_state[0],
        "worktree_clean": True,
        "config_sha256": result["config_sha256"],
        "command": list(sys.argv if argv is None else [sys.argv[0], *argv]),
        "numerical_threads": 1,
        "wall_time_seconds": elapsed,
    }
    _exclusive_json(output, result)
    print(json.dumps({
        "output": str(output),
        "decision": result["decision"],
        "wall_time_seconds": elapsed,
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
