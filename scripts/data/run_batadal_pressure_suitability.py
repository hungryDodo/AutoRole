#!/usr/bin/env python3
"""Run the bounded BATADAL pressure-only suitability screen."""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import queue
import subprocess
import sys
import time
import traceback


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
DEFAULT_CONFIG = ROOT / "configs/tasks/batadal_pressure_suitability_v1.yaml"
ALLOWED_UNTRACKED = {
    "scripts/evidence/repair_weekly_package.py",
    "scripts/evidence/verify_weekly_package.py",
    "tests/test_weekly_package_repair.py",
    "tests/test_weekly_package_validator.py",
}


def _repository_state() -> tuple[str, tuple[str, ...], tuple[str, ...]]:
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    lines = subprocess.run(
        ["git", "status", "--porcelain=v1", "--untracked-files=all"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    tracked = tuple(line for line in lines if not line.startswith("?? "))
    untracked = tuple(sorted(line[3:] for line in lines if line.startswith("?? ")))
    return head, tracked, untracked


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


def _child(result_queue: object, config_path: str, data_root: str) -> None:
    try:
        from autorole.data.batadal import load_batadal_dataset
        from autorole.data.batadal_pressure_suitability import (
            load_batadal_pressure_config,
            run_batadal_pressure_suitability,
        )

        config = load_batadal_pressure_config(config_path)
        result = run_batadal_pressure_suitability(
            load_batadal_dataset(data_root), config
        )
    except BaseException as error:
        result_queue.put(
            ("error", type(error).__name__, str(error), traceback.format_exc())
        )
    else:
        result_queue.put(("success", result))


def _run_with_deadline(
    config_path: Path, data_root: Path, maximum_seconds: float
) -> tuple[dict[str, object], float]:
    context = multiprocessing.get_context("spawn")
    result_queue = context.Queue()
    process = context.Process(
        target=_child, args=(result_queue, str(config_path), str(data_root))
    )
    started = time.monotonic()
    try:
        process.start()
        try:
            message = result_queue.get(timeout=maximum_seconds)
        except queue.Empty as error:
            if process.is_alive():
                process.terminate()
            process.join()
            raise TimeoutError("BATADAL pressure screen exceeded its deadline") from error
        remaining = maximum_seconds - (time.monotonic() - started)
        process.join(timeout=max(0.0, remaining))
        elapsed = time.monotonic() - started
        if process.is_alive() or elapsed > maximum_seconds:
            if process.is_alive():
                process.terminate()
            process.join()
            raise TimeoutError("BATADAL pressure screen exceeded its deadline")
        if process.exitcode not in (0, None):
            raise RuntimeError(
                "BATADAL pressure child exited without a usable result "
                f"(exit code {process.exitcode})"
            )
        if message[0] == "error":
            _, kind, detail, child_traceback = message
            raise RuntimeError(
                f"BATADAL pressure screen failed with {kind}: {detail}\n{child_traceback}"
            )
        if message[0] != "success" or len(message) != 2 or not isinstance(message[1], dict):
            raise RuntimeError("BATADAL pressure child returned an invalid result")
        return message[1], elapsed
    finally:
        if process.is_alive():
            process.terminate()
            process.join()
        result_queue.close()
        result_queue.join_thread()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-root", type=Path, default=Path("/home/dodo/projects/datasets"))
    parser.add_argument("--actual", action="store_true")
    arguments = parser.parse_args(argv)
    sys.path.insert(0, str(SRC))
    from autorole.data.batadal_pressure_suitability import (
        load_batadal_pressure_config_text,
    )

    config_path = arguments.config.resolve()
    if config_path != DEFAULT_CONFIG.resolve():
        raise ValueError("BATADAL pressure runner accepts only the canonical config")
    config_bytes = config_path.read_bytes()
    config = load_batadal_pressure_config_text(config_bytes.decode("utf-8"))
    if not arguments.actual:
        print(
            json.dumps(
                {
                    "ready": config["cost"]["projected_upper_seconds"]
                    <= config["cost"]["maximum_pilot_seconds"],
                    "actual": False,
                    "opens_source": False,
                    "opens_sealed_test": False,
                    "writes_output": False,
                    "arms": len(config["arms"]),
                    "oracle_subsets": config["oracle"]["subsets"],
                    "maximum_pilot_seconds": config["cost"]["maximum_pilot_seconds"],
                },
                sort_keys=True,
            )
        )
        return 0

    launch_state = _repository_state()
    if launch_state[1]:
        raise RuntimeError("actual BATADAL pressure screen requires no tracked changes")
    unexpected = set(launch_state[2]) - ALLOWED_UNTRACKED
    if unexpected:
        raise RuntimeError(
            f"actual BATADAL pressure screen found unsafe untracked paths: {sorted(unexpected)}"
        )
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        if os.environ.get(variable) != "1":
            raise RuntimeError(f"actual BATADAL pressure screen requires {variable}=1")
    output_path = ROOT / str(config["output_json"])
    output = output_path.resolve()
    try:
        output.relative_to(ROOT)
    except ValueError as error:
        raise ValueError("BATADAL pressure output escapes the repository") from error
    if output_path.is_symlink() or output.exists():
        raise FileExistsError("BATADAL pressure output must be absent and not a symlink")
    if subprocess.run(
        ["git", "check-ignore", "-q", str(output)], cwd=ROOT, check=False
    ).returncode:
        raise ValueError("BATADAL pressure output must be ignored")
    if _repository_state() != launch_state or config_path.read_bytes() != config_bytes:
        raise RuntimeError("repository or config changed before BATADAL pressure screen")
    result, elapsed = _run_with_deadline(
        config_path,
        arguments.data_root,
        float(config["cost"]["maximum_pilot_seconds"]),
    )
    if _repository_state() != launch_state or config_path.read_bytes() != config_bytes:
        raise RuntimeError("repository or config changed during BATADAL pressure screen")
    result["config"] = config
    result["provenance"] = {
        "commit": launch_state[0],
        "tracked_worktree_clean": True,
        "preserved_untracked": list(launch_state[2]),
        "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "command": list(sys.argv if argv is None else [sys.argv[0], *argv]),
        "numerical_threads": 1,
        "wall_time_seconds": elapsed,
    }
    _exclusive_json(output, result)
    print(
        json.dumps(
            {
                "output": str(output),
                "decision": result["gate"]["decision"],
                "wall_time_seconds": elapsed,
                "sealed_test_opened": False,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
