#!/usr/bin/env python3
"""Run the bounded EPA exact-conflict slot feasibility pilot."""

from __future__ import annotations

import argparse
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
ALLOWED_UNTRACKED = {
    "scripts/evidence/repair_weekly_package.py",
    "scripts/evidence/verify_weekly_package.py",
    "tests/test_weekly_package_repair.py",
    "tests/test_weekly_package_validator.py",
}


def _repository_state() -> tuple[str, tuple[str, ...], tuple[str, ...]]:
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True,
        capture_output=True, text=True,
    ).stdout.strip()
    lines = subprocess.run(
        ["git", "status", "--porcelain=v1", "--untracked-files=all"],
        cwd=ROOT, check=True, capture_output=True, text=True,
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


def _exact_conflict_slots_child(
    result_queue: object, config_path: str, data_root: str
) -> None:
    """Execute the pilot without receiving authority to publish its result."""
    try:
        from autorole.data.epa_aqs_pm25_exact_conflict_slots_experiment import (
            run_exact_conflict_slots_experiment,
        )

        result = run_exact_conflict_slots_experiment(
            config_path=Path(config_path), data_root=Path(data_root)
        )
    except BaseException as error:
        result_queue.put(("error", type(error).__name__, str(error), traceback.format_exc()))
    else:
        result_queue.put(("success", result))


def _run_exact_conflict_slots_with_deadline(
    *,
    config_path: Path,
    data_root: Path,
    maximum_seconds: float,
    context: object | None = None,
    clock: object = time.monotonic,
) -> tuple[dict[str, object], float]:
    """Return only a timely, successful result from an isolated child process."""
    if maximum_seconds < 0:
        raise ValueError("EPA exact-conflict pilot deadline must be non-negative")
    process_context = context or multiprocessing.get_context("spawn")
    result_queue = process_context.Queue()
    process = process_context.Process(
        target=_exact_conflict_slots_child,
        args=(result_queue, str(config_path), str(data_root)),
    )
    started = clock()
    try:
        process.start()
        remaining = maximum_seconds - (clock() - started)
        try:
            message = result_queue.get(timeout=max(0.0, remaining))
        except queue.Empty as error:
            elapsed = clock() - started
            if process.is_alive():
                process.terminate()
            process.join()
            if elapsed >= maximum_seconds:
                raise TimeoutError(
                    "EPA exact-conflict pilot exceeded its wall-time bound "
                    f"({maximum_seconds} seconds)"
                ) from error
            raise RuntimeError("EPA exact-conflict child returned no result") from error
        remaining = maximum_seconds - (clock() - started)
        process.join(timeout=max(0.0, remaining))
        elapsed = clock() - started
        if process.is_alive() or elapsed > maximum_seconds:
            if process.is_alive():
                process.terminate()
            process.join()
            raise TimeoutError(
                "EPA exact-conflict pilot exceeded its wall-time bound "
                f"({maximum_seconds} seconds)"
            )
        if process.exitcode not in (0, None):
            raise RuntimeError(
                "EPA exact-conflict child exited without a result "
                f"(exit code {process.exitcode})"
            )
        if not isinstance(message, tuple) or not message:
            raise RuntimeError("EPA exact-conflict child returned an invalid result")
        if message[0] == "error":
            _, kind, detail, child_traceback = message
            raise RuntimeError(
                f"EPA exact-conflict child failed with {kind}: {detail}\n{child_traceback}"
            )
        if message[0] != "success" or len(message) != 2 or not isinstance(message[1], dict):
            raise RuntimeError("EPA exact-conflict child returned an invalid result")
        return message[1], elapsed
    finally:
        if process.is_alive():
            process.terminate()
            process.join()
        result_queue.close()
        result_queue.join_thread()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/tasks/epa_aqs_pm25_exact_conflict_slots.yaml"
    )
    parser.add_argument("--data-root", default="/home/dodo/projects/datasets/epa_aqs_pm25")
    parser.add_argument("--actual", action="store_true")
    arguments = parser.parse_args(argv)
    launch_state = _repository_state()
    sys.path.insert(0, str(SRC))
    from autorole.data.epa_aqs_pm25_exact_conflict_slots_experiment import (
        DEFAULT_CONFIG,
        PARENT_RESULT,
        load_exact_conflict_slots_config,
    )

    config_path = (ROOT / arguments.config).resolve()
    if config_path != DEFAULT_CONFIG.resolve():
        raise ValueError("EPA exact-conflict runner accepts only canonical config")
    config_bytes = config_path.read_bytes()
    config = load_exact_conflict_slots_config(config_path)
    cost = config["cost"]
    projection = (
        float(cost["parent_observed_wall_seconds"])
        * float(cost["conservative_projection_multiplier"])
    )
    if not arguments.actual:
        print(json.dumps({
            "ready": projection <= float(cost["maximum_pilot_seconds"]),
            "actual": False,
            "opens_source": False,
            "opens_parent_result": False,
            "opens_held_2024": False,
            "writes_output": False,
            "mechanisms": len(config["matrix"]["mechanisms"]),
            "expected_rows": config["matrix"]["expected_rows"],
            "projected_upper_seconds": projection,
            "maximum_pilot_seconds": cost["maximum_pilot_seconds"],
        }, sort_keys=True))
        return 0
    if launch_state[1]:
        raise RuntimeError("actual EPA exact-conflict pilot requires no tracked changes")
    unexpected = set(launch_state[2]) - ALLOWED_UNTRACKED
    if unexpected:
        raise RuntimeError(
            "actual EPA exact-conflict pilot found unsafe untracked paths: "
            f"{sorted(unexpected)}"
        )
    if projection > float(cost["maximum_pilot_seconds"]):
        raise RuntimeError("EPA exact-conflict projected cost exceeds pilot bound")
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        if os.environ.get(variable) != "1":
            raise RuntimeError(f"actual EPA exact-conflict pilot requires {variable}=1")
    output_path = ROOT / str(config["output_json"])
    if output_path.is_symlink():
        raise FileExistsError("EPA exact-conflict output must not be a symlink")
    output = output_path.resolve()
    parent = PARENT_RESULT.resolve()
    try:
        output.relative_to(ROOT)
        parent.relative_to(ROOT)
    except ValueError as error:
        raise ValueError("EPA exact-conflict path escapes repository") from error
    ignored = subprocess.run(
        ["git", "check-ignore", "-q", str(output)], cwd=ROOT, check=False
    ).returncode == 0
    if not ignored or output.exists():
        raise FileExistsError("EPA exact-conflict output must be absent and ignored")
    parent_bytes = parent.read_bytes()
    if _repository_state() != launch_state or config_path.read_bytes() != config_bytes:
        raise RuntimeError("repository or config changed before EPA exact-conflict pilot")
    result, elapsed = _run_exact_conflict_slots_with_deadline(
        config_path=config_path,
        data_root=Path(arguments.data_root),
        maximum_seconds=float(cost["maximum_pilot_seconds"]),
    )
    if (
        _repository_state() != launch_state
        or config_path.read_bytes() != config_bytes
        or parent.read_bytes() != parent_bytes
    ):
        raise RuntimeError(
            "repository, config or parent changed during EPA exact-conflict pilot"
        )
    result["provenance"] = {
        "commit": launch_state[0],
        "tracked_worktree_clean": True,
        "preserved_untracked": list(launch_state[2]),
        "config_sha256": result["config_sha256"],
        "parent_artifact_sha256": result["parent_artifact_sha256"],
        "command": list(sys.argv if argv is None else [sys.argv[0], *argv]),
        "numerical_threads": 1,
        "projected_upper_seconds": projection,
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
