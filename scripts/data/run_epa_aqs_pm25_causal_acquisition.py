#!/usr/bin/env python3
"""Run the bounded development-only EPA causal acquisition matrix."""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
from pathlib import Path
import queue
import resource
import subprocess
import sys
import time
import traceback
from typing import Callable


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


def _self_peak_rss_bytes() -> int:
    # Linux reports ru_maxrss in KiB. AutoRole's execution environment is Linux.
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024


def _linux_process_peak_rss_bytes(pid: int) -> int:
    """Read a live child's Linux high-water RSS without adding a dependency."""
    try:
        rows = (Path("/proc") / str(pid) / "status").read_text(
            encoding="utf-8"
        ).splitlines()
    except (FileNotFoundError, PermissionError, ProcessLookupError):
        return 0
    values = {}
    for row in rows:
        if row.startswith(("VmHWM:", "VmRSS:")):
            key, value, unit = row.split()
            if unit != "kB":
                raise RuntimeError("unexpected Linux process-memory unit")
            values[key.rstrip(":")] = int(value) * 1024
    return values.get("VmHWM", values.get("VmRSS", 0))


def _child(queue_object: object, config: str, data_root: str) -> None:
    try:
        from autorole.data.epa_aqs_pm25_causal_acquisition import (
            run_causal_acquisition_experiment,
        )
        result = run_causal_acquisition_experiment(config, data_root)
        queue_object.put(("success", result, _self_peak_rss_bytes()))
    except BaseException as error:
        queue_object.put((
            "error", type(error).__name__, str(error), traceback.format_exc(),
            _self_peak_rss_bytes(),
        ))


def _run_child(
    *,
    config_path: Path,
    data_root: Path,
    maximum_seconds: float,
    maximum_peak_rss_bytes: int,
    context: object | None = None,
    clock: Callable[[], float] = time.monotonic,
    rss_reader: Callable[[int], int] = _linux_process_peak_rss_bytes,
) -> tuple[dict[str, object], float, int]:
    if maximum_seconds <= 0 or maximum_peak_rss_bytes <= 0:
        raise ValueError("EPA acquisition resource bounds must be positive")
    process_context = context or multiprocessing.get_context("spawn")
    result_queue = process_context.Queue()
    process = process_context.Process(
        target=_child, args=(result_queue, str(config_path), str(data_root))
    )
    started = clock()
    try:
        process.start()
        message: object | None = None
        observed_peak = 0
        while message is None:
            if process.pid is not None:
                observed_peak = max(observed_peak, rss_reader(int(process.pid)))
            if observed_peak > maximum_peak_rss_bytes:
                if process.is_alive():
                    process.terminate()
                process.join()
                raise MemoryError("EPA acquisition exceeded the live peak-RSS bound")
            remaining = maximum_seconds - (clock() - started)
            if remaining <= 0:
                if process.is_alive():
                    process.terminate()
                process.join()
                raise TimeoutError("EPA acquisition exceeded the wall-time bound")
            try:
                message = result_queue.get(timeout=min(0.05, remaining))
            except queue.Empty as error:
                if process.is_alive():
                    continue
                process.join()
                raise RuntimeError(
                    "EPA acquisition child exited without returning a result"
                ) from error
        process.join(timeout=max(0.0, maximum_seconds - (clock() - started)))
        elapsed = clock() - started
        if process.is_alive() or elapsed > maximum_seconds:
            if process.is_alive():
                process.terminate()
            process.join()
            raise TimeoutError("EPA acquisition exceeded the wall-time bound")
        if not isinstance(message, tuple) or not message:
            raise RuntimeError("EPA acquisition child returned an invalid message")
        peak = max(observed_peak, int(message[-1]))
        if peak > maximum_peak_rss_bytes:
            raise MemoryError("EPA acquisition exceeded the peak-RSS bound")
        if message[0] == "error":
            raise RuntimeError(
                f"EPA acquisition child failed with {message[1]}: {message[2]}\n{message[3]}"
            )
        if message[0] != "success" or not isinstance(message[1], dict):
            raise RuntimeError("EPA acquisition child returned an invalid result")
        return message[1], elapsed, peak
    finally:
        if process.is_alive():
            process.terminate()
            process.join()
        result_queue.close()
        result_queue.join_thread()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="configs/tasks/epa_aqs_pm25_causal_acquisition_feasibility.yaml",
    )
    parser.add_argument(
        "--data-root", default="/home/dodo/projects/datasets/epa_aqs_pm25"
    )
    parser.add_argument("--actual", action="store_true")
    arguments = parser.parse_args(argv)
    launch_state = _repository_state()
    sys.path.insert(0, str(SRC))
    from autorole.data.epa_aqs_pm25_causal_acquisition import (
        DEFAULT_CONFIG,
        PROFILE,
        SENTINEL_PARENT,
        load_causal_acquisition_config,
    )

    config_path = (ROOT / arguments.config).resolve()
    if config_path != DEFAULT_CONFIG.resolve():
        raise ValueError("EPA acquisition runner accepts only the canonical config")
    config = load_causal_acquisition_config(config_path)
    bounds = config["boundaries"]
    if not arguments.actual:
        print(json.dumps({
            "ready": True,
            "actual": False,
            "opens_source": False,
            "opens_parent_results": False,
            "opens_held_2024_or_Detroit": False,
            "writes_output": False,
            "mechanisms": 9,
            "expected_rows": 36,
            "expected_comparisons": 40,
            "maximum_seconds": bounds["maximum_single_thread_wall_seconds"],
            "maximum_peak_rss_bytes": bounds["maximum_peak_rss_bytes"],
        }, sort_keys=True))
        return 0
    if launch_state[1]:
        raise RuntimeError("actual EPA acquisition requires a completely clean launch worktree")
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        if os.environ.get(variable) != "1":
            raise RuntimeError(f"actual EPA acquisition requires {variable}=1")
    output = (ROOT / str(config["output_json"])).resolve()
    try:
        output.relative_to(ROOT)
    except ValueError as error:
        raise ValueError("EPA acquisition output escapes the repository") from error
    ignored = subprocess.run(
        ["git", "check-ignore", "-q", str(output)], cwd=ROOT, check=False
    ).returncode == 0
    if not ignored or output.exists() or output.is_symlink():
        raise FileExistsError("EPA acquisition output must be absent, ignored and non-symlink")
    snapshots = {
        config_path: config_path.read_bytes(),
        PROFILE: PROFILE.read_bytes(),
        SENTINEL_PARENT: SENTINEL_PARENT.read_bytes(),
    }
    result, elapsed, peak = _run_child(
        config_path=config_path,
        data_root=Path(arguments.data_root),
        maximum_seconds=float(bounds["maximum_single_thread_wall_seconds"]),
        maximum_peak_rss_bytes=int(bounds["maximum_peak_rss_bytes"]),
    )
    if _repository_state() != launch_state or any(
        path.read_bytes() != before for path, before in snapshots.items()
    ):
        raise RuntimeError("repository, config or parent changed during EPA acquisition")
    result["provenance"] = {
        "commit": launch_state[0],
        "worktree_clean": True,
        "command": list(sys.argv if argv is None else [sys.argv[0], *argv]),
        "numerical_threads": 1,
        "wall_time_seconds": elapsed,
        "peak_rss_bytes": peak,
    }
    _exclusive_json(output, result)
    print(json.dumps({
        "output": str(output),
        "decision": result["decision"],
        "selected_candidate": result["selected_candidate"],
        "wall_time_seconds": elapsed,
        "peak_rss_bytes": peak,
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
