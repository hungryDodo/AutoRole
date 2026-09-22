#!/usr/bin/env python3
"""Run the bounded, clean-worktree EPA t+2 predictive utility preflight."""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import queue
import resource
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from autorole.data.epa_aqs_pm25_tplus2_predictive_utility import (  # noqa: E402
    CAUSAL,
    DEFAULT_CONFIG,
    PROFILE,
    load_predictive_utility_config,
    run_predictive_utility_preflight,
)


def _state() -> tuple[str, str]:
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--porcelain=v1", "--untracked-files=all"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return head, status


def _exclusive(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(
        path,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
        0o600,
    )
    try:
        with os.fdopen(descriptor, "w") as stream:
            json.dump(payload, stream, sort_keys=True, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def _rss(pid: int) -> int:
    try:
        rows = (Path("/proc") / str(pid) / "status").read_text().splitlines()
        fields = {
            row.split()[0][:-1]: int(row.split()[1]) * 1024
            for row in rows
            if row.startswith(("VmHWM:", "VmRSS:"))
        }
        return fields.get("VmHWM", fields.get("VmRSS", 0))
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        return 0


def _child(result_queue, config: str, data_root: str) -> None:
    try:
        result = run_predictive_utility_preflight(config, data_root)
        result_queue.put(
            (
                "ok",
                result,
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            )
        )
    except BaseException as error:
        result_queue.put(
            (
                "error",
                type(error).__name__,
                str(error),
                traceback.format_exc(),
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            )
        )


def _run(
    config: Path, data_root: Path, seconds: float, memory_limit: int,
) -> tuple[dict[str, object], float, int]:
    context = multiprocessing.get_context("spawn")
    result_queue = context.Queue()
    process = context.Process(
        target=_child, args=(result_queue, str(config), str(data_root))
    )
    started = time.monotonic()
    peak = 0
    process.start()
    try:
        while True:
            peak = max(peak, _rss(process.pid or 0))
            remaining = seconds - (time.monotonic() - started)
            if peak > memory_limit:
                raise MemoryError("EPA predictive preflight exceeded live peak-RSS bound")
            if remaining <= 0:
                raise TimeoutError("EPA predictive preflight exceeded wall-time bound")
            try:
                message = result_queue.get(timeout=min(0.05, remaining))
                break
            except queue.Empty:
                if not process.is_alive():
                    raise RuntimeError("EPA predictive child exited without result")
        process.join(max(0.0, seconds - (time.monotonic() - started)))
        elapsed = time.monotonic() - started
        if process.is_alive() or elapsed > seconds:
            raise TimeoutError("EPA predictive preflight exceeded wall-time bound")
        peak = max(peak, int(message[-1]))
        if peak > memory_limit:
            raise MemoryError("EPA predictive preflight exceeded peak-RSS bound")
        if message[0] != "ok":
            raise RuntimeError(
                f"EPA predictive child failed with {message[1]}: {message[2]}\n"
                f"{message[3]}"
            )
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
        default="configs/tasks/epa_aqs_pm25_tplus2_predictive_utility_preflight.yaml",
    )
    parser.add_argument("--data-root", default="/home/dodo/projects/datasets/epa_aqs_pm25")
    parser.add_argument("--actual", action="store_true")
    arguments = parser.parse_args(argv)
    config = (ROOT / arguments.config).resolve()
    if config != DEFAULT_CONFIG.resolve():
        raise ValueError("EPA predictive runner accepts only canonical config")
    loaded = load_predictive_utility_config(config)
    if not arguments.actual:
        print(json.dumps({
            "ready": True,
            "actual": False,
            "opens_source": False,
            "opens_parent_results": False,
            "opens_held_2024_or_Detroit": False,
            "writes_output": False,
            "expected_rows": 80,
            "expected_comparisons": 96,
            "maximum_seconds": 180,
            "maximum_peak_rss_bytes": 2_147_483_648,
        }, sort_keys=True))
        return 0

    launch = _state()
    if launch[1]:
        raise RuntimeError(
            "actual EPA predictive preflight requires a completely clean launch worktree"
        )
    thread_variables = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
    if any(os.environ.get(name) != "1" for name in thread_variables):
        raise RuntimeError("actual EPA predictive preflight requires one numerical thread")
    configured_output = ROOT / str(loaded["output_json"])
    output_is_symlink = configured_output.is_symlink()
    output = configured_output.resolve()
    ignored = subprocess.run(
        ["git", "check-ignore", "-q", str(output)], cwd=ROOT
    ).returncode == 0
    if (
        not output.is_relative_to(ROOT)
        or output_is_symlink
        or output.exists()
        or not ignored
    ):
        raise FileExistsError(
            "EPA predictive output must be absent, ignored and non-symlink"
        )
    snapshots = {path: path.read_bytes() for path in (config, PROFILE, CAUSAL)}
    boundaries = loaded.get("boundaries", {})
    seconds = float(boundaries.get("maximum_single_thread_wall_seconds", 180))
    memory_limit = int(boundaries.get("maximum_peak_rss_bytes", 2_147_483_648))
    result, elapsed, peak = _run(
        config, Path(arguments.data_root), seconds, memory_limit
    )
    if _state() != launch or any(
        path.read_bytes() != value for path, value in snapshots.items()
    ):
        raise RuntimeError("repository, config or parent changed during EPA predictive preflight")
    result["provenance"] = {
        "commit": launch[0],
        "worktree_clean": True,
        "numerical_threads": 1,
        "wall_time_seconds": elapsed,
        "peak_rss_bytes": peak,
    }
    _exclusive(output, result)
    print(json.dumps({
        "output": str(output),
        "decision": result["decision"],
        "selected_candidate": result["selected_candidate"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
