#!/usr/bin/env python3
"""Run the frozen BATADAL all-SCADA temporal-accumulation root-cause analysis."""

from __future__ import annotations

import argparse
import hashlib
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
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
DEFAULT_CONFIG = ROOT / "configs/tasks/batadal_all_scada_temporal_accumulation_rootcause_v1.yaml"
ALLOWED_UNTRACKED = {
    "scripts/evidence/repair_weekly_package.py",
    "scripts/evidence/verify_weekly_package.py",
    "tests/test_weekly_package_repair.py",
    "tests/test_weekly_package_validator.py",
}
PARENT_CONFIG_SHA256 = "2c8b03c1ea8473001407b19adda81488c1ac54bb3ccd9a8c96be611662c0ba09"
PARENT_RESULT_SHA256 = "e9eef90e9caa11de9b20ce11251eb1344869ebb273a38a08b98acd8bd678a7e3"


def _repository_state() -> tuple[str, tuple[str, ...], tuple[str, ...]]:
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()
    lines = subprocess.run(
        ["git", "status", "--porcelain=v1", "--untracked-files=all"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    return (
        head,
        tuple(line for line in lines if not line.startswith("?? ")),
        tuple(sorted(line[3:] for line in lines if line.startswith("?? "))),
    )


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _bound_file(path: Path, expected_sha256: str, label: str) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError(f"{label} must be a regular non-symlink file: {path}")
    payload = path.read_bytes()
    actual = _sha256(payload)
    if actual != expected_sha256:
        raise ValueError(f"{label} SHA-256 mismatch: expected {expected_sha256}, got {actual}")
    return payload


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


def _peak_rss_bytes() -> int:
    peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return peak if sys.platform == "darwin" else peak * 1024


def _child(
    result_queue: object,
    config_text: str,
    parent_config_text: str,
    parent_result_text: str,
    data_root: str,
) -> None:
    try:
        # Keep all source loading in this spawned process.  In particular, the
        # parent process only validates frozen bytes and never opens the dataset.
        from autorole.data.batadal import load_batadal_dataset
        from autorole.data.batadal_all_scada_config import load_text as load_parent_config_text
        from autorole.data.batadal_all_scada_temporal_config import load_text
        from autorole.data.batadal_all_scada_temporal import (
            run_batadal_all_scada_temporal_accumulation_rootcause,
        )

        config = load_text(config_text)
        parent_config = load_parent_config_text(parent_config_text)
        parent_result = json.loads(parent_result_text)
        result = run_batadal_all_scada_temporal_accumulation_rootcause(
            load_batadal_dataset(data_root), config, parent_config, parent_result
        )
    except BaseException as error:
        result_queue.put(("error", type(error).__name__, str(error), traceback.format_exc()))
    else:
        result_queue.put(("success", result, _peak_rss_bytes()))


def _run_with_deadline(
    config_text: str,
    parent_config_text: str,
    parent_result_text: str,
    data_root: Path,
    maximum_seconds: float,
) -> tuple[dict[str, Any], float, int]:
    context = multiprocessing.get_context("spawn")
    result_queue = context.Queue()
    process = context.Process(
        target=_child,
        args=(result_queue, config_text, parent_config_text, parent_result_text, str(data_root)),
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
            raise TimeoutError("BATADAL temporal-accumulation root cause exceeded its deadline") from error
        remaining = maximum_seconds - (time.monotonic() - started)
        process.join(timeout=max(0.0, remaining))
        elapsed = time.monotonic() - started
        if process.is_alive() or elapsed > maximum_seconds:
            if process.is_alive():
                process.terminate()
            process.join()
            raise TimeoutError("BATADAL temporal-accumulation root cause exceeded its deadline")
        if process.exitcode not in (0, None):
            raise RuntimeError(f"BATADAL temporal-accumulation child exited with code {process.exitcode}")
        if message[0] == "error":
            _, kind, detail, child_traceback = message
            raise RuntimeError(f"BATADAL temporal-accumulation root cause failed with {kind}: {detail}\n{child_traceback}")
        if (
            message[0] != "success"
            or len(message) != 3
            or not isinstance(message[1], dict)
            or not isinstance(message[2], int)
            or message[2] < 0
        ):
            raise RuntimeError("BATADAL temporal-accumulation child returned an invalid result")
        return message[1], elapsed, message[2]
    finally:
        if process.is_alive():
            process.terminate()
            process.join()
        result_queue.close()
        result_queue.join_thread()


def _parent_paths(config: dict[str, Any]) -> tuple[Path, Path, str, str]:
    parents = config.get("parents", config.get("parent"))
    if not isinstance(parents, dict):
        raise ValueError("temporal-accumulation config has no parent binding")
    binding = next((value for value in parents.values() if isinstance(value, dict) and "config" in value and "result" in value), None)
    if binding is None:
        raise ValueError("temporal-accumulation config has no complete parent binding")
    parent_config = binding["config"]
    parent_result = binding["result"]
    if not isinstance(parent_config, dict) or not isinstance(parent_result, dict):
        raise ValueError("temporal-accumulation parent binding is malformed")
    config_sha = parent_config.get("sha256")
    result_sha = parent_result.get("sha256")
    if config_sha != PARENT_CONFIG_SHA256 or result_sha != PARENT_RESULT_SHA256:
        raise ValueError("temporal-accumulation parent hashes are not the frozen bindings")
    return ROOT / parent_config["path"], ROOT / parent_result["path"], config_sha, result_sha


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-root", type=Path, default=Path("/home/dodo/projects/datasets"))
    parser.add_argument("--actual", action="store_true")
    arguments = parser.parse_args(argv)
    sys.path.insert(0, str(SRC))
    from autorole.data.batadal_all_scada_temporal_config import load_text

    config_path = arguments.config.resolve()
    if config_path != DEFAULT_CONFIG.resolve():
        raise ValueError("BATADAL temporal-accumulation runner accepts only the canonical config")
    config_bytes = config_path.read_bytes()
    config = load_text(config_bytes.decode("utf-8"))
    if not arguments.actual:
        print(json.dumps({
            "ready": True, "actual": False, "opens_source": False,
            "opens_parent_config": False, "opens_parent_result": False,
            "opens_sealed_test": False, "writes_output": False,
            "maximum_seconds": config["cost"]["maximum_seconds"],
            "maximum_memory_gib": config["cost"]["maximum_memory_gib"],
        }, sort_keys=True))
        return 0

    launch_state = _repository_state()
    if launch_state[1]:
        raise RuntimeError("actual BATADAL temporal-accumulation root cause requires no tracked changes")
    unexpected = set(launch_state[2]) - ALLOWED_UNTRACKED
    if unexpected:
        raise RuntimeError(f"actual BATADAL temporal-accumulation root cause found unsafe untracked paths: {sorted(unexpected)}")
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        if os.environ.get(variable) != "1":
            raise RuntimeError(f"actual BATADAL temporal-accumulation root cause requires {variable}=1")

    parent_config_path, parent_result_path, _, _ = _parent_paths(config)
    parent_config_bytes = _bound_file(parent_config_path, PARENT_CONFIG_SHA256, "BATADAL parent config")
    parent_result_bytes = _bound_file(parent_result_path, PARENT_RESULT_SHA256, "BATADAL parent result")
    output = ROOT / config["output_json"]
    if output.is_symlink() or output.exists():
        raise FileExistsError("BATADAL temporal-accumulation output must be absent and not a symlink")
    try:
        output.resolve().relative_to(ROOT)
    except ValueError as error:
        raise ValueError("BATADAL temporal-accumulation output escapes the repository") from error
    if subprocess.run(["git", "check-ignore", "-q", str(output)], cwd=ROOT, check=False).returncode:
        raise ValueError("BATADAL temporal-accumulation output must be ignored")
    frozen_files = (config_bytes, parent_config_bytes, parent_result_bytes)
    if _repository_state() != launch_state:
        raise RuntimeError("repository changed before BATADAL temporal-accumulation root cause")
    result, elapsed, child_peak_rss_bytes = _run_with_deadline(
        config_bytes.decode("utf-8"), parent_config_bytes.decode("utf-8"),
        parent_result_bytes.decode("utf-8"), arguments.data_root,
        float(config["cost"]["maximum_seconds"]),
    )
    maximum_rss_bytes = int(float(config["cost"]["maximum_memory_gib"]) * 1024**3)
    if child_peak_rss_bytes > maximum_rss_bytes:
        raise MemoryError(f"BATADAL temporal-accumulation child peak RSS exceeds frozen memory cap: {child_peak_rss_bytes} > {maximum_rss_bytes} bytes")
    if _repository_state() != launch_state or frozen_files != (config_path.read_bytes(), parent_config_path.read_bytes(), parent_result_path.read_bytes()):
        raise RuntimeError("repository or frozen inputs changed during BATADAL temporal-accumulation root cause")
    result["config"] = config
    result["provenance"] = {
        "head": launch_state[0], "commit": launch_state[0], "tracked_worktree_clean": True,
        "preserved_untracked": list(launch_state[2]), "config_sha256": _sha256(config_bytes),
        "parent_config_sha256": PARENT_CONFIG_SHA256, "parent_result_sha256": PARENT_RESULT_SHA256,
        "command": list(sys.argv if argv is None else [sys.argv[0], *argv]),
        "numerical_threads": 1, "wall_time_seconds": elapsed,
        "child_peak_rss_bytes": child_peak_rss_bytes, "maximum_child_rss_bytes": maximum_rss_bytes,
        "sealed_test_opened": False,
    }
    _exclusive_json(output, result)
    print(json.dumps({
        "output": str(output),
        "decision": result.get("gate", {}).get("decision"),
        "wall_time_seconds": elapsed,
        "child_peak_rss_bytes": child_peak_rss_bytes,
        "sealed_test_opened": False,
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
