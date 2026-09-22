#!/usr/bin/env python3
"""Single-thread EPA factorial with a source-free gate and hard resource limits."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
THREADS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
BENCHMARK_SECONDS, BENCHMARK_BYTES = 60, 1_073_741_824
ACTUAL_SECONDS, ACTUAL_BYTES = 180, 2_147_483_648


def _state():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()
    return {"commit": git("rev-parse", "HEAD"),
            "tracked_diff": git("diff", "HEAD", "--"),
            "status": git("status", "--short")}


def _rss(pid):
    try:
        rows = (Path("/proc") / str(pid) / "status").read_text().splitlines()
        return max((int(row.split()[1]) * 1024 for row in rows
                    if row.startswith(("VmHWM:", "VmRSS:"))), default=0)
    except FileNotFoundError:
        return 0


def _run(command, seconds, memory_limit):
    """One low-priority child; the address-space cap precedes Python imports."""
    if seconds <= 0 or memory_limit <= 0:
        raise ValueError("positive resource limits required")
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    environment.update({name: "1" for name in THREADS})
    bounded = ["nice", "-n", "10", "prlimit", f"--as={memory_limit}",
               f"--cpu={max(1, math.ceil(seconds))}", "--", *map(str, command)]
    peak, started = 0, time.monotonic()
    with tempfile.TemporaryFile(mode="w+b") as log:
        child = subprocess.Popen(bounded, cwd=ROOT, env=environment,
                                 stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while child.poll() is None:
                peak = max(peak, _rss(child.pid))
                if peak > memory_limit:
                    raise MemoryError("factorial worker exceeded RSS limit")
                if time.monotonic() - started > seconds:
                    raise TimeoutError("factorial worker exceeded wall-time limit")
                time.sleep(0.025)
            elapsed = time.monotonic() - started
            if elapsed > seconds:
                raise TimeoutError("factorial worker exceeded wall-time limit")
            if child.returncode != 0:
                log.seek(max(0, log.seek(0, os.SEEK_END) - 8192))
                detail = log.read().decode("utf-8", errors="replace")
                raise RuntimeError(f"factorial worker exited {child.returncode}: {detail}")
            return elapsed, peak
        finally:
            if child.poll() is None:
                try:
                    os.killpg(child.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    child.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()


def _machine_ready():
    rows = Path("/proc/meminfo").read_text().splitlines()
    available = next(int(row.split()[1]) * 1024 for row in rows if row.startswith("MemAvailable:"))
    if available < 3 * 1024 ** 3:
        raise MemoryError("less than 3 GiB available; keep desktop responsive and defer the run")
    return available


def _exclusive(path, payload):
    """Publish complete JSON without replacing an existing artifact."""
    encoded = json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    try:
        with os.fdopen(descriptor, "w") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def _output_path(config):
    candidate = ROOT / config["output_json"]
    # Inspect every existing path component before resolving symlinks.
    if any(part.is_symlink() for part in (candidate, *candidate.parents)):
        raise ValueError("factorial output contains a symlink")
    path = candidate.resolve()
    if not path.is_relative_to(ROOT / "outputs") or path.exists():
        raise FileExistsError("factorial output must be absent and inside outputs")
    if subprocess.run(["git", "check-ignore", "-q", str(path)], cwd=ROOT).returncode:
        raise ValueError("factorial output must be ignored")
    return path


def _benchmark(config):
    from dataclasses import replace
    from datetime import datetime, timedelta, timezone
    import numpy as np
    from autorole.data.epa_aqs_pm25_development import EPAAQSFieldTrace
    from autorole.data.epa_aqs_pm25_event_profile import LabelData
    from autorole.data import epa_aqs_pm25_tplus2_task_loss_factorial as evaluator
    from autorole.data import epa_aqs_pm25_tplus2_task_loss_factorial_model as model

    count, nodes = 8760, 11
    rng = np.random.default_rng(2026092202)
    values = rng.exponential(0.45, (count, nodes))
    valid = rng.random(values.shape) > 0.02
    event = ((values >= 1) & valid).sum(axis=1) >= 2
    label_arrays = (values, valid, np.ones(count, bool), event,
                    ((values >= 1) & valid).sum(axis=1))
    for item in label_arrays:
        item.setflags(write=False)
    label = LabelData(*label_arrays)
    observed = np.ones_like(valid)
    qualifiers = np.full(values.shape, "", dtype="<U1")
    coordinates = np.column_stack((np.arange(nodes) * 0.01, np.arange(nodes) * 0.02))
    for item in (observed, qualifiers, coordinates):
        item.setflags(write=False)
    start = datetime(2021, 1, 1, tzinfo=timezone.utc)
    trace = EPAAQSFieldTrace("philadelphia", 2021,
        tuple(start + timedelta(hours=h) for h in range(count)),
        tuple(f"synthetic-{n}" for n in range(nodes)), coordinates, values, observed,
        qualifiers, {"source_free": True})
    plan = model.fit_factorial_plan(trace, label, (0, 1), 0)
    prepared = {}
    for spec in config["source"]["fields"]:
        year = spec["evaluation_year"]
        evaluation = replace(trace, deployment=spec["evaluation_deployment"], year=year,
            timestamps_gmt=tuple(t.replace(year=year) for t in trace.timestamps_gmt))
        prepared[spec["id"]] = (evaluation, label, plan)
    # Same matrix code as production, labeled as synthetic and never admissible.
    result = evaluator.evaluate_prepared_fields(prepared, config, require_annual=False)
    return {"source_free": True, "synthetic_hours": count, "nodes": nodes,
            "fit_plans": 1, "pair_count": len(plan["pairs"]),
            "checks": result["checks"], "decision": result["decision"],
            "experiment_executed": False}


def _worker(mode, data_root, result_path):
    # The process was started through prlimit, with numerical threads already fixed.
    seconds, memory = ((BENCHMARK_SECONDS, BENCHMARK_BYTES) if mode == "benchmark"
                       else (ACTUAL_SECONDS, ACTUAL_BYTES))
    resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
    resource.setrlimit(resource.RLIMIT_CPU, (seconds, seconds))
    signal.alarm(seconds)
    if any(os.environ.get(name) != "1" for name in THREADS):
        raise RuntimeError("factorial child requires one numerical thread")
    from autorole.data import epa_aqs_pm25_tplus2_task_loss_factorial as evaluator
    config = evaluator.load_factorial_config()
    if mode == "benchmark":
        result = _benchmark(config)
    else:
        from autorole.data.epa_aqs_pm25_development import load_boundary, load_development_fields
        parents = evaluator.load_parents(config)
        available = load_development_fields(load_boundary(), root=data_root)
        required = {(row[f"{kind}_deployment"], row[f"{kind}_year"])
                    for row in config["source"]["fields"] for kind in ("fit", "evaluation")}
        prepared = evaluator.prepare_fields({key: available[key] for key in required},
                                              config, parents["acquisition_result"])
        result = evaluator.evaluate_prepared_fields(prepared, config)
    result["worker_peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    _exclusive(Path(result_path), result)


def _bounded_worker(mode, data_root, seconds, memory_limit):
    with tempfile.TemporaryDirectory(prefix="autorole-task-loss-") as temporary:
        result_path = Path(temporary) / "result.json"
        elapsed, peak = _run([sys.executable, str(Path(__file__).resolve()),
            "--worker", mode, "--data-root", str(data_root), "--worker-result", str(result_path)],
            seconds, memory_limit)
        result = json.loads(result_path.read_text())
        peak = max(peak, int(result.pop("worker_peak_rss_bytes")))
        if peak > memory_limit:
            raise MemoryError("factorial worker peak RSS exceeded the bound")
        return result, {"wall_time_seconds": elapsed, "peak_rss_bytes": peak,
                        "address_space_cap_bytes": memory_limit, "numerical_threads": 1}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--actual", action="store_true")
    mode.add_argument("--benchmark", action="store_true")
    parser.add_argument("--data-root", default="/home/dodo/projects/datasets/epa_aqs_pm25")
    parser.add_argument("--worker", choices=("benchmark", "actual"), help=argparse.SUPPRESS)
    parser.add_argument("--worker-result", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker:
        if not args.worker_result:
            parser.error("worker result path missing")
        _worker(args.worker, args.data_root, args.worker_result)
        return 0
    # Only the controller imports configuration before starting bounded children.
    for name in THREADS:
        os.environ[name] = "1"
    from autorole.data import epa_aqs_pm25_tplus2_task_loss_factorial as evaluator
    config = evaluator.load_factorial_config()
    if not args.actual and not args.benchmark:
        print(json.dumps({"ready": True, "opens_source": False, "opens_parent_results": False,
            "writes_output": False, "rows": 160, "comparisons": 256, "mechanism_checks": 24,
            "benchmark_seconds": BENCHMARK_SECONDS, "benchmark_bytes": BENCHMARK_BYTES,
            "actual_seconds": ACTUAL_SECONDS, "actual_bytes": ACTUAL_BYTES}))
        return 0
    launch = _state()
    if launch["tracked_diff"]:
        raise RuntimeError("commit tracked implementation changes before a timed run")
    output = _output_path(config) if args.actual else None
    _machine_ready()
    benchmark, benchmark_cost = _bounded_worker("benchmark", args.data_root, BENCHMARK_SECONDS, BENCHMARK_BYTES)
    if args.benchmark:
        if _state() != launch:
            raise RuntimeError("repository changed during factorial benchmark")
        print(json.dumps({**benchmark, "resources": benchmark_cost, "commit": launch["commit"]}, sort_keys=True))
        return 0
    _machine_ready()
    result, cost = _bounded_worker("actual", args.data_root, ACTUAL_SECONDS, ACTUAL_BYTES)
    if _state() != launch:
        raise RuntimeError("repository changed during factorial run")
    # Recheck frozen parent identities after computation, before publishing.
    evaluator.load_parents(config)
    result["provenance"] = {**cost, "commit": launch["commit"], "tracked_worktree_clean": True,
                            "launch_status": launch["status"], "source_free_benchmark": benchmark_cost}
    if _output_path(config) != output:
        raise ValueError("factorial output path changed during execution")
    _exclusive(output, result)
    print(json.dumps({"output": str(output), "decision": result["decision"],
                       "selected_candidate": result["selected_candidate"], "resources": cost}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
