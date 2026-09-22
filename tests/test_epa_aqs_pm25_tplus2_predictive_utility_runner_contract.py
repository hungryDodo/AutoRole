from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]
RUNNER_PATH = ROOT / "scripts/data/run_epa_aqs_pm25_tplus2_predictive_utility.py"


def _runner():
    spec = importlib.util.spec_from_file_location("epa_predictive_runner_contract", RUNNER_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class _Queue:
    def __init__(self, messages):
        self.messages = iter(messages)
        self.closed = self.joined = False

    def get(self, *, timeout):
        value = next(self.messages)
        if isinstance(value, BaseException):
            raise value
        return value

    def close(self):
        self.closed = True

    def join_thread(self):
        self.joined = True


class _Process:
    def __init__(self, alive=False):
        self.pid, self.alive, self.terminated, self.joins = 1234, alive, False, []

    def start(self):
        pass

    def join(self, timeout=None):
        self.joins.append(timeout)

    def is_alive(self):
        return self.alive

    def terminate(self):
        self.terminated = True
        self.alive = False


class _Context:
    def __init__(self, messages, alive=False):
        self.queue = _Queue(messages)
        self.process = None
        self.alive = alive

    def Queue(self):
        return self.queue

    def Process(self, *, target, args):
        self.process = _Process(self.alive)
        return self.process


def test_runner_dry_run_is_source_free_and_reports_frozen_shape():
    completed = subprocess.run(
        [sys.executable, str(RUNNER_PATH)], cwd=ROOT, check=True,
        capture_output=True, text=True,
    )
    result = json.loads(completed.stdout)
    assert result == {
        "ready": True, "actual": False, "opens_source": False,
        "opens_parent_results": False, "opens_held_2024_or_Detroit": False,
        "writes_output": False, "expected_rows": 80, "expected_comparisons": 96,
        "maximum_seconds": 180, "maximum_peak_rss_bytes": 2147483648,
    }


def test_runner_rejects_noncanonical_config_before_data_access(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("schema: bad\n", encoding="utf-8")
    completed = subprocess.run(
        [sys.executable, str(RUNNER_PATH), "--config", str(bad)],
        cwd=ROOT, capture_output=True, text=True,
    )
    assert completed.returncode != 0
    assert "accepts only canonical config" in completed.stderr


def test_run_child_timeout_terminates_and_closes(monkeypatch):
    runner = _runner()
    context = _Context([runner.queue.Empty(), runner.queue.Empty()], alive=True)
    monkeypatch.setattr(runner.multiprocessing, "get_context", lambda _: context)
    clock = iter((0.0, 0.2, 1.1))
    monkeypatch.setattr(runner.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(runner, "_rss", lambda _: 1)
    with pytest.raises(TimeoutError, match="wall-time"):
        runner._run(Path("config"), Path("data"), 1.0, 100)
    assert context.process.terminated and context.queue.closed and context.queue.joined


def test_run_child_rss_terminates_and_closes(monkeypatch):
    runner = _runner()
    context = _Context([("ok", {}, 1)], alive=True)
    monkeypatch.setattr(runner.multiprocessing, "get_context", lambda _: context)
    monkeypatch.setattr(runner.time, "monotonic", lambda: 0.0)
    monkeypatch.setattr(runner, "_rss", lambda _: 100)
    with pytest.raises(MemoryError, match="live peak-RSS"):
        runner._run(Path("config"), Path("data"), 1.0, 99)
    assert context.process.terminated and context.queue.closed and context.queue.joined


def test_run_child_propagates_child_error_without_publication(monkeypatch):
    runner = _runner()
    context = _Context([("error", "ValueError", "bad replay", "traceback", 4)])
    monkeypatch.setattr(runner.multiprocessing, "get_context", lambda _: context)
    monkeypatch.setattr(runner.time, "monotonic", lambda: 0.0)
    monkeypatch.setattr(runner, "_rss", lambda _: 1)
    with pytest.raises(RuntimeError, match="ValueError: bad replay"):
        runner._run(Path("config"), Path("data"), 1.0, 100)
    assert context.queue.closed and context.queue.joined


def test_run_child_detects_dead_child_without_message(monkeypatch):
    runner = _runner()
    context = _Context([runner.queue.Empty()], alive=False)
    monkeypatch.setattr(runner.multiprocessing, "get_context", lambda _: context)
    monkeypatch.setattr(runner.time, "monotonic", lambda: 0.0)
    monkeypatch.setattr(runner, "_rss", lambda _: 1)
    with pytest.raises(RuntimeError, match="without result"):
        runner._run(Path("config"), Path("data"), 1.0, 100)


def test_actual_launch_rejects_dirty_worktree_and_non_one_threads(monkeypatch, tmp_path):
    runner = _runner()
    config = tmp_path / "configs/tasks/epa_aqs_pm25_tplus2_predictive_utility_preflight.yaml"
    config.parent.mkdir(parents=True); config.write_text("canonical\n", encoding="utf-8")
    runner.ROOT = tmp_path
    runner.DEFAULT_CONFIG = config
    monkeypatch.setattr(runner, "load_predictive_utility_config", lambda _: {
        "output_json": "outputs/result.json", "boundaries": {"maximum_single_thread_wall_seconds": 180,
        "maximum_peak_rss_bytes": 100},
    })
    monkeypatch.setattr(runner, "_state", lambda: ("head", " M dirty"))
    with pytest.raises(RuntimeError, match="clean launch worktree"):
        runner.main(["--actual"])
    monkeypatch.setattr(runner, "_state", lambda: ("head", ""))
    monkeypatch.setenv("OMP_NUM_THREADS", "2"); monkeypatch.setenv("MKL_NUM_THREADS", "1"); monkeypatch.setenv("OPENBLAS_NUM_THREADS", "1")
    with pytest.raises(RuntimeError, match="one numerical thread"):
        runner.main(["--actual"])


@pytest.mark.parametrize("symlink", [False, True])
def test_actual_launch_rejects_existing_or_symlink_output(monkeypatch, tmp_path, symlink):
    runner = _runner()
    config = tmp_path / "configs/tasks/epa_aqs_pm25_tplus2_predictive_utility_preflight.yaml"
    config.parent.mkdir(parents=True); config.write_text("canonical\n", encoding="utf-8")
    output = tmp_path / "outputs/result.json"; output.parent.mkdir()
    if symlink:
        target = tmp_path / "target"; target.write_text("x", encoding="utf-8"); output.symlink_to(target)
    else:
        output.write_text("retained", encoding="utf-8")
    runner.ROOT = tmp_path; runner.DEFAULT_CONFIG = config
    monkeypatch.setattr(runner, "load_predictive_utility_config", lambda _: {"output_json": "outputs/result.json", "boundaries": {}})
    monkeypatch.setattr(runner, "_state", lambda: ("head", ""))
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.setenv(name, "1")
    monkeypatch.setattr(runner.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0))
    with pytest.raises(FileExistsError):
        runner.main(["--actual"])


def test_actual_launch_rejects_dangling_output_symlink(monkeypatch, tmp_path):
    runner = _runner()
    config = tmp_path / "configs/tasks/epa_aqs_pm25_tplus2_predictive_utility_preflight.yaml"
    config.parent.mkdir(parents=True); config.write_text("canonical\n", encoding="utf-8")
    output = tmp_path / "outputs/result.json"; output.parent.mkdir()
    output.symlink_to(tmp_path / "outputs/ignored-absent-target.json")
    runner.ROOT = tmp_path; runner.DEFAULT_CONFIG = config
    monkeypatch.setattr(runner, "load_predictive_utility_config", lambda _: {"output_json": "outputs/result.json", "boundaries": {}})
    monkeypatch.setattr(runner, "_state", lambda: ("head", ""))
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.setenv(name, "1")
    monkeypatch.setattr(runner.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0))
    with pytest.raises(FileExistsError):
        runner.main(["--actual"])


def test_actual_launch_rejects_mutation_before_exclusive_publication(monkeypatch, tmp_path):
    runner = _runner()
    config = tmp_path / "configs/tasks/epa_aqs_pm25_tplus2_predictive_utility_preflight.yaml"
    config.parent.mkdir(parents=True); config.write_text("canonical\n", encoding="utf-8")
    profile = tmp_path / "profile"; causal = tmp_path / "causal"
    profile.write_text("p", encoding="utf-8"); causal.write_text("c", encoding="utf-8")
    output = tmp_path / "outputs/result.json"
    runner.ROOT = tmp_path; runner.DEFAULT_CONFIG = config; runner.PROFILE = profile; runner.CAUSAL = causal
    monkeypatch.setattr(runner, "load_predictive_utility_config", lambda _: {"output_json": "outputs/result.json", "boundaries": {}})
    states = iter((("head", ""), ("head", " M changed")))
    monkeypatch.setattr(runner, "_state", lambda: next(states))
    monkeypatch.setattr(runner, "_run", lambda *a, **k: ({"decision": "x"}, 0.1, 1))
    monkeypatch.setattr(runner.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0))
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.setenv(name, "1")
    with pytest.raises(RuntimeError, match="changed during"):
        runner.main(["--actual"])
    assert not output.exists()


def test_exclusive_publication_never_overwrites_and_rejects_symlink(tmp_path):
    runner = _runner()
    path = tmp_path / "result.json"
    runner._exclusive(path, {"ok": True})
    assert json.loads(path.read_text()) == {"ok": True}
    with pytest.raises(FileExistsError):
        runner._exclusive(path, {"ok": False})
    target = tmp_path / "target"; target.write_text("safe", encoding="utf-8")
    link = tmp_path / "link"; link.symlink_to(target)
    with pytest.raises(FileExistsError):
        runner._exclusive(link, {"bad": True})
    assert target.read_text() == "safe"
