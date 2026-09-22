"""Resource guards are exercised with tiny owned children, never EPA sources."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/data/run_epa_aqs_pm25_task_loss_factorial.py"
spec = importlib.util.spec_from_file_location("task_loss_runner", SCRIPT)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def test_no_argument_cli_is_read_only_and_never_opens_sources(tmp_path):
    result = subprocess.run([sys.executable, str(SCRIPT), "--data-root", str(tmp_path / "missing")],
                            capture_output=True, text=True, timeout=5)
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["ready"]
    assert payload["rows"] == 160 and payload["comparisons"] == 256
    assert not payload["opens_source"] and not payload["opens_parent_results"]
    assert not payload["writes_output"]
    assert not tuple(tmp_path.iterdir())


def test_bounded_child_receives_one_thread_and_kernel_cap(tmp_path):
    output = tmp_path / "child.json"
    code = ("import json,os,resource,pathlib; pathlib.Path(" + repr(str(output)) + ").write_text("
            "json.dumps({'threads':[os.environ[k] for k in " + repr(runner.THREADS) + "],"
            "'limits':resource.getrlimit(resource.RLIMIT_AS),'nice':os.nice(0)}))")
    elapsed, peak = runner._run([sys.executable, "-c", code], 3, 96 * 1024 ** 2)
    data = json.loads(output.read_text())
    assert data["threads"] == ["1"] * len(runner.THREADS)
    assert data["limits"] == [96 * 1024 ** 2] * 2
    assert data["nice"] >= 10
    assert 0 < elapsed < 3 and peak < 96 * 1024 ** 2


def test_wall_timeout_terminates_the_owned_child(tmp_path):
    pidfile = tmp_path / "pid"
    code = "import os,pathlib,time; pathlib.Path(" + repr(str(pidfile)) + ").write_text(str(os.getpid())); time.sleep(10)"
    with pytest.raises(TimeoutError, match="wall-time"):
        runner._run([sys.executable, "-c", code], 0.2, 96 * 1024 ** 2)
    pid = int(pidfile.read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


def test_excessive_allocation_fails_inside_the_kernel_cap():
    with pytest.raises(RuntimeError, match="MemoryError"):
        runner._run([sys.executable, "-c", "x=bytearray(128*1024*1024)"], 3, 64 * 1024 ** 2)


def test_live_rss_watchdog_also_terminates(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "_rss", lambda pid: 128 * 1024 ** 2)
    with pytest.raises(MemoryError, match="RSS"):
        runner._run([sys.executable, "-c", "import time; time.sleep(5)"], 3, 96 * 1024 ** 2)


def test_exclusive_output_preserves_existing_and_rejects_nonfinite(tmp_path):
    path = tmp_path / "artifact.json"
    runner._exclusive(path, {"valid": 1})
    with pytest.raises(FileExistsError):
        runner._exclusive(path, {"valid": 2})
    assert json.loads(path.read_text()) == {"valid": 1}
    absent = tmp_path / "nan.json"
    with pytest.raises(ValueError):
        runner._exclusive(absent, {"bad": float("nan")})
    assert not absent.exists()


def test_output_symlink_and_path_escape_rejected(tmp_path):
    existing = tmp_path / "source"
    existing.write_text("human data")
    link = tmp_path / "link"
    link.symlink_to(existing)
    with pytest.raises(ValueError, match="symlink"):
        runner._output_path({"output_json": str(link)})
    with pytest.raises(FileExistsError):
        runner._output_path({"output_json": "../escape.json"})
    assert existing.read_text() == "human data"


def test_actual_existing_output_refused_before_any_worker(monkeypatch):
    monkeypatch.setattr(runner, "_state", lambda: {"commit": "x", "tracked_diff": "", "status": ""})
    def refuse(config):
        raise FileExistsError("already exists")
    monkeypatch.setattr(runner, "_output_path", refuse)
    monkeypatch.setattr(runner, "_bounded_worker", lambda *args: pytest.fail("worker must not start"))
    with pytest.raises(FileExistsError):
        runner.main(["--actual"])


def test_dirty_tracked_implementation_refused_before_benchmark(monkeypatch):
    monkeypatch.setattr(runner, "_state", lambda: {"tracked_diff": "modified source"})
    monkeypatch.setattr(runner, "_bounded_worker", lambda *args: pytest.fail("worker must not start"))
    with pytest.raises(RuntimeError, match="tracked"):
        runner.main(["--benchmark"])
