import hashlib
import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "scripts/data/run_epa_aqs_pm25_exact_conflict_slots.py"
EXPERIMENT = "autorole.data.epa_aqs_pm25_exact_conflict_slots_experiment"


def _runner_module():
    spec = importlib.util.spec_from_file_location("exact_conflict_slots_runner", RUNNER)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class _Queue:
    def __init__(self, message):
        self.message = message
        self.closed = False
        self.joined = False

    def get(self, *, timeout):
        return self.message

    def close(self):
        self.closed = True

    def join_thread(self):
        self.joined = True


class _Process:
    def __init__(self, *, target, args, alive=False):
        self.target = target
        self.args = args
        self.alive = alive
        self.exitcode = 0
        self.terminated = False
        self.joins = []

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
    def __init__(self, message, *, alive=False):
        self.queue = _Queue(message)
        self.alive = alive
        self.process = None

    def Queue(self):
        return self.queue

    def Process(self, *, target, args):
        self.process = _Process(target=target, args=args, alive=self.alive)
        return self.process


def _clock(values):
    iterator = iter(values)
    return lambda: next(iterator)


def _install_planned_experiment(monkeypatch, runner, tmp_path, *, retained_output):
    config_path = tmp_path / "configs/tasks/epa_aqs_pm25_exact_conflict_slots.yaml"
    config_path.parent.mkdir(parents=True)
    config_path.write_text("fake canonical config\n", encoding="utf-8")
    parent = tmp_path / "outputs/parent.json"
    parent.parent.mkdir(parents=True)
    parent.write_text("parent", encoding="utf-8")
    output = tmp_path / "outputs/exact.json"
    if retained_output:
        output.write_bytes(b"retained exact result")
    config = {
        "cost": {
            "parent_observed_wall_seconds": 1.0,
            "conservative_projection_multiplier": 1.0,
            "maximum_pilot_seconds": 2.0,
        },
        "matrix": {"mechanisms": ["exact"], "expected_rows": 1},
        "output_json": "outputs/exact.json",
    }
    fake = ModuleType(EXPERIMENT)
    fake.DEFAULT_CONFIG = config_path
    fake.PARENT_RESULT = parent
    fake.load_exact_conflict_slots_config = lambda path: config
    fake.run_exact_conflict_slots_experiment = lambda **kwargs: {
        "config_sha256": "config", "parent_artifact_sha256": "parent",
        "decision": "unused", "selected_mechanism": None,
    }
    monkeypatch.setitem(sys.modules, EXPERIMENT, fake)
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "_repository_state", lambda: ("commit", (), ()))
    monkeypatch.setattr(
        runner.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(returncode=0)
    )
    return output


def test_deadline_terminates_and_joins_timed_out_child():
    runner = _runner_module()
    context = _Context(("success", {"unused": True}), alive=True)

    with pytest.raises(TimeoutError, match="exceeded its wall-time bound"):
        runner._run_exact_conflict_slots_with_deadline(
            config_path=ROOT / "config.yaml", data_root=ROOT / "native-data",
            maximum_seconds=1.0, context=context,
            clock=_clock([0.0, 0.1, 0.2, 1.1]),
        )

    assert context.process.terminated and context.process.joins == [0.8, None]
    assert context.queue.closed and context.queue.joined


def test_child_error_is_returned_without_publication():
    runner = _runner_module()
    context = _Context(("error", "ValueError", "bad pilot", "child traceback"))

    with pytest.raises(RuntimeError, match="ValueError: bad pilot"):
        runner._run_exact_conflict_slots_with_deadline(
            config_path=ROOT / "config.yaml", data_root=ROOT / "native-data",
            maximum_seconds=1.0, context=context,
            clock=_clock([0.0, 0.1, 0.2, 0.3]),
        )

    assert context.process.args[1:] == (str(ROOT / "config.yaml"), str(ROOT / "native-data"))
    assert len(context.process.args) == 3
    assert context.queue.closed and context.queue.joined


def test_dry_run_does_not_modify_retained_output(tmp_path, monkeypatch, capsys):
    runner = _runner_module()
    output = _install_planned_experiment(monkeypatch, runner, tmp_path, retained_output=True)
    before = hashlib.sha256(output.read_bytes()).hexdigest()

    assert runner.main([]) == 0

    assert '"actual": false' in capsys.readouterr().out
    assert hashlib.sha256(output.read_bytes()).hexdigest() == before


def test_actual_child_error_cannot_publish(tmp_path, monkeypatch):
    runner = _runner_module()
    _install_planned_experiment(monkeypatch, runner, tmp_path, retained_output=False)
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.setenv(name, "1")
    monkeypatch.setattr(
        runner,
        "_run_exact_conflict_slots_with_deadline",
        lambda **kwargs: (_ for _ in ()).throw(RuntimeError("child failed")),
    )
    monkeypatch.setattr(
        runner,
        "_exclusive_json",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("must not publish")),
    )

    with pytest.raises(RuntimeError, match="child failed"):
        runner.main(["--actual", "--data-root", str(tmp_path / "absent-native-data")])


def test_actual_rejects_dangling_output_symlink(tmp_path, monkeypatch):
    runner = _runner_module()
    output = _install_planned_experiment(
        monkeypatch, runner, tmp_path, retained_output=False
    )
    output.symlink_to(output.with_name("other-ignored-result.json"))
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.setenv(name, "1")

    with pytest.raises(FileExistsError, match="must not be a symlink"):
        runner.main(["--actual", "--data-root", str(tmp_path / "absent-native-data")])
