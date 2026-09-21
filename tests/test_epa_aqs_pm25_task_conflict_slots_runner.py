import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "scripts/data/run_epa_aqs_pm25_task_conflict_slots.py"


def _runner_module():
    spec = importlib.util.spec_from_file_location("task_conflict_slots_runner", RUNNER)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class _Queue:
    def __init__(self, message):
        self.message = message
        self.closed = False
        self.joined = False
        self.timeouts = []

    def get(self, *, timeout):
        self.timeouts.append(timeout)
        return self.message

    def close(self):
        self.closed = True

    def join_thread(self):
        self.joined = True


class _Process:
    def __init__(self, *, target, args, alive):
        self.target = target
        self.args = args
        self.alive = alive
        self.exitcode = 0
        self.started = False
        self.terminated = False
        self.joins = []

    def start(self):
        self.started = True

    def join(self, timeout=None):
        self.joins.append(timeout)

    def is_alive(self):
        return self.alive

    def terminate(self):
        self.terminated = True
        self.alive = False


class _Context:
    def __init__(self, *, message, alive):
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


def test_deadline_terminates_and_joins_child_without_publication():
    runner = _runner_module()
    context = _Context(message=("success", {"decision": "unused"}), alive=True)

    with pytest.raises(TimeoutError, match="exceeded its wall-time bound"):
        runner._run_task_conflict_slots_with_deadline(
            config_path=ROOT / "config.yaml",
            data_root=ROOT / "native-data",
            maximum_seconds=1.0,
            context=context,
            clock=_clock([0.0, 0.1, 0.2, 1.1]),
        )

    assert context.process.started
    assert context.process.terminated
    assert context.process.joins == [0.8, None]
    assert context.queue.closed and context.queue.joined


def test_deadline_helper_returns_only_successful_child_result():
    runner = _runner_module()
    payload = {"decision": "PASS", "selected_mechanism": "fit_task_conflict"}
    context = _Context(message=("success", payload), alive=False)

    result, elapsed = runner._run_task_conflict_slots_with_deadline(
        config_path=ROOT / "config.yaml",
        data_root=ROOT / "native-data",
        maximum_seconds=1.0,
        context=context,
        clock=_clock([0.0, 0.1, 0.2, 0.3]),
    )

    assert result == payload and elapsed == 0.3
    assert context.process.target is runner._task_conflict_slots_child
    assert context.process.args[1:] == (str(ROOT / "config.yaml"), str(ROOT / "native-data"))
    assert len(context.process.args) == 3  # The child receives no output path.
    assert not context.process.terminated
    assert context.queue.closed and context.queue.joined


def test_timeout_prevents_main_from_publishing(monkeypatch, tmp_path):
    runner = _runner_module()
    import autorole.data.epa_aqs_pm25_task_conflict_slots_experiment as experiment

    config_path = tmp_path / "configs/tasks/epa_aqs_pm25_task_conflict_slots.yaml"
    config_path.parent.mkdir(parents=True)
    config_path.write_text("canonical fixture\n", encoding="utf-8")
    parent = tmp_path / "outputs/parent.json"
    parent.parent.mkdir(parents=True)
    parent.write_text("parent fixture", encoding="utf-8")
    config = {
        "cost": {
            "parent_observed_wall_seconds": 1.0,
            "conservative_projection_multiplier": 1.0,
            "maximum_pilot_seconds": 2.0,
        },
        "matrix": {"mechanisms": ["candidate"], "expected_rows": 1},
        "output_json": "outputs/result.json",
    }
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(experiment, "DEFAULT_CONFIG", config_path)
    monkeypatch.setattr(experiment, "PARENT_RESULT", parent)
    monkeypatch.setattr(experiment, "load_task_conflict_slots_config", lambda path: config)
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.setenv(name, "1")
    monkeypatch.setattr(runner, "_repository_state", lambda: ("commit", (), ()))
    monkeypatch.setattr(
        runner.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(returncode=0)
    )
    monkeypatch.setattr(
        runner,
        "_run_task_conflict_slots_with_deadline",
        lambda **kwargs: (_ for _ in ()).throw(TimeoutError("deadline")),
    )
    monkeypatch.setattr(
        runner,
        "_exclusive_json",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("must not publish")),
    )

    with pytest.raises(TimeoutError, match="deadline"):
        runner.main(["--actual", "--data-root", str(tmp_path / "absent-native-data")])
