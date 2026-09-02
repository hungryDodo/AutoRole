from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/hardware/run_message_aware_runtime_pilot.py"


def _module():
    spec = importlib.util.spec_from_file_location("runtime_pilot_runner", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_runtime_pilot_dry_run_is_bounded_and_never_touches_hardware(capsys):
    module = _module()

    assert module.main(["--dry-run"]) == 0
    payload = json.loads(capsys.readouterr().out)

    assert payload["artifacts"] == ["current_q7", "trajectory_q7"]
    assert payload["arms"] == [
        "scalar",
        "direct",
        "cmsis_batch1",
        "cmsis_batch2",
    ]
    assert payload["flash_boots"] == 12
    assert payload["scored_steps_per_boot"] == 2048
    assert payload["writes_output"] is False
    assert payload["hardware"] is False
    assert payload["training"] is False


def test_runtime_pilot_build_matrix_enables_cmsis_support_only_when_needed(tmp_path):
    module = _module()
    artifact = module.ARTIFACTS[0]
    commands = {
        arm.name: module._build_command(tmp_path, artifact, arm)
        for arm in module.ARMS
    }

    assert not any("EXTRA_CONF_FILE" in item for item in commands["scalar"])
    for arm in ("direct", "cmsis_batch1", "cmsis_batch2"):
        assert any("EXTRA_CONF_FILE" in item for item in commands[arm])
    assert "-DAUTOROLE_CMSIS_MESSAGE_BATCH=1" in commands["cmsis_batch1"]
    assert "-DAUTOROLE_CMSIS_MESSAGE_BATCH=2" in commands["cmsis_batch2"]


def test_runtime_pilot_flash_is_bound_to_the_configured_node2_probe(tmp_path):
    module = _module()

    command = module._flash_command(tmp_path, Path("/opt/zephyr"))

    assert command[-2:] == ["--dev-id", "001050247589"]
    assert command[command.index("--build-dir") + 1] == str(tmp_path)


def test_runtime_pilot_keeps_virtualenv_tools_on_the_build_path(monkeypatch):
    module = _module()
    monkeypatch.setattr(module.sys, "executable", "/opt/autorole-venv/bin/python")

    environment = module._environment(Path("/opt/zephyr"))

    assert environment["PATH"].split(module.os.pathsep)[0] == "/opt/autorole-venv/bin"
    assert environment["ZEPHYR_BASE"] == "/opt/zephyr"
