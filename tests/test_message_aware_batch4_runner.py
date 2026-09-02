from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/hardware/run_message_aware_batch4_frontier.py"


def _module():
    spec = importlib.util.spec_from_file_location("runtime_batch4_runner", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_batch4_frontier_dry_run_is_bounded_and_nonwriting(capsys):
    module = _module()

    assert module.main(["--dry-run"]) == 0
    payload = json.loads(capsys.readouterr().out)

    assert payload["occupancies"] == [4, 6]
    assert payload["batches"] == [2, 4]
    assert payload["unique_builds"] == 12
    assert payload["flash_boots"] == 18
    assert payload["scored_steps_per_boot"] == 2048
    assert payload["writes_output"] is False
    assert payload["hardware"] is False
    assert payload["radio"] is False
    assert payload["ppk2"] is False
    assert payload["training"] is False


def test_batch4_frontier_capture_order_brackets_every_target_once():
    module = _module()
    grouped = {}
    for shape, occupancy, batch, replicate in module.CAPTURE_ORDER:
        grouped.setdefault((shape, occupancy), []).append((batch, replicate))

    assert len(grouped) == 6
    assert all(
        order == [(2, "a"), (4, "target"), (2, "b")]
        for order in grouped.values()
    )


def test_batch4_frontier_build_command_uses_only_declared_batch(tmp_path: Path):
    module = _module()
    shape = module.materialize_runtime_shapes(tmp_path / "generated")[0]

    command = module.runtime_build_command(
        python_executable=sys.executable,
        profile_app=module.PROFILE_APP,
        cmsis_conf=module.CMSIS_CONF,
        build_root=tmp_path / "build",
        artifact_label=shape.spec.label,
        generated_dir=shape.generated_dir,
        arm_name="cmsis_batch4",
        cmsis=True,
        direct=False,
        message_batch=4,
        neighbors=6,
    )

    assert "-DAUTOROLE_CMSIS_MESSAGE_BATCH=4" in command
    assert "-DAUTOROLE_PROFILE_NEIGHBORS=6" in command
    assert "-DAUTOROLE_USE_CMSIS_NN=1" in command
