from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/hardware/run_message_aware_operator_transfer.py"


def _module():
    spec = importlib.util.spec_from_file_location("runtime_operator_runner", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_operator_transfer_dry_run_freezes_matrix_without_hardware(capsys):
    module = _module()

    assert module.main(["--dry-run"]) == 0
    payload = json.loads(capsys.readouterr().out)

    assert payload["operator"] == "one_layer_relu_mean_sum"
    assert payload["occupancies"] == [1, 2, 4, 6]
    assert payload["batches"] == [1, 2]
    assert payload["matrix_cells"] == 24
    assert payload["writes_output"] is False
    assert payload["hardware"] is False
    assert payload["training"] is False


def test_operator_transfer_capture_order_has_every_cell_once():
    module = _module()
    expected = {
        (shape.label, occupancy, batch)
        for shape in module.SHAPES
        for occupancy in module.OCCUPANCIES
        for batch in module.BATCHES
    }

    assert len(module.CAPTURE_ORDER) == 24
    assert set(module.CAPTURE_ORDER) == expected


def test_operator_transfer_build_binds_profile_only_operator(tmp_path: Path):
    module = _module()
    shape = module.materialize_runtime_shapes(tmp_path / "generated")[0]

    command = module.runtime_build_command(
        python_executable=sys.executable,
        profile_app=module.PROFILE_APP,
        cmsis_conf=module.CMSIS_CONF,
        build_root=tmp_path / "build",
        artifact_label=shape.spec.label,
        generated_dir=shape.generated_dir,
        arm_name="one_layer_batch2",
        cmsis=True,
        direct=False,
        message_batch=2,
        neighbors=4,
        message_operator=module.MESSAGE_OPERATOR,
    )

    assert "-DAUTOROLE_PROFILE_NEIGHBORS=4" in command
    assert "-DAUTOROLE_CMSIS_MESSAGE_BATCH=2" in command
    assert "-DAUTOROLE_RUNTIME_PROFILE_ONE_LAYER_MAP_REDUCE=1" in command
    assert "-DAUTOROLE_USE_CMSIS_NN=1" in command
