from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/hardware/run_message_aware_shape_occupancy.py"


def _module():
    spec = importlib.util.spec_from_file_location("runtime_shape_runner", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_shape_occupancy_dry_run_freezes_matrix_without_hardware(capsys):
    module = _module()

    assert module.main(["--dry-run"]) == 0
    payload = json.loads(capsys.readouterr().out)

    assert [row["label"] for row in payload["shapes"]] == [
        "shape_small",
        "shape_current",
        "shape_wide",
    ]
    assert payload["occupancies"] == [1, 2, 4, 6]
    assert payload["batches"] == [1, 2]
    assert payload["matrix_cells"] == 24
    assert payload["scored_steps_per_cell"] == 2048
    assert payload["writes_output"] is False
    assert payload["hardware"] is False
    assert payload["training"] is False


def test_shape_occupancy_capture_order_has_every_cell_once():
    module = _module()
    expected = {
        (shape.label, occupancy, batch)
        for shape in module.SHAPES
        for occupancy in module.OCCUPANCIES
        for batch in module.BATCHES
    }

    assert len(module.CAPTURE_ORDER) == 24
    assert set(module.CAPTURE_ORDER) == expected


def test_shape_occupancy_build_cell_changes_only_declared_batch_and_occupancy(
    tmp_path: Path,
):
    module = _module()
    shape = module.materialize_runtime_shapes(tmp_path / "generated")[0]
    common = dict(
        python_executable=sys.executable,
        profile_app=module.PROFILE_APP,
        cmsis_conf=module.CMSIS_CONF,
        build_root=tmp_path / "build",
        artifact_label=shape.spec.label,
        generated_dir=shape.generated_dir,
        arm_name="cmsis_batch2",
        cmsis=True,
        direct=False,
        message_batch=2,
        neighbors=4,
    )

    command = module.runtime_build_command(**common)

    assert "-DAUTOROLE_PROFILE_NEIGHBORS=4" in command
    assert "-DAUTOROLE_CMSIS_MESSAGE_BATCH=2" in command
    assert "-DAUTOROLE_USE_CMSIS_NN=1" in command
    assert "-DAUTOROLE_USE_DIRECT_DSP=0" in command
