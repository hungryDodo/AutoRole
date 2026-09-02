from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/hardware/run_message_aware_schedule_rule.py"


def _module():
    spec = importlib.util.spec_from_file_location("runtime_schedule_runner", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_schedule_rule_dry_run_freezes_held_out_matrix(capsys):
    module = _module()

    assert module.main(["--dry-run"]) == 0
    payload = json.loads(capsys.readouterr().out)

    assert payload["artifact_labels"] == list(module.ARTIFACT_LABELS)
    assert payload["occupancies"] == [4, 6]
    assert payload["batches"] == [2, 4]
    assert payload["unique_builds"] == 20
    assert payload["flash_boots"] == 30
    assert payload["writes_output"] is False
    assert payload["hardware"] is False
    assert payload["training"] is False


def test_schedule_rule_capture_order_brackets_all_ten_cells():
    module = _module()

    assert len(module.CAPTURE_ORDER) == 30
    for label in module.ARTIFACT_LABELS:
        for occupancy in module.VALIDATION_OCCUPANCIES:
            assert tuple(
                row[2:] for row in module.CAPTURE_ORDER if row[:2] == (label, occupancy)
            ) == ((2, "a"), (4, "target"), (2, "b"))


def test_schedule_rule_materializes_three_initialized_and_two_trained_artifacts(
    tmp_path: Path,
):
    module = _module()

    artifacts = module.materialize_validation_artifacts(tmp_path)

    assert [artifact.spec.label for artifact in artifacts] == list(
        module.ARTIFACT_LABELS
    )
    assert [artifact.spec.task_trained for artifact in artifacts] == [
        False,
        False,
        False,
        True,
        True,
    ]
    assert [artifact.spec.message_operator for artifact in artifacts] == [
        "one_layer_relu_mean_sum",
        "one_layer_relu_mean_sum",
        "one_layer_relu_mean_sum",
        "two_layer_relu_mean_max",
        "two_layer_relu_mean_max",
    ]


def test_schedule_rule_build_binds_each_operator(tmp_path: Path):
    module = _module()
    artifacts = module.materialize_validation_artifacts(tmp_path)

    flags = []
    for artifact in (artifacts[0], artifacts[-1]):
        command = module.runtime_build_command(
            python_executable=sys.executable,
            profile_app=module.PROFILE_APP,
            cmsis_conf=module.CMSIS_CONF,
            build_root=tmp_path / "build",
            artifact_label=artifact.spec.label,
            generated_dir=artifact.generated_dir,
            arm_name="cmsis_batch4",
            cmsis=True,
            direct=False,
            message_batch=4,
            neighbors=6,
            message_operator=artifact.spec.message_operator,
        )
        flags.append(
            next(
                value
                for value in command
                if value.startswith(
                    "-DAUTOROLE_RUNTIME_PROFILE_ONE_LAYER_MAP_REDUCE="
                )
            )
        )

    assert flags == [
        "-DAUTOROLE_RUNTIME_PROFILE_ONE_LAYER_MAP_REDUCE=1",
        "-DAUTOROLE_RUNTIME_PROFILE_ONE_LAYER_MAP_REDUCE=0",
    ]
