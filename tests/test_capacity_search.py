import argparse
from pathlib import Path
import runpy
from types import SimpleNamespace

import pytest

from autorole.hardware.capacity_estimates import _cmsis_rhs_traversals
from autorole.models.cell import AutoRoleCell


MODULE = runpy.run_path("scripts/hardware/search_capacity.py", run_name="capacity_search_test")


def test_capacity_depth_contract_rejects_unexportable_values():
    with pytest.raises(argparse.ArgumentTypeError, match="state depth must be 2, 3, or 4"):
        MODULE["parse_shape"]("h=16,se=16,me=16,m=8,d=5")


def test_capacity_candidate_and_stack_are_explicit():
    cfg = {
        "model": {
            "sensor_dim": 3,
            "hidden_dim": 16,
            "message_dim": 8,
            "task_dim": 2,
            "meta_dim": 4,
            "sensor_embed_dim": 16,
            "msg_embed_dim": 16,
            "role_count": 5,
        },
        "hardware": {"max_mailbox_neighbors": 6},
    }
    candidate = MODULE["candidate_config"](cfg, 96)
    assert candidate["model"]["hidden_dim"] == 96
    assert candidate["model"]["sensor_embed_dim"] == 96
    assert candidate["model"]["msg_embed_dim"] == 96
    assert cfg["model"]["hidden_dim"] == 16
    assert MODULE["inference_stack_bytes"](16) == 1536
    assert MODULE["inference_stack_bytes"](96) == 1536
    assert MODULE["inference_stack_bytes"](128) == 1536


def test_multiaxis_shape_count_and_selection_are_deterministic():
    cfg = {
        "seed": 0,
        "roles": {"mode": "continuous"},
        "model": {
            "sensor_dim": 3,
            "hidden_dim": 16,
            "message_dim": 8,
            "task_dim": 2,
            "meta_dim": 4,
            "sensor_embed_dim": 16,
            "msg_embed_dim": 16,
            "role_count": 5,
            "role_latent_dim": 5,
        },
    }
    shape = MODULE["parse_shape"]("h=96,se=32,me=64,m=12,d=3")
    shaped = MODULE["candidate_config_shape"](cfg, shape)
    assert shaped["model"]["state_depth"] == 3
    assert MODULE["exact_parameter_count"](shaped) == sum(
        parameter.numel() for parameter in AutoRoleCell(shaped).parameters()
    )
    first = MODULE["generate_multiaxis_shapes"](cfg, 8, 100_000, 17)
    second = MODULE["generate_multiaxis_shapes"](cfg, 8, 100_000, 17)
    assert first == second
    assert any(item.hidden_dim != item.sensor_embed_dim for item in first)
    assert {item.state_depth for item in first}.issubset({2, 3, 4})
    assert MODULE["inference_stack_bytes_for_shape"](shape) >= 1536


def test_capacity_build_uses_generated_weights_and_matching_dimensions():
    cfg = MODULE["candidate_config"](
        {
            "model": {
                "sensor_dim": 3,
                "hidden_dim": 16,
                "message_dim": 8,
                "task_dim": 2,
                "meta_dim": 4,
                "sensor_embed_dim": 16,
                "msg_embed_dim": 16,
                "role_count": 5,
            },
            "hardware": {"max_mailbox_neighbors": 6},
        },
        64,
    )
    command = MODULE["west_build_command"](
        cfg,
        Path("/tmp/generated"),
        Path("/tmp/build"),
        Path("/tmp/zephyr"),
        1024,
        inference_stride=4,
    )
    assert "-DAUTOROLE_GENERATED_DIR=/tmp/generated" in command
    assert "-DAUTOROLE_HIDDEN_DIM=64" in command
    assert "-DAUTOROLE_SENSOR_EMBED_DIM=64" in command
    assert "-DAUTOROLE_MSG_EMBED_DIM=64" in command
    assert "-DAUTOROLE_USE_CMSIS_NN=0" in command
    assert "-DAUTOROLE_CMSIS_OUTPUT_TILE=64" in command
    assert "-DAUTOROLE_CMSIS_MESSAGE_BATCH=1" in command
    assert "-DAUTOROLE_USE_DIRECT_DSP=0" in command
    assert "-DAUTOROLE_STATE_DEPTH=2" in command
    assert "-DAUTOROLE_INFERENCE_STRIDE=4" in command

    cmsis_command = MODULE["west_build_command"](
        cfg,
        Path("/tmp/generated"),
        Path("/tmp/build-cmsis"),
        Path("/tmp/zephyr"),
        1024,
        True,
        cmsis_message_batch=2,
    )
    assert "-DAUTOROLE_USE_CMSIS_NN=1" in cmsis_command
    assert "-DAUTOROLE_CMSIS_MESSAGE_BATCH=2" in cmsis_command
    assert any(item.startswith("-DEXTRA_CONF_FILE=") for item in cmsis_command)


def test_capacity_dry_run_persists_report(tmp_path):
    output = tmp_path / "reports" / "capacity.json"
    args = SimpleNamespace(
        config=Path("configs/default.yaml"),
        widths=(16,),
        work_dir=tmp_path / "work",
        output=output,
        timeout=1.0,
        stop_on_failure=True,
        dry_run=True,
        cmsis_nn=False,
        cmsis_output_tile=16,
        cmsis_message_batch=1,
        direct_dsp=False,
        inference_strides=(1, 4),
        base_period_ms=20,
    )
    report = MODULE["run_search"](args)
    assert len(report["candidates"]) == 2
    assert report["candidates"][0]["build_passed"] is None
    assert report["candidates"][1]["schedule"]["inference_stride"] == 4
    assert report["candidates"][0]["estimates"]["macs_per_inference"] > 0
    assert report["candidates"][0]["estimates"]["tensor_scratch_bytes"] > 0
    assert report["candidates"][0]["estimates"]["activation_workspace_bytes_estimate"] == 180
    assert output.is_file()
    assert '"width": 16' in output.read_text(encoding="utf-8")


def test_capacity_cmsis_batch_two_accounts_all_row_scratch(tmp_path):
    args = SimpleNamespace(
        config=Path("configs/default.yaml"),
        widths=(16,),
        work_dir=tmp_path / "work",
        output=tmp_path / "batch-two.json",
        timeout=1.0,
        stop_on_failure=True,
        dry_run=True,
        cmsis_nn=True,
        cmsis_output_tile=16,
        cmsis_message_batch=2,
        direct_dsp=False,
        inference_strides=(1,),
        communication_rounds=(1,),
        base_period_ms=20,
    )

    candidate = MODULE["run_search"](args)["candidates"][0]

    assert candidate["estimates"]["activation_workspace_bytes_estimate"] == 212
    assert candidate["estimates"]["cmsis_accumulator_scratch_bytes"] == 128
    assert candidate["estimates"]["inference_scratch_bytes_estimate"] == 340
    assert candidate["estimates"]["message_batches_full_mailbox"] == 3
    assert candidate["estimates"]["message_encoder_calls_full_mailbox"] == 6
    assert candidate["estimates"]["message_rhs_traversals_full_mailbox"] == 3
    assert (
        candidate["estimates"]["weight_bytes_traversed_full_mailbox_proxy"]
        < candidate["estimates"]["macs_per_inference"]
    )
    assert "-DAUTOROLE_CMSIS_MESSAGE_BATCH=2" in candidate["command"]
    assert "/cmsis_nn_mb2/" in candidate["build_dir"]


def test_cmsis_rhs_traversal_proxy_models_two_row_kernel_and_odd_chunks():
    assert _cmsis_rhs_traversals(6, 1) == 6
    assert _cmsis_rhs_traversals(6, 2) == 3
    assert _cmsis_rhs_traversals(6, 3) == 4
    assert _cmsis_rhs_traversals(6, 4) == 3
    assert _cmsis_rhs_traversals(6, 6) == 3
