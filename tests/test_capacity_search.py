import argparse
import json
from pathlib import Path
import runpy
from types import SimpleNamespace

import pytest
import torch

from autorole.hardware.capacity_estimates import _cmsis_rhs_traversals
from autorole.models.cell import AutoRoleCell
from autorole.train.checkpoints import config_fingerprint, sha256_file
from autorole.train.evaluation import EVALUATION_PROTOCOL
from autorole.utils.config import load_config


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
        node_id=4,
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
    assert "-DAUTOROLE_NODE_ID=4" in command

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
        node_id=4,
    )
    report = MODULE["run_search"](args)
    assert len(report["candidates"]) == 2
    assert report["model_io_contract"] == {
        "sensor_dim": 3,
        "sensor_mask_dim": 3,
        "hidden_state_dim": 16,
        "message_dim": 8,
        "task_dim": 2,
        "meta_dim": 4,
        "role_count": 5,
        "role_latent_dim": 5,
        "max_mailbox_neighbors": 6,
        "role_mode": "legacy_discrete",
        "mailbox_schema_version": 1,
        "mailbox_slot_order": "sender_id_ascending_compact_v1",
        "mailbox_link_mode": "firmware_constant_q7_127",
    }
    assert report["schema"] == "autorole.capacity-search"
    assert report["schema_version"] == 2
    assert report["artifact_identity_schema"] == "autorole.capacity-artifact-v2"
    assert report["artifact_file_schema"] == "autorole.capacity-files-v2"
    flash_layout = report["flash_layout_contract"]
    assert flash_layout["profile"] == "single_image_no_ota"
    assert flash_layout["linker_capacity_bytes"] == 1024 * 1024
    assert flash_layout["release_margin_bytes"] == 0
    assert flash_layout["release_budget_bytes"] == 1024 * 1024
    assert flash_layout["dual_slot_ota_eligible"] is False
    assert len(flash_layout["contract_sha256"]) == 64
    assert len(flash_layout["layout_manifest"]["sha256"]) == 64
    assert len(flash_layout["acceptance_tool"]["sha256"]) == 64
    assert len(report["build_source_snapshot"]["sha256"]) == 64
    assert report["build_environment"]["mode"] == "dry_run"
    assert report["contract"] == "legacy_q7_v1"
    assert len(report["resolved_config_sha256"]) == 64
    assert len(report["deployment_config_sha256"]) == 64
    assert report["candidates"][0]["build_passed"] is None
    assert report["candidates"][1]["schedule"]["inference_stride"] == 4
    assert report["firmware_node_id"] == 4
    assert report["candidates"][0]["schedule"]["firmware_node_id"] == 4
    assert report["candidates"][0]["artifact_identity"]["schedule"][
        "firmware_node_id"
    ] == 4
    assert report["candidates"][0]["estimates"]["macs_per_inference"] > 0
    assert report["candidates"][0]["estimates"]["tensor_scratch_bytes"] > 0
    assert report["candidates"][0]["estimates"]["activation_workspace_bytes_estimate"] == 180
    assert report["candidates"][0]["estimates"]["activation_bank_bytes"] == {
        "primary": 68,
        "secondary": 112,
    }
    assert len(report["candidates"][0]["estimates"]["deploy_graph_hash"]) == 64
    candidate = report["candidates"][0]
    assert len(candidate["artifact_identity_sha256"]) == 64
    assert candidate["artifact_identity"]["deployment_contract"] == candidate[
        "deployment_contract"
    ]
    assert candidate["deployment_contract"]["flash_layout_profile"] == (
        "single_image_no_ota"
    )
    assert candidate["deployment_contract"][
        "flash_layout_contract_sha256"
    ] == flash_layout["contract_sha256"]
    assert candidate["artifact_identity"]["weight_source"] == candidate[
        "weight_source"
    ]
    assert candidate["artifact_identity"]["build_inputs"][
        "source_snapshot_sha256"
    ] == report["build_source_snapshot"]["sha256"]
    assert candidate["artifact_identity_sha256"] in candidate["build_dir"]
    assert candidate["artifact_identity_sha256"] in candidate["generated_dir"]
    assert output.is_file()
    assert '"width": 16' in output.read_text(encoding="utf-8")


def test_capacity_release_margin_changes_bound_identity_and_budget(tmp_path):
    args = SimpleNamespace(
        config=Path("configs/default.yaml"),
        widths=(16,),
        work_dir=tmp_path / "work",
        output=tmp_path / "margin.json",
        timeout=1.0,
        stop_on_failure=True,
        dry_run=True,
        cmsis_nn=False,
        cmsis_output_tile=16,
        cmsis_message_batch=1,
        direct_dsp=False,
        inference_strides=(1,),
        communication_rounds=(1,),
        base_period_ms=20,
        release_margin_bytes=32 * 1024,
    )
    report = MODULE["run_search"](args)
    contract = report["flash_layout_contract"]
    assert contract["release_budget_bytes"] == 1_015_808
    assert report["candidates"][0]["deployment_contract"][
        "flash_layout_contract_sha256"
    ] == contract["contract_sha256"]
def test_capacity_dry_run_binds_exact_qat_checkpoint(tmp_path):
    config = Path("configs/experiments/indoor_fire_pm_deploy_resource.yaml")
    cfg = load_config(config)
    shape = MODULE["ModelShape"](16, 16, 16, 8, 2)
    cfg = MODULE["candidate_config_shape"](cfg, shape)
    cfg["model"]["quantization"]["sensor_input"] = {
        "schema": "autorole.sensor-input-quantization",
        "schema_version": 1,
        "encoding": "affine_normalize_then_q0.7",
        "channel_names": ["pm05", "pm10"],
        "mean": [10.0, 2.0],
        "denominator": [4.0, 8.0],
        "normalization_contract": {
            "method": "standard_zscore",
            "fit_split": "train_only",
        },
        "quantized_dtype": "int8",
        "fraction_bits": 7,
        "rounding": "half_away_from_zero",
        "saturation": "signed_int8",
    }
    checkpoint_dir = tmp_path / "qat"
    checkpoint_dir.mkdir()
    checkpoint = checkpoint_dir / "qat.pt"
    payload = {
        "cfg": cfg,
        "model": AutoRoleCell(cfg).state_dict(),
            "stage": "qat",
            "task": "external_event_validation",
            "seed": 7,
            "data_fingerprint": "d" * 64,
        "split_id": "s" * 64,
        "chain_id": "c" * 64,
        "config_fingerprint": config_fingerprint(cfg),
    }
    torch.save(payload, checkpoint)
    evaluation_path = checkpoint_dir / "evaluation.json"
    evaluation_path.write_text(
        json.dumps(
            {
                split: {"evaluation_protocol": EVALUATION_PROTOCOL}
                for split in ("train", "val", "test")
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (checkpoint_dir / "run_manifest.json").write_text(
        json.dumps(
            {
                "checkpoint_sha256": sha256_file(checkpoint),
                "evaluation_protocol": EVALUATION_PROTOCOL,
                "evaluation_sha256": sha256_file(evaluation_path),
                "evaluation_checkpoint_sha256": sha256_file(checkpoint),
                **{
                    name: payload[name]
                    for name in (
                        "stage",
                        "task",
                        "seed",
                        "data_fingerprint",
                        "split_id",
                        "chain_id",
                        "config_fingerprint",
                    )
                },
            }
        ),
        encoding="utf-8",
    )
    args = SimpleNamespace(
        config=config,
        widths=(),
        shape=(shape,),
        multiaxis_trials=0,
        work_dir=tmp_path / "work",
        output=tmp_path / "report.json",
        timeout=1.0,
        stop_on_failure=True,
        dry_run=True,
        cmsis_nn=True,
        cmsis_output_tile=16,
        cmsis_message_batch=1,
        direct_dsp=False,
        inference_strides=(1,),
        communication_rounds=(1,),
        base_period_ms=20,
        checkpoint=checkpoint,
    )

    report = MODULE["run_search"](args)
    row = report["candidates"][0]

    assert row["weight_source"]["kind"] == "qat_checkpoint"
    assert row["weight_source"]["checkpoint_sha256"] == sha256_file(checkpoint)
    assert row["artifact_identity"]["weight_source"] == row[
        "weight_source_identity"
    ]
    assert report["quantization_runtime_contract"]["sensor_input"]["mean"] == [
        10.0,
        2.0,
    ]
    assert row["deployment_contract"]["quantization_runtime_contract"][
        "sensor_input"
    ]["encoding"] == "affine_normalize_then_q0.7"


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

    report = MODULE["run_search"](args)
    candidate = report["candidates"][0]

    assert report["kernel"] == "cmsis_s8_s32_tile"
    assert candidate["estimates"]["activation_workspace_bytes_estimate"] == 212
    assert candidate["estimates"]["cmsis_accumulator_scratch_bytes"] == 128
    assert candidate["estimates"]["inference_scratch_bytes_estimate"] == 340
    assert candidate["estimates"]["activation_peak_live_bytes"] <= 212
    assert candidate["estimates"]["activation_peak_op"] == "message_fc0"
    assert candidate["estimates"]["message_batches_full_mailbox"] == 3
    assert candidate["estimates"]["message_encoder_calls_full_mailbox"] == 6
    assert candidate["estimates"]["message_rhs_traversals_full_mailbox"] == 3
    assert (
        candidate["estimates"]["weight_bytes_traversed_full_mailbox_proxy"]
        < candidate["estimates"]["macs_per_inference"]
    )
    assert "-DAUTOROLE_CMSIS_MESSAGE_BATCH=2" in candidate["command"]
    assert "/cmsis_nn_t16_mb2/" in candidate["build_dir"]


@pytest.mark.parametrize("direct_dsp", [False, True])
def test_non_cmsis_message_batch_fails_closed(tmp_path, direct_dsp):
    args = SimpleNamespace(
        config=Path("configs/default.yaml"),
        widths=(16,),
        work_dir=tmp_path / "work",
        output=tmp_path / "invalid.json",
        timeout=1.0,
        stop_on_failure=True,
        dry_run=True,
        cmsis_nn=False,
        cmsis_output_tile=16,
        cmsis_message_batch=2,
        direct_dsp=direct_dsp,
        inference_strides=(1,),
        communication_rounds=(1,),
        base_period_ms=20,
    )

    with pytest.raises(ValueError, match="requires --cmsis-nn"):
        MODULE["run_search"](args)


def test_artifact_identity_normalizes_irrelevant_tile_and_separates_cmsis(tmp_path):
    def run(*, cmsis_nn: bool, tile: int, output: str):
        return MODULE["run_search"](
            SimpleNamespace(
                config=Path("configs/default.yaml"),
                widths=(16,),
                work_dir=tmp_path / "work",
                output=tmp_path / output,
                timeout=1.0,
                stop_on_failure=True,
                dry_run=True,
                cmsis_nn=cmsis_nn,
                cmsis_output_tile=tile,
                cmsis_message_batch=1,
                direct_dsp=False,
                inference_strides=(1,),
                communication_rounds=(1,),
                base_period_ms=20,
            )
        )["candidates"][0]

    scalar_16 = run(cmsis_nn=False, tile=16, output="scalar-16.json")
    scalar_64 = run(cmsis_nn=False, tile=64, output="scalar-64.json")
    cmsis_16 = run(cmsis_nn=True, tile=16, output="cmsis-16.json")
    cmsis_64 = run(cmsis_nn=True, tile=64, output="cmsis-64.json")

    assert scalar_16["artifact_identity_sha256"] == scalar_64[
        "artifact_identity_sha256"
    ]
    assert scalar_16["build_dir"] == scalar_64["build_dir"]
    assert cmsis_16["artifact_identity_sha256"] != cmsis_64[
        "artifact_identity_sha256"
    ]
    assert cmsis_16["build_dir"] != cmsis_64["build_dir"]
    assert scalar_16["artifact_identity_sha256"] != cmsis_16[
        "artifact_identity_sha256"
    ]


def test_cmsis_rhs_traversal_proxy_models_two_row_kernel_and_odd_chunks():
    assert _cmsis_rhs_traversals(6, 1) == 6
    assert _cmsis_rhs_traversals(6, 2) == 3
    assert _cmsis_rhs_traversals(6, 3) == 4
    assert _cmsis_rhs_traversals(6, 4) == 3
    assert _cmsis_rhs_traversals(6, 6) == 3
