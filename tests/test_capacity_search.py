from pathlib import Path
import runpy
from types import SimpleNamespace

from autorole.models.cell import AutoRoleCell


MODULE = runpy.run_path("scripts/hardware/search_capacity.py", run_name="capacity_search_test")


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
    assert MODULE["inference_stack_bytes"](96) == 2048
    assert MODULE["inference_stack_bytes"](128) == 2560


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
    shape = MODULE["parse_shape"]("h=96,se=32,me=64,m=12")
    shaped = MODULE["candidate_config_shape"](cfg, shape)
    assert MODULE["exact_parameter_count"](shaped) == sum(
        parameter.numel() for parameter in AutoRoleCell(shaped).parameters()
    )
    first = MODULE["generate_multiaxis_shapes"](cfg, 8, 100_000, 17)
    second = MODULE["generate_multiaxis_shapes"](cfg, 8, 100_000, 17)
    assert first == second
    assert any(item.hidden_dim != item.sensor_embed_dim for item in first)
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
    )
    assert "-DAUTOROLE_GENERATED_DIR=/tmp/generated" in command
    assert "-DAUTOROLE_HIDDEN_DIM=64" in command
    assert "-DAUTOROLE_SENSOR_EMBED_DIM=64" in command
    assert "-DAUTOROLE_MSG_EMBED_DIM=64" in command
    assert "-DAUTOROLE_USE_CMSIS_NN=0" in command
    assert "-DAUTOROLE_CMSIS_OUTPUT_TILE=64" in command
    assert "-DAUTOROLE_USE_DIRECT_DSP=0" in command

    cmsis_command = MODULE["west_build_command"](
        cfg,
        Path("/tmp/generated"),
        Path("/tmp/build-cmsis"),
        Path("/tmp/zephyr"),
        1024,
        True,
    )
    assert "-DAUTOROLE_USE_CMSIS_NN=1" in cmsis_command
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
        direct_dsp=False,
    )
    report = MODULE["run_search"](args)
    assert report["candidates"][0]["build_passed"] is None
    assert output.is_file()
    assert '"width": 16' in output.read_text(encoding="utf-8")
