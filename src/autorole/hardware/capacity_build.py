"""Zephyr command construction for exact capacity candidates."""

from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]


def west_build_command(
    cfg: dict,
    generated_dir: Path,
    build_dir: Path,
    zephyr_base: Path,
    stack_bytes: int,
    use_cmsis_nn: bool = False,
    cmsis_output_tile: int = 64,
    cmsis_message_batch: int = 1,
    use_direct_dsp: bool = False,
    inference_stride: int = 1,
    base_period_ms: int = 20,
    node_id: int = 0,
) -> list[str]:
    """Build the exact, dimension-bound Zephyr invocation for one candidate."""

    model = cfg["model"]
    command = [
        "west",
        "-z",
        str(zephyr_base),
        "build",
        "-p",
        "always",
        "-b",
        "nrf52840dk/nrf52840",
        str(PROJECT_ROOT / "firmware/nrf52840"),
        "--build-dir",
        str(build_dir),
        "--",
        f"-DAUTOROLE_GENERATED_DIR={generated_dir}",
        f"-DAUTOROLE_NODE_ID={node_id}",
        "-DAUTOROLE_DEBUG_LEDS=0",
        "-DAUTOROLE_TELEMETRY=1",
        "-DAUTOROLE_USB_RELAY=1",
        f"-DAUTOROLE_BASE_PERIOD_MS={base_period_ms}",
        f"-DAUTOROLE_SENSOR_DIM={model['sensor_dim']}",
        f"-DAUTOROLE_HIDDEN_DIM={model['hidden_dim']}",
        f"-DAUTOROLE_MESSAGE_DIM={model['message_dim']}",
        f"-DAUTOROLE_TASK_DIM={model['task_dim']}",
        f"-DAUTOROLE_META_DIM={model.get('meta_dim', 4)}",
        f"-DAUTOROLE_SENSOR_EMBED_DIM={model.get('sensor_embed_dim', 16)}",
        f"-DAUTOROLE_MSG_EMBED_DIM={model.get('msg_embed_dim', 16)}",
        f"-DAUTOROLE_STATE_DEPTH={model.get('state_depth', 2)}",
        f"-DAUTOROLE_ROLE_COUNT={model['role_count']}",
        f"-DAUTOROLE_MAX_NEIGHBORS={cfg.get('hardware', {}).get('max_mailbox_neighbors', 6)}",
        f"-DAUTOROLE_INFERENCE_STACK_BYTES={stack_bytes}",
        f"-DAUTOROLE_INFERENCE_STRIDE={inference_stride}",
        f"-DAUTOROLE_USE_CMSIS_NN={1 if use_cmsis_nn else 0}",
        f"-DAUTOROLE_CMSIS_OUTPUT_TILE={cmsis_output_tile}",
        f"-DAUTOROLE_CMSIS_MESSAGE_BATCH={cmsis_message_batch}",
        f"-DAUTOROLE_USE_DIRECT_DSP={1 if use_direct_dsp else 0}",
    ]
    if use_cmsis_nn or use_direct_dsp:
        command.append(
            f"-DEXTRA_CONF_FILE={PROJECT_ROOT / 'firmware/nrf52840/cmsis_nn.conf'}"
        )
    return command


__all__ = ["west_build_command"]
