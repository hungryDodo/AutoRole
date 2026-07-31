#!/usr/bin/env python3
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import dataclass
import json
import os
from pathlib import Path
import random
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from autorole.export.int8_export import export_model_header
from autorole.hardware.capacity_estimates import (
    classify_build_failure,
    estimate_candidate,
    resource_frontier,
)
from autorole.hardware.firmware_report import analyze_firmware
from autorole.models.cell import AutoRoleCell
from autorole.utils.config import load_config


DEFAULT_WIDTHS = (16, 32, 64, 96, 128, 160, 192, 224, 256, 272, 288, 304)


@dataclass(frozen=True)
class ModelShape:
    hidden_dim: int
    sensor_embed_dim: int
    msg_embed_dim: int
    message_dim: int
    state_depth: int = 2

    @property
    def slug(self) -> str:
        return (
            f"h{self.hidden_dim}_se{self.sensor_embed_dim}_"
            f"me{self.msg_embed_dim}_m{self.message_dim}_d{self.state_depth}"
        )

    def as_dict(self) -> dict[str, int]:
        return {
            "hidden_dim": self.hidden_dim,
            "sensor_embed_dim": self.sensor_embed_dim,
            "msg_embed_dim": self.msg_embed_dim,
            "message_dim": self.message_dim,
            "state_depth": self.state_depth,
        }


def candidate_config(base: dict, width: int) -> dict:
    message_dim = int(base["model"]["message_dim"])
    state_depth = int(base["model"].get("state_depth", 2))
    return candidate_config_shape(
        base, ModelShape(width, width, width, message_dim, state_depth)
    )


def candidate_config_shape(base: dict, shape: ModelShape) -> dict:
    cfg = deepcopy(base)
    cfg["model"].update(shape.as_dict())
    return cfg


def shape_from_config(cfg: dict) -> ModelShape:
    model = cfg["model"]
    return ModelShape(
        int(model["hidden_dim"]),
        int(model.get("sensor_embed_dim", 16)),
        int(model.get("msg_embed_dim", 16)),
        int(model["message_dim"]),
        int(model.get("state_depth", 2)),
    )


def parse_shape(text: str) -> ModelShape:
    values = {}
    aliases = {
        "h": "hidden_dim",
        "se": "sensor_embed_dim",
        "me": "msg_embed_dim",
        "m": "message_dim",
        "d": "state_depth",
    }
    for item in text.split(","):
        key, separator, value = item.partition("=")
        if not separator or key.strip() not in aliases:
            raise argparse.ArgumentTypeError(
                "shape must be h=<int>,se=<int>,me=<int>,m=<int>[,d=2..4]"
            )
        values[aliases[key.strip()]] = int(value)
    required = {"hidden_dim", "sensor_embed_dim", "msg_embed_dim", "message_dim"}
    if not required.issubset(values) or any(value <= 0 for value in values.values()):
        raise argparse.ArgumentTypeError("shape needs four positive h,se,me,m dimensions")
    values.setdefault("state_depth", 2)
    if values["state_depth"] not in {2, 3, 4}:
        raise argparse.ArgumentTypeError("state depth must be 2, 3, or 4")
    return ModelShape(**values)


def exact_parameter_count(cfg: dict) -> int:
    model = cfg["model"]
    sensor_dim = int(model["sensor_dim"])
    hidden = int(model["hidden_dim"])
    message = int(model["message_dim"])
    task = int(model["task_dim"])
    meta = int(model.get("meta_dim", 4))
    sensor_embed = int(model.get("sensor_embed_dim", 16))
    msg_embed = int(model.get("msg_embed_dim", 16))
    roles = int(model["role_count"])
    state_depth = int(model.get("state_depth", 2))
    if state_depth < 2 or state_depth > 4:
        raise ValueError("model.state_depth must be between 2 and 4")
    state_input = hidden + sensor_embed + 2 * msg_embed + 2
    return (
        sensor_embed * (2 * sensor_dim) + sensor_embed
        + sensor_embed * sensor_embed + sensor_embed
        + msg_embed * (message + meta) + msg_embed
        + msg_embed * msg_embed + msg_embed
        + (2 * hidden) * state_input + 2 * hidden
        + (state_depth - 2) * ((2 * hidden) * (2 * hidden) + 2 * hidden)
        + hidden * (2 * hidden) + hidden
        + roles * hidden + roles
        + message * (hidden + roles) + message
        + task * hidden + task
    )


def generate_multiaxis_shapes(
    base: dict, trials: int, target_params: int, seed: int
) -> tuple[ModelShape, ...]:
    hidden_values = (64, 96, 128, 160, 192, 224, 256, 288, 320, 384, 448, 512)
    embed_values = (16, 32, 64, 96, 128, 160, 192, 256, 320)
    message_values = (4, 8, 12, 16, 24, 32)
    depth_values = (2, 3, 4)
    scored = []
    rng = random.Random(seed)
    for hidden in hidden_values:
        for sensor_embed in embed_values:
            for msg_embed in embed_values:
                for message in message_values:
                    for state_depth in depth_values:
                        shape = ModelShape(
                            hidden, sensor_embed, msg_embed, message, state_depth
                        )
                        parameters = exact_parameter_count(candidate_config_shape(base, shape))
                        scored.append((abs(parameters - target_params), rng.random(), shape))
    scored.sort(key=lambda row: (row[0], row[1]))
    return tuple(row[2] for row in scored[: int(trials)])


def inference_stack_bytes_for_shape(shape: ModelShape) -> int:
    # Model-sized intermediates live in the explicit static activation arena.
    # The remaining inference call chain is shape-independent; 1,536 B linked
    # for the largest host-built point, while runtime high-water remains a
    # board acceptance gate rather than an analytical promise.
    del shape
    return 1536


def inference_stack_bytes(width: int) -> int:
    return inference_stack_bytes_for_shape(ModelShape(width, width, width, 8))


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
) -> list[str]:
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
        str(ROOT / "firmware/nrf52840"),
        "--build-dir",
        str(build_dir),
        "--",
        f"-DAUTOROLE_GENERATED_DIR={generated_dir}",
        "-DAUTOROLE_NODE_ID=0",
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
        command.append(f"-DEXTRA_CONF_FILE={ROOT / 'firmware/nrf52840/cmsis_nn.conf'}")
    return command


def run_search(args) -> dict:
    if args.cmsis_nn and args.direct_dsp:
        raise ValueError("--cmsis-nn and --direct-dsp are mutually exclusive")
    base = load_config(args.config)
    explicit_shapes = tuple(getattr(args, "shape", ()) or ())
    multiaxis_trials = int(getattr(args, "multiaxis_trials", 0))
    inference_strides = tuple(int(value) for value in getattr(args, "inference_strides", (1,)))
    communication_rounds = tuple(
        int(value) for value in getattr(args, "communication_rounds", (1,))
    )
    base_period_ms = int(getattr(args, "base_period_ms", 20))
    cmsis_message_batch = int(getattr(args, "cmsis_message_batch", 1))
    max_neighbors = int(base.get("hardware", {}).get("max_mailbox_neighbors", 6))
    if (
        not inference_strides
        or not communication_rounds
        or min(inference_strides) <= 0
        or min(communication_rounds) <= 0
        or base_period_ms <= 0
        or cmsis_message_batch <= 0
        or cmsis_message_batch > max_neighbors
    ):
        raise ValueError("schedule values must be positive and message batch must fit the mailbox")
    if explicit_shapes:
        shapes = explicit_shapes
        axis = "explicit multi-axis shapes"
    elif multiaxis_trials:
        shapes = generate_multiaxis_shapes(
            base,
            multiaxis_trials,
            int(getattr(args, "target_params", 1_015_000)),
            int(getattr(args, "seed", 0)),
        )
        axis = "hidden_dim,sensor_embed_dim,msg_embed_dim,message_dim,state_depth"
    else:
        shapes = tuple(
            ModelShape(
                width,
                width,
                width,
                int(base["model"]["message_dim"]),
                int(base["model"].get("state_depth", 2)),
            )
            for width in args.widths
        )
        axis = "hidden_dim=sensor_embed_dim=msg_embed_dim=width"
    zephyr_base_text = os.environ.get("ZEPHYR_BASE")
    if not zephyr_base_text and not args.dry_run:
        raise RuntimeError("ZEPHYR_BASE must point to the pinned Zephyr source")
    zephyr_base = Path(zephyr_base_text or "/path/to/zephyr")
    candidates = []
    report = {
        "contract": "legacy_q7_v1",
        "board": "nrf52840dk/nrf52840",
        "axis": f"{axis},inference_stride; communication_rounds=analytical_only",
        "kernel": (
            "direct_smlad_q7"
            if args.direct_dsp
            else "cmsis_nn_s8_s32" if args.cmsis_nn else "scalar_q7"
        ),
        "cmsis_output_tile": args.cmsis_output_tile if args.cmsis_nn else None,
        "cmsis_message_batch": cmsis_message_batch,
        "candidates": candidates,
        "resource_frontier": [],
        "frontier_scope": (
            "build-only resource frontier: maximize parameters while minimizing linked Flash, "
            "static SRAM, and estimated tensor scratch; no task quality or board stability"
        ),
        "limitations": [
            "build_passed is not boot/run stability",
            "generated weights are deterministic untrained capacity probes",
            "runtime acceptance requires verified flash, STEP telemetry, and stack high-water",
            "communication_rounds changes analytical traffic/compute only; the USB relay does not implement synchronized multi-round exchange",
            "inference_stride is compiled and changes cadence, but latency and deadline margin require runtime traces",
        ],
    }
    # Fail before an expensive build if the requested report location is not
    # writable, then checkpoint each completed candidate for interruption safety.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    stop = False
    for shape in shapes:
        for inference_stride in inference_strides:
            for rounds in communication_rounds:
                cfg = candidate_config_shape(base, shape)
                schedule_slug = f"bp{base_period_ms}_is{inference_stride}_r{rounds}"
                candidate_id = f"{shape.slug}_{schedule_slug}"
                generated_dir = args.work_dir / "generated" / shape.slug
                variant = (
                    "direct_dsp"
                    if args.direct_dsp
                    else f"cmsis_nn_mb{cmsis_message_batch}" if args.cmsis_nn else "scalar"
                )
                build_dir = args.work_dir / "build" / variant / candidate_id
                stack_bytes = inference_stack_bytes_for_shape(shape)
                model = AutoRoleCell(cfg)
                parameters = sum(parameter.numel() for parameter in model.parameters())
                if parameters != exact_parameter_count(cfg):
                    raise RuntimeError("analytical parameter count diverged from PyTorch model")
                command = west_build_command(
                    cfg,
                    generated_dir,
                    build_dir,
                    zephyr_base,
                    stack_bytes,
                    args.cmsis_nn,
                    args.cmsis_output_tile,
                    cmsis_message_batch,
                    args.direct_dsp,
                    inference_stride=inference_stride,
                    base_period_ms=base_period_ms,
                )
                row = {
                    "candidate_id": candidate_id,
                    "width": shape.hidden_dim
                    if shape.hidden_dim == shape.sensor_embed_dim == shape.msg_embed_dim
                    else None,
                    "shape": shape.as_dict(),
                    "schedule": {
                        "base_period_ms": base_period_ms,
                        "inference_stride": inference_stride,
                        "communication_rounds": rounds,
                        "best_case_inference_period_ms": base_period_ms * inference_stride,
                    },
                    "parameters": parameters,
                    "inference_stack_bytes": stack_bytes,
                    "estimates": estimate_candidate(
                        cfg,
                        shape,
                        cmsis_output_tile=args.cmsis_output_tile,
                        cmsis_message_batch=cmsis_message_batch,
                        use_cmsis_nn=args.cmsis_nn,
                        inference_stride=inference_stride,
                        communication_rounds=rounds,
                    ),
                    "generated_dir": str(generated_dir),
                    "build_dir": str(build_dir),
                    "command": command,
                    "build_passed": None,
                }
                if args.dry_run:
                    candidates.append(row)
                    args.output.write_text(
                        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
                    )
                    continue

                generated_dir.mkdir(parents=True, exist_ok=True)
                export_model_header(cfg, None, generated_dir / "weights_autorole.h")
                try:
                    result = subprocess.run(
                        command,
                        cwd=ROOT,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        timeout=args.timeout,
                    )
                    output = result.stdout
                    row["build_passed"] = result.returncode == 0
                except subprocess.TimeoutExpired as error:
                    output = error.stdout or "build timed out"
                    if isinstance(output, bytes):
                        output = output.decode(errors="replace")
                    row["build_passed"] = False
                row["build_log_tail"] = output.splitlines()[-30:]
                if row["build_passed"]:
                    row["resources"] = analyze_firmware(build_dir)
                else:
                    row["failure_kind"] = classify_build_failure(output)
                candidates.append(row)
                report["resource_frontier"] = resource_frontier(candidates)
                args.output.write_text(
                    json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
                )
                print(
                    json.dumps(
                        {
                            key: value
                            for key, value in row.items()
                            if key not in {"command", "build_log_tail", "resources"}
                        },
                        sort_keys=True,
                    )
                )
                if not row["build_passed"] and args.stop_on_failure:
                    stop = True
                    break
            if stop:
                break
        if stop:
            break

    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compile multi-axis Zephyr model candidates toward the nRF52840 boundary"
    )
    parser.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml")
    parser.add_argument(
        "--widths",
        type=lambda value: tuple(int(item) for item in value.split(",")),
        default=DEFAULT_WIDTHS,
    )
    parser.add_argument(
        "--shape",
        type=parse_shape,
        action="append",
        help="repeatable shape h=<int>,se=<int>,me=<int>,m=<int>[,d=2..4]",
    )
    parser.add_argument("--multiaxis-trials", type=int, default=0)
    parser.add_argument("--target-params", type=int, default=1_015_000)
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument(
        "--inference-strides",
        type=lambda value: tuple(int(item) for item in value.split(",")),
        default=(1,),
    )
    parser.add_argument(
        "--communication-rounds",
        type=lambda value: tuple(int(item) for item in value.split(",")),
        default=(1,),
        help="analytical traffic/compute scenarios; not a synchronized firmware protocol",
    )
    parser.add_argument("--base-period-ms", type=int, default=20)
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/autorole_capacity"))
    parser.add_argument("--output", type=Path, default=Path("/tmp/autorole_capacity/capacity-search.json"))
    parser.add_argument("--timeout", type=float, default=240.0)
    parser.add_argument("--stop-on-failure", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--cmsis-nn", action="store_true", help="use Cortex-M DSP matrix accumulation")
    parser.add_argument("--cmsis-output-tile", type=int, default=64)
    parser.add_argument("--cmsis-message-batch", type=int, default=1)
    parser.add_argument("--direct-dsp", action="store_true", help="use zero-scratch Cortex-M4 SMLAD dots")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    run_search(args)


if __name__ == "__main__":
    main()
