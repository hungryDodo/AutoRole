#!/usr/bin/env python3
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from autorole.export.int8_export import export_model_header
from autorole.hardware.firmware_report import analyze_firmware
from autorole.models.cell import AutoRoleCell
from autorole.utils.config import load_config


DEFAULT_WIDTHS = (16, 32, 64, 96, 128, 160, 192, 224, 256, 272, 288, 304)


def candidate_config(base: dict, width: int) -> dict:
    cfg = deepcopy(base)
    cfg["model"]["hidden_dim"] = int(width)
    cfg["model"]["sensor_embed_dim"] = int(width)
    cfg["model"]["msg_embed_dim"] = int(width)
    return cfg


def inference_stack_bytes(width: int) -> int:
    # Scalar and CMSIS width-128 measurements left only 320 B and 168 B free
    # respectively with the former 16*width rule. Keep at least one extra
    # scheduling quantum of call-frame headroom and round to 512 bytes.
    required = max(1536, int(width) * 20)
    return ((required + 511) // 512) * 512


def west_build_command(
    cfg: dict,
    generated_dir: Path,
    build_dir: Path,
    zephyr_base: Path,
    stack_bytes: int,
    use_cmsis_nn: bool = False,
    cmsis_output_tile: int = 16,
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
        "-DAUTOROLE_BASE_PERIOD_MS=20",
        f"-DAUTOROLE_SENSOR_DIM={model['sensor_dim']}",
        f"-DAUTOROLE_HIDDEN_DIM={model['hidden_dim']}",
        f"-DAUTOROLE_MESSAGE_DIM={model['message_dim']}",
        f"-DAUTOROLE_TASK_DIM={model['task_dim']}",
        f"-DAUTOROLE_META_DIM={model.get('meta_dim', 4)}",
        f"-DAUTOROLE_SENSOR_EMBED_DIM={model.get('sensor_embed_dim', 16)}",
        f"-DAUTOROLE_MSG_EMBED_DIM={model.get('msg_embed_dim', 16)}",
        f"-DAUTOROLE_ROLE_COUNT={model['role_count']}",
        f"-DAUTOROLE_MAX_NEIGHBORS={cfg.get('hardware', {}).get('max_mailbox_neighbors', 6)}",
        f"-DAUTOROLE_INFERENCE_STACK_BYTES={stack_bytes}",
        f"-DAUTOROLE_USE_CMSIS_NN={1 if use_cmsis_nn else 0}",
        f"-DAUTOROLE_CMSIS_OUTPUT_TILE={cmsis_output_tile}",
    ]
    if use_cmsis_nn:
        command.append(f"-DEXTRA_CONF_FILE={ROOT / 'firmware/nrf52840/cmsis_nn.conf'}")
    return command


def run_search(args) -> dict:
    base = load_config(args.config)
    zephyr_base_text = os.environ.get("ZEPHYR_BASE")
    if not zephyr_base_text and not args.dry_run:
        raise RuntimeError("ZEPHYR_BASE must point to the pinned Zephyr source")
    zephyr_base = Path(zephyr_base_text or "/path/to/zephyr")
    candidates = []
    report = {
        "contract": "legacy_q7_v1",
        "board": "nrf52840dk/nrf52840",
        "axis": "hidden_dim=sensor_embed_dim=msg_embed_dim=width",
        "kernel": "cmsis_nn_s8_s32" if args.cmsis_nn else "scalar_q7",
        "cmsis_output_tile": args.cmsis_output_tile if args.cmsis_nn else None,
        "candidates": candidates,
        "limitations": [
            "build_passed is not boot/run stability",
            "generated weights are deterministic untrained capacity probes",
            "runtime acceptance requires verified flash, STEP telemetry, and stack high-water",
        ],
    }
    # Fail before an expensive build if the requested report location is not
    # writable, then checkpoint each completed candidate for interruption safety.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    for width in args.widths:
        cfg = candidate_config(base, width)
        generated_dir = args.work_dir / "generated" / f"w{width}"
        variant = "cmsis_nn" if args.cmsis_nn else "scalar"
        build_dir = args.work_dir / "build" / variant / f"w{width}"
        stack_bytes = inference_stack_bytes(width)
        model = AutoRoleCell(cfg)
        parameters = sum(parameter.numel() for parameter in model.parameters())
        command = west_build_command(
            cfg,
            generated_dir,
            build_dir,
            zephyr_base,
            stack_bytes,
            args.cmsis_nn,
            args.cmsis_output_tile,
        )
        row = {
            "width": width,
            "parameters": parameters,
            "inference_stack_bytes": stack_bytes,
            "generated_dir": str(generated_dir),
            "build_dir": str(build_dir),
            "command": command,
            "build_passed": None,
        }
        if args.dry_run:
            candidates.append(row)
            args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            continue

        generated_dir.mkdir(parents=True, exist_ok=True)
        export_model_header(cfg, None, generated_dir / "weights_autorole.h")
        result = subprocess.run(
            command,
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=args.timeout,
        )
        row["build_passed"] = result.returncode == 0
        row["build_log_tail"] = result.stdout.splitlines()[-30:]
        if result.returncode == 0:
            row["resources"] = analyze_firmware(build_dir)
        candidates.append(row)
        args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps({key: value for key, value in row.items() if key not in {"command", "build_log_tail", "resources"}}, sort_keys=True))
        if result.returncode != 0 and args.stop_on_failure:
            break

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile real Zephyr model widths toward the nRF52840 boundary")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml")
    parser.add_argument("--widths", type=lambda value: tuple(int(item) for item in value.split(",")), default=DEFAULT_WIDTHS)
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/autorole_capacity"))
    parser.add_argument("--output", type=Path, default=Path("/tmp/autorole_capacity/capacity-search.json"))
    parser.add_argument("--timeout", type=float, default=240.0)
    parser.add_argument("--stop-on-failure", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--cmsis-nn", action="store_true", help="use Cortex-M DSP matrix accumulation")
    parser.add_argument("--cmsis-output-tile", type=int, default=16)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    run_search(args)


if __name__ == "__main__":
    main()
