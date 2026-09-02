#!/usr/bin/env python3
"""Run the fixed nRF52840 batch-4 message lowering frontier."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[2]


def _repository_state() -> tuple[str, tuple[str, ...]]:
    head = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    status = tuple(
        subprocess.check_output(
            ["git", "status", "--porcelain=v1", "--untracked-files=all"],
            cwd=ROOT,
            text=True,
        ).splitlines()
    )
    return head, status


LAUNCH_STATE = _repository_state()

if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from autorole.hardware.inventory import discover_boards  # noqa: E402
from autorole.hardware.runtime_batch_frontier import (  # noqa: E402
    FRONTIER_BATCHES,
    FRONTIER_OCCUPANCIES,
    RETAINED_SHAPE_RESULT_SHA256,
    load_retained_shape_result,
    summarize_batch4_frontier,
)
from autorole.hardware.runtime_board_profile import (  # noqa: E402
    capture_runtime_profile,
    run_checked,
    runtime_build_command,
    runtime_build_dir,
    runtime_capture_row,
    runtime_environment,
    runtime_flash_command,
    runtime_resource_row,
    sha256_path,
)
from autorole.hardware.runtime_shape_benchmark import (  # noqa: E402
    SHAPES,
    materialize_runtime_shapes,
)


AUDIT_ID = "message-aware-runtime-batch4-frontier-v1"
OUTPUT_JSON = ROOT / "outputs/p1r_runtime/message_aware_runtime_batch4_frontier_v1.json"
RETAINED_SHAPE_RESULT = (
    ROOT / "outputs/p1r_runtime/message_aware_shape_occupancy_audit_v1.json"
)
BOARD_MANIFEST = ROOT / "configs/hardware/nrf52840_nodes.yaml"
PROFILE_APP = ROOT / "firmware/nrf52840/runtime_profile"
CMSIS_CONF = ROOT / "firmware/nrf52840/cmsis_nn.conf"
DEFAULT_ZEPHYR_BASE = Path.home() / ".cache/autorole/zephyrproject-3.7/zephyr"
DEFAULT_BUILD_ROOT = Path("/tmp/autorole_message_aware_batch4_frontier")
NODE_ID = 2
PROBE_SERIAL = "001050247589"
BAUDRATE = 115200
CAPTURE_TIMEOUT_SECONDS = 30.0


CAPTURE_ORDER = (
    ("shape_small", 4, 2, "a"),
    ("shape_small", 4, 4, "target"),
    ("shape_small", 4, 2, "b"),
    ("shape_small", 6, 2, "a"),
    ("shape_small", 6, 4, "target"),
    ("shape_small", 6, 2, "b"),
    ("shape_current", 4, 2, "a"),
    ("shape_current", 4, 4, "target"),
    ("shape_current", 4, 2, "b"),
    ("shape_current", 6, 2, "a"),
    ("shape_current", 6, 4, "target"),
    ("shape_current", 6, 2, "b"),
    ("shape_wide", 4, 2, "a"),
    ("shape_wide", 4, 4, "target"),
    ("shape_wide", 4, 2, "b"),
    ("shape_wide", 6, 2, "a"),
    ("shape_wide", 6, 4, "target"),
    ("shape_wide", 6, 2, "b"),
)


def _arm_name(batch: int) -> str:
    return f"cmsis_batch{batch}"


def run_actual(
    *,
    zephyr_base: Path,
    build_root: Path,
    output_json: Path = OUTPUT_JSON,
) -> dict[str, Any]:
    head, status = LAUNCH_STATE
    if status:
        raise RuntimeError("batch-4 actual requires a clean launch tree")
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed before batch-4 setup")
    if output_json.exists() or output_json.is_symlink():
        raise FileExistsError(f"retained output already exists: {output_json}")
    if not zephyr_base.is_dir():
        raise FileNotFoundError(f"missing Zephyr base: {zephyr_base}")
    retained = load_retained_shape_result(RETAINED_SHAPE_RESULT)

    inventory = discover_boards(BOARD_MANIFEST)
    matches = [board for board in inventory.connected if board.node_id == NODE_ID]
    if len(matches) != 1:
        raise RuntimeError(f"node {NODE_ID} is not uniquely connected")
    board = matches[0]
    if board.probe_serial != PROBE_SERIAL or not board.serial_read_write:
        raise RuntimeError("node2 probe identity or serial permissions changed")

    materialized = materialize_runtime_shapes(build_root / "generated")
    by_label = {shape.spec.label: shape for shape in materialized}
    environment = runtime_environment(sys.executable, zephyr_base)
    resources: dict[str, dict[int, dict[int, dict[str, int]]]] = {
        spec.label: {occupancy: {} for occupancy in FRONTIER_OCCUPANCIES}
        for spec in SHAPES
    }
    images: dict[str, dict[str, dict[str, str]]] = {
        spec.label: {} for spec in SHAPES
    }
    build_commands: list[list[str]] = []
    for spec in SHAPES:
        shape = by_label[spec.label]
        for occupancy in FRONTIER_OCCUPANCIES:
            for batch in FRONTIER_BATCHES:
                arm_name = _arm_name(batch)
                command = runtime_build_command(
                    python_executable=sys.executable,
                    profile_app=PROFILE_APP,
                    cmsis_conf=CMSIS_CONF,
                    build_root=build_root,
                    artifact_label=spec.label,
                    generated_dir=shape.generated_dir,
                    arm_name=arm_name,
                    cmsis=True,
                    direct=False,
                    message_batch=batch,
                    neighbors=occupancy,
                )
                build_commands.append(command)
                run_checked(command, root=ROOT, environment=environment)
                directory = runtime_build_dir(
                    build_root,
                    artifact_label=spec.label,
                    arm_name=arm_name,
                    neighbors=occupancy,
                )
                resources[spec.label][occupancy][batch] = runtime_resource_row(
                    directory
                )
                images[spec.label][f"n{occupancy}_batch{batch}"] = {
                    "hex_sha256": sha256_path(directory / "zephyr/zephyr.hex"),
                    "build_dir": str(directory),
                }
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed before batch-4 board execution")

    captures: dict[str, dict[int, dict[int, list[Any]]]] = {
        spec.label: {
            occupancy: {batch: [] for batch in FRONTIER_BATCHES}
            for occupancy in FRONTIER_OCCUPANCIES
        }
        for spec in SHAPES
    }
    capture_rows: dict[str, dict[str, Any]] = {
        spec.label: {} for spec in SHAPES
    }
    for shape_label, occupancy, batch, replicate in CAPTURE_ORDER:
        shape = by_label[shape_label]
        directory = runtime_build_dir(
            build_root,
            artifact_label=shape_label,
            arm_name=_arm_name(batch),
            neighbors=occupancy,
        )
        capture, raw_text = capture_runtime_profile(
            serial_port=board.serial_port,
            baudrate=BAUDRATE,
            flash_command=runtime_flash_command(
                python_executable=sys.executable,
                build_dir=directory,
                zephyr_base=zephyr_base,
                probe_serial=PROBE_SERIAL,
            ),
            root=ROOT,
            environment=environment,
            timeout_seconds=CAPTURE_TIMEOUT_SECONDS,
        )
        if (
            capture.artifact != shape_label
            or capture.checkpoint_sha256 != shape.checkpoint_sha256
            or capture.neighbors != occupancy
            or capture.message_batch != batch
        ):
            raise RuntimeError("flashed image and frontier cell identity disagree")
        captures[shape_label][occupancy][batch].append(capture)
        capture_rows[shape_label][
            f"n{occupancy}_batch{batch}_{replicate}"
        ] = runtime_capture_row(capture, raw_text)
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed during batch-4 execution")

    summary = summarize_batch4_frontier(captures, resources, retained)
    result = {
        "schema": "autorole.message-aware-runtime-batch4-frontier.v1",
        "audit_id": AUDIT_ID,
        "decision": (
            "GO_BATCH4_SCHEDULE_RULE"
            if summary["primary_gate_passed"]
            else "RETAIN_BATCH2_SCHEDULE"
        ),
        "interpretation_boundary": (
            "This no-RF frontier uses deterministic initialized Q7 weights and a single "
            "predeclared batch-4 successor. It decides a schedule candidate only; it is "
            "not task-quality, trained-model generalization, BLE, energy, or a compiler claim."
        ),
        "primary_gate": {
            "rule": (
                "Batch-4 must remain checksum-exact and reduce pooled bracketing batch-2 "
                "median and p95 cycles by at least 2% in all six shape/occupancy cells, "
                "remain at least 5% faster than retained batch-1, add at most 1 KiB SRAM "
                "and 5 KiB Flash, and keep every profiled step below 20 ms."
            ),
            "passed": summary["primary_gate_passed"],
        },
        "frontier": summary,
        "retained_reference": {
            "path": str(RETAINED_SHAPE_RESULT.relative_to(ROOT)),
            "sha256": RETAINED_SHAPE_RESULT_SHA256,
        },
        "materialized_shapes": [
            {
                "shape": asdict(shape.spec),
                "checkpoint_sha256": shape.checkpoint_sha256,
                "header_sha256": shape.header_sha256,
                "weights_are_task_trained": False,
            }
            for shape in materialized
        ],
        "capture_order": [list(cell) for cell in CAPTURE_ORDER],
        "captures": capture_rows,
        "images": images,
        "provenance": {
            "git_head": head,
            "git_status_short": list(status),
            "repository_state_verified_before_and_after": True,
            "node_id": board.node_id,
            "probe_serial": board.probe_serial,
            "serial_port": board.serial_port,
            "board": "nrf52840dk/nrf52840",
            "zephyr_base": str(zephyr_base),
            "build_root": str(build_root),
            "build_commands": build_commands,
            "flash_boots": len(CAPTURE_ORDER),
            "numerical_threads": 1,
            "radio_enabled": False,
            "ppk2_used": False,
            "training": False,
            "synthetic_task_data_used": False,
        },
    }
    serialized = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    output_json.parent.mkdir(parents=True, exist_ok=True)
    with output_json.open("x", encoding="utf-8") as stream:
        stream.write(serialized)
    return {
        "decision": result["decision"],
        "output": str(output_json),
        "sha256": sha256_path(output_json),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--actual", action="store_true")
    parser.add_argument("--zephyr-base", type=Path, default=DEFAULT_ZEPHYR_BASE)
    parser.add_argument("--build-root", type=Path, default=DEFAULT_BUILD_ROOT)
    args = parser.parse_args(argv)
    if args.dry_run:
        print(
            json.dumps(
                {
                    "ready": True,
                    "audit_id": AUDIT_ID,
                    "shapes": [asdict(spec) for spec in SHAPES],
                    "occupancies": list(FRONTIER_OCCUPANCIES),
                    "batches": list(FRONTIER_BATCHES),
                    "unique_builds": len(SHAPES)
                    * len(FRONTIER_OCCUPANCIES)
                    * len(FRONTIER_BATCHES),
                    "flash_boots": len(CAPTURE_ORDER),
                    "scored_steps_per_boot": 2048,
                    "writes_output": False,
                    "hardware": False,
                    "radio": False,
                    "ppk2": False,
                    "training": False,
                },
                sort_keys=True,
            )
        )
        return 0
    print(
        json.dumps(
            run_actual(
                zephyr_base=args.zephyr_base.resolve(),
                build_root=args.build_root.resolve(),
            ),
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
