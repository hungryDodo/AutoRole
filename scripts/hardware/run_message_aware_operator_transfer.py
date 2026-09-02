#!/usr/bin/env python3
"""Run the bounded nRF52840 one-layer masked map-reduce transfer audit."""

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
from autorole.hardware.runtime_operator_transfer import (  # noqa: E402
    MESSAGE_OPERATOR,
    summarize_operator_transfer_matrix,
)
from autorole.hardware.runtime_shape_benchmark import (  # noqa: E402
    BATCHES,
    OCCUPANCIES,
    SHAPES,
    materialize_runtime_shapes,
)


AUDIT_ID = "message-aware-runtime-operator-transfer-v1"
OUTPUT_JSON = ROOT / "outputs/p1r_runtime/message_aware_runtime_operator_transfer_v1.json"
BOARD_MANIFEST = ROOT / "configs/hardware/nrf52840_nodes.yaml"
PROFILE_APP = ROOT / "firmware/nrf52840/runtime_profile"
CMSIS_CONF = ROOT / "firmware/nrf52840/cmsis_nn.conf"
DEFAULT_ZEPHYR_BASE = Path.home() / ".cache/autorole/zephyrproject-3.7/zephyr"
DEFAULT_BUILD_ROOT = Path("/tmp/autorole_message_aware_operator_transfer")
NODE_ID = 2
PROBE_SERIAL = "001050247589"
BAUDRATE = 115200
CAPTURE_TIMEOUT_SECONDS = 30.0


CAPTURE_ORDER = (
    ("shape_small", 1, 1),
    ("shape_small", 1, 2),
    ("shape_small", 2, 2),
    ("shape_small", 2, 1),
    ("shape_small", 4, 1),
    ("shape_small", 4, 2),
    ("shape_small", 6, 2),
    ("shape_small", 6, 1),
    ("shape_current", 6, 1),
    ("shape_current", 6, 2),
    ("shape_current", 4, 2),
    ("shape_current", 4, 1),
    ("shape_current", 2, 1),
    ("shape_current", 2, 2),
    ("shape_current", 1, 2),
    ("shape_current", 1, 1),
    ("shape_wide", 1, 1),
    ("shape_wide", 1, 2),
    ("shape_wide", 2, 2),
    ("shape_wide", 2, 1),
    ("shape_wide", 4, 1),
    ("shape_wide", 4, 2),
    ("shape_wide", 6, 2),
    ("shape_wide", 6, 1),
)


def _arm_name(batch: int) -> str:
    return f"one_layer_batch{batch}"


def _materialized_row(shape: Any) -> dict[str, Any]:
    return {
        "shape": asdict(shape.spec),
        "generated_dir": str(shape.generated_dir),
        "checkpoint_sha256": shape.checkpoint_sha256,
        "header_sha256": shape.header_sha256,
        "checkpoint_bytes": shape.checkpoint_bytes,
        "header_bytes": shape.header_bytes,
        "weights_are_task_trained": False,
    }


def run_actual(
    *,
    zephyr_base: Path,
    build_root: Path,
    output_json: Path = OUTPUT_JSON,
) -> dict[str, Any]:
    head, status = LAUNCH_STATE
    if status:
        raise RuntimeError("operator-transfer actual requires a clean launch tree")
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed before operator-transfer setup")
    if output_json.exists() or output_json.is_symlink():
        raise FileExistsError(f"retained output already exists: {output_json}")
    if not zephyr_base.is_dir():
        raise FileNotFoundError(f"missing Zephyr base: {zephyr_base}")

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
        spec.label: {occupancy: {} for occupancy in OCCUPANCIES}
        for spec in SHAPES
    }
    images: dict[str, dict[str, dict[str, str]]] = {
        spec.label: {} for spec in SHAPES
    }
    build_commands: list[list[str]] = []
    for spec in SHAPES:
        shape = by_label[spec.label]
        for occupancy in OCCUPANCIES:
            for batch in BATCHES:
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
                    message_operator=MESSAGE_OPERATOR,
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
                hex_path = directory / "zephyr/zephyr.hex"
                images[spec.label][f"n{occupancy}_batch{batch}"] = {
                    "hex_sha256": sha256_path(hex_path),
                    "build_dir": str(directory),
                }
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed before operator-transfer board execution")

    captures: dict[str, dict[int, dict[int, Any]]] = {
        spec.label: {occupancy: {} for occupancy in OCCUPANCIES}
        for spec in SHAPES
    }
    capture_rows: dict[str, dict[str, Any]] = {
        spec.label: {} for spec in SHAPES
    }
    for shape_label, occupancy, batch in CAPTURE_ORDER:
        shape = by_label[shape_label]
        arm_name = _arm_name(batch)
        directory = runtime_build_dir(
            build_root,
            artifact_label=shape_label,
            arm_name=arm_name,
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
            or capture.message_operator != MESSAGE_OPERATOR
        ):
            raise RuntimeError("flashed image and operator-transfer identity disagree")
        captures[shape_label][occupancy][batch] = capture
        capture_rows[shape_label][f"n{occupancy}_batch{batch}"] = (
            runtime_capture_row(capture, raw_text)
        )
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed during operator-transfer execution")

    summary = summarize_operator_transfer_matrix(captures, resources)
    result = {
        "schema": "autorole.message-aware-runtime-operator-transfer.v1",
        "audit_id": AUDIT_ID,
        "decision": (
            "GO_SCRATCH_AWARE_LOWERING_RULE"
            if summary["primary_gate_passed"]
            else "NARROW_TO_TWO_LAYER_AUTOROLE_ENCODER"
        ),
        "interpretation_boundary": (
            "This no-RF audit changes the profile-only mailbox operator to one "
            "Q7 linear-ReLU map followed by mean/sum reduction. Deterministic "
            "initialized weights isolate operator structure; this is not task-quality, "
            "trained-model, compiler, BLE, energy, or general-runtime evidence."
        ),
        "operator": {
            "name": MESSAGE_OPERATOR,
            "map": "one Q7 dense layer with ReLU",
            "reduce": ["integer_mean", "saturating_integer_sum"],
            "profile_only": True,
        },
        "primary_gate": {
            "rule": (
                "All cells must be checksum-exact and resource/deadline bounded; "
                "occupancy-1 median/p95 regression must stay below 1%, occupancy-2/4 "
                "median/p95 must not regress, and occupancy-6 median/p95 must improve "
                "by at least 5% for at least two of three shapes."
            ),
            "passed": summary["primary_gate_passed"],
        },
        "summary": summary,
        "materialized_shapes": [_materialized_row(shape) for shape in materialized],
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
                    "operator": MESSAGE_OPERATOR,
                    "shapes": [asdict(spec) for spec in SHAPES],
                    "occupancies": list(OCCUPANCIES),
                    "batches": list(BATCHES),
                    "matrix_cells": len(CAPTURE_ORDER),
                    "scored_steps_per_cell": 2048,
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
