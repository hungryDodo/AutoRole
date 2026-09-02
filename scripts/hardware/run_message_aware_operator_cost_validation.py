#!/usr/bin/env python3
"""Run the prospective nRF52840 operator-call cost-model validation."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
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
from autorole.hardware.runtime_operator_cost_validation import (  # noqa: E402
    FROZEN_COST_MODEL,
    PROSPECTIVE_BATCHES,
    PROSPECTIVE_OCCUPANCIES,
    PROSPECTIVE_SHAPES,
    ProspectiveArtifactSpec,
    prospective_artifact_specs,
    summarize_prospective_cost_validation,
)
from autorole.hardware.runtime_shape_benchmark import (  # noqa: E402
    materialize_runtime_shape_specs,
)


AUDIT_ID = "message-aware-runtime-operator-cost-model-prospective-v1"
OUTPUT_JSON = ROOT / "outputs/p1r_runtime/message_aware_runtime_operator_cost_validation_v1.json"
BOARD_MANIFEST = ROOT / "configs/hardware/nrf52840_nodes.yaml"
PROFILE_APP = ROOT / "firmware/nrf52840/runtime_profile"
CMSIS_CONF = ROOT / "firmware/nrf52840/cmsis_nn.conf"
DEFAULT_ZEPHYR_BASE = Path.home() / ".cache/autorole/zephyrproject-3.7/zephyr"
DEFAULT_BUILD_ROOT = Path("/tmp/autorole_message_aware_operator_cost_validation")
NODE_ID = 2
PROBE_SERIAL = "001050247589"
BAUDRATE = 115200
CAPTURE_TIMEOUT_SECONDS = 30.0


ARTIFACT_LABELS = tuple(
    f"{layer_count}layer_{shape.label.removeprefix('shape_')}"
    for shape in PROSPECTIVE_SHAPES
    for layer_count in (1, 2)
)
CAPTURE_ORDER = tuple(
    (label, occupancy, batch, replicate)
    for label in ARTIFACT_LABELS
    for occupancy in PROSPECTIVE_OCCUPANCIES
    for batch, replicate in ((2, "a"), (4, "target"), (2, "b"))
)


@dataclass(frozen=True)
class RuntimeArtifact:
    spec: ProspectiveArtifactSpec
    generated_dir: Path
    header_sha256: str


def _header_int(text: str, name: str) -> int:
    match = re.search(rf"^#define {re.escape(name)} ([0-9]+)$", text, re.MULTILINE)
    if match is None:
        raise ValueError(f"weights header is missing {name}")
    return int(match.group(1))


def _header_string(text: str, name: str) -> str:
    match = re.search(
        rf'^#define {re.escape(name)} "([^"\n]+)"$', text, re.MULTILINE
    )
    if match is None:
        raise ValueError(f"weights header is missing {name}")
    return match.group(1)


def materialize_prospective_artifacts(build_root: Path) -> tuple[RuntimeArtifact, ...]:
    materialized = materialize_runtime_shape_specs(
        build_root / "generated",
        PROSPECTIVE_SHAPES,
        max_neighbors=max(PROSPECTIVE_OCCUPANCIES),
    )
    if tuple(row.spec for row in materialized) != PROSPECTIVE_SHAPES:
        raise RuntimeError("materialized prospective shape roster changed")
    by_shape = {row.spec.label: row for row in materialized}
    specs = prospective_artifact_specs(
        {row.spec.label: row.checkpoint_sha256 for row in materialized}
    )
    artifacts = []
    for spec in specs:
        row = by_shape[spec.shape_label]
        header = row.generated_dir / "weights_autorole.h"
        if header.is_symlink() or not header.is_file():
            raise ValueError(f"unsafe or missing weights header: {header}")
        text = header.read_text(encoding="utf-8")
        if _header_int(text, "AUTOROLE_EXPORT_HAS_TRAINED_CHECKPOINT") != 1:
            raise ValueError("prospective weights are not checkpoint-bound")
        if (
            _header_string(text, "AUTOROLE_EXPORT_DATA_FINGERPRINT")
            != "synthetic_no_task_data"
            or _header_string(text, "AUTOROLE_EXPORT_CHECKPOINT_STAGE")
            != "deterministic_runtime_shape_benchmark"
        ):
            raise ValueError("prospective shape has unexpected data/stage provenance")
        if (
            _header_int(text, "AUTOROLE_MESSAGE_DIM")
            + _header_int(text, "AUTOROLE_META_DIM")
            != spec.message_input_dim
            or _header_int(text, "AUTOROLE_MSG_EMBED_DIM")
            != spec.message_embed_dim
        ):
            raise ValueError("prospective header dimensions disagree with frozen spec")
        artifacts.append(
            RuntimeArtifact(
                spec=spec,
                generated_dir=row.generated_dir,
                header_sha256=row.header_sha256,
            )
        )
    result = tuple(artifacts)
    if tuple(row.spec.label for row in result) != ARTIFACT_LABELS:
        raise RuntimeError("prospective artifact order changed")
    return result


def _arm_name(batch: int) -> str:
    return f"cmsis_batch{batch}"


def _build_matrix(
    artifacts: tuple[RuntimeArtifact, ...],
    *,
    build_root: Path,
    zephyr_base: Path,
) -> tuple[
    dict[str, dict[int, dict[int, dict[str, int]]]],
    dict[str, dict[str, dict[str, str]]],
    list[list[str]],
]:
    environment = runtime_environment(sys.executable, zephyr_base)
    resources = {
        label: {occupancy: {} for occupancy in PROSPECTIVE_OCCUPANCIES}
        for label in ARTIFACT_LABELS
    }
    images: dict[str, dict[str, dict[str, str]]] = {
        label: {} for label in ARTIFACT_LABELS
    }
    commands: list[list[str]] = []
    for artifact in artifacts:
        spec = artifact.spec
        for occupancy in PROSPECTIVE_OCCUPANCIES:
            for batch in PROSPECTIVE_BATCHES:
                arm_name = _arm_name(batch)
                command = runtime_build_command(
                    python_executable=sys.executable,
                    profile_app=PROFILE_APP,
                    cmsis_conf=CMSIS_CONF,
                    build_root=build_root,
                    artifact_label=spec.label,
                    generated_dir=artifact.generated_dir,
                    arm_name=arm_name,
                    cmsis=True,
                    direct=False,
                    message_batch=batch,
                    neighbors=occupancy,
                    message_operator=spec.message_operator,
                )
                commands.append(command)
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
    return resources, images, commands


def _capture_matrix(
    artifacts: tuple[RuntimeArtifact, ...],
    *,
    board: Any,
    build_root: Path,
    zephyr_base: Path,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    by_label = {artifact.spec.label: artifact for artifact in artifacts}
    environment = runtime_environment(sys.executable, zephyr_base)
    captures: dict[str, Any] = {
        label: {
            occupancy: {batch: [] for batch in PROSPECTIVE_BATCHES}
            for occupancy in PROSPECTIVE_OCCUPANCIES
        }
        for label in ARTIFACT_LABELS
    }
    rows: dict[str, dict[str, Any]] = {label: {} for label in ARTIFACT_LABELS}
    for label, occupancy, batch, replicate in CAPTURE_ORDER:
        artifact = by_label[label]
        directory = runtime_build_dir(
            build_root,
            artifact_label=label,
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
            capture.artifact != label
            or capture.checkpoint_sha256 != artifact.spec.checkpoint_sha256
            or capture.message_operator != artifact.spec.message_operator
            or capture.neighbors != occupancy
            or capture.message_batch != batch
        ):
            raise RuntimeError("flashed image and prospective cell identity disagree")
        captures[label][occupancy][batch].append(capture)
        rows[label][f"n{occupancy}_batch{batch}_{replicate}"] = runtime_capture_row(
            capture, raw_text
        )
    return captures, rows


def run_actual(
    *,
    zephyr_base: Path,
    build_root: Path,
    output_json: Path = OUTPUT_JSON,
) -> dict[str, Any]:
    head, status = LAUNCH_STATE
    if status:
        raise RuntimeError("prospective cost validation requires a clean launch tree")
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed before prospective validation setup")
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

    artifacts = materialize_prospective_artifacts(build_root)
    resources, images, build_commands = _build_matrix(
        artifacts, build_root=build_root, zephyr_base=zephyr_base
    )
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed before prospective board execution")
    captures, capture_rows = _capture_matrix(
        artifacts,
        board=board,
        build_root=build_root,
        zephyr_base=zephyr_base,
    )
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed during prospective board execution")

    summary = summarize_prospective_cost_validation(
        tuple(artifact.spec for artifact in artifacts), captures, resources
    )
    result = {
        "schema": "autorole.message-aware-runtime-operator-cost-validation.v1",
        "audit_id": AUDIT_ID,
        "decision": (
            "GO_AOT_OPERATOR_DESCRIPTION"
            if summary["primary_gate_passed"]
            else "REJECT_OR_INSTRUMENT_OPERATOR_COST_MODEL"
        ),
        "interpretation_boundary": (
            "This prospective node-2 no-RF validation freezes two coefficients and two "
            "new shapes before measurement. It does not implement a compiler or test a "
            "matched AOT/TFLM baseline, task quality, RF, BLE, energy, or a second MCU."
        ),
        "primary_gate": {
            "rule": (
                "All eight cells require positive median/p95 batch-4 savings, no more "
                "than 96 cycles absolute prediction error for either statistic, greater "
                "two-layer than one-layer savings at fixed shape, exact output, batch-2 "
                "brackets within 2%, at most 1 KiB SRAM and 5 KiB Flash growth, and all "
                "profiled steps below 20 ms."
            ),
            "passed": summary["primary_gate_passed"],
        },
        "summary": summary,
        "artifact_roster": [
            {
                **asdict(artifact.spec),
                "generated_dir": str(artifact.generated_dir),
                "weights_header_sha256": artifact.header_sha256,
            }
            for artifact in artifacts
        ],
        "capture_order": [list(row) for row in CAPTURE_ORDER],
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
            "unique_builds": len(build_commands),
            "flash_boots": len(CAPTURE_ORDER),
            "numerical_threads": 1,
            "frozen_model": asdict(FROZEN_COST_MODEL),
            "prospective_shapes": [asdict(shape) for shape in PROSPECTIVE_SHAPES],
            "radio_enabled": False,
            "ppk2_used": False,
            "training": False,
            "task_outcomes_used": False,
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
                    "artifact_labels": list(ARTIFACT_LABELS),
                    "shapes": [asdict(shape) for shape in PROSPECTIVE_SHAPES],
                    "occupancies": list(PROSPECTIVE_OCCUPANCIES),
                    "batches": list(PROSPECTIVE_BATCHES),
                    "frozen_model": asdict(FROZEN_COST_MODEL),
                    "unique_builds": (
                        len(ARTIFACT_LABELS)
                        * len(PROSPECTIVE_OCCUPANCIES)
                        * len(PROSPECTIVE_BATCHES)
                    ),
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
