#!/usr/bin/env python3
"""Run the held-out nRF52840 message-batch schedule-rule validation."""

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
from autorole.hardware.runtime_schedule_rule import (  # noqa: E402
    ScheduleArtifactSpec,
    VALIDATION_BATCHES,
    VALIDATION_OCCUPANCIES,
    summarize_schedule_rule_validation,
)
from autorole.hardware.runtime_shape_benchmark import (  # noqa: E402
    SHAPES,
    materialize_runtime_shapes,
)


AUDIT_ID = "message-aware-runtime-schedule-rule-validation-v1"
OUTPUT_JSON = ROOT / "outputs/p1r_runtime/message_aware_runtime_schedule_rule_v1.json"
BOARD_MANIFEST = ROOT / "configs/hardware/nrf52840_nodes.yaml"
PROFILE_APP = ROOT / "firmware/nrf52840/runtime_profile"
CMSIS_CONF = ROOT / "firmware/nrf52840/cmsis_nn.conf"
DEFAULT_ZEPHYR_BASE = Path.home() / ".cache/autorole/zephyrproject-3.7/zephyr"
DEFAULT_BUILD_ROOT = Path("/tmp/autorole_message_aware_schedule_rule")
NODE_ID = 2
PROBE_SERIAL = "001050247589"
BAUDRATE = 115200
CAPTURE_TIMEOUT_SECONDS = 30.0


ARTIFACT_LABELS = (
    "one_layer_small",
    "one_layer_current",
    "one_layer_wide",
    "trained_current",
    "trained_trajectory",
)
CAPTURE_ORDER = tuple(
    (label, occupancy, batch, replicate)
    for label in ARTIFACT_LABELS
    for occupancy in VALIDATION_OCCUPANCIES
    for batch, replicate in ((2, "a"), (4, "target"), (2, "b"))
)


@dataclass(frozen=True)
class RuntimeArtifact:
    spec: ScheduleArtifactSpec
    generated_dir: Path


def _header_int(text: str, name: str) -> int:
    match = re.search(rf"^#define {re.escape(name)} ([0-9]+)$", text, re.MULTILINE)
    if match is None:
        raise ValueError(f"weights header is missing {name}")
    return int(match.group(1))


def _header_checkpoint(text: str) -> str:
    match = re.search(
        r'^#define AUTOROLE_EXPORT_CHECKPOINT_SHA256 "([0-9a-f]{64})"$',
        text,
        re.MULTILINE,
    )
    if match is None:
        raise ValueError("weights header is missing a canonical checkpoint SHA-256")
    return match.group(1)


def _header_string(text: str, name: str) -> str:
    match = re.search(
        rf'^#define {re.escape(name)} "([^"\n]+)"$', text, re.MULTILINE
    )
    if match is None:
        raise ValueError(f"weights header is missing {name}")
    return match.group(1)


def _runtime_artifact(
    *,
    label: str,
    generated_dir: Path,
    message_operator: str,
    task_trained: bool,
) -> RuntimeArtifact:
    header = generated_dir / "weights_autorole.h"
    if header.is_symlink() or not header.is_file():
        raise ValueError(f"unsafe or missing weights header: {header}")
    text = header.read_text(encoding="utf-8")
    if _header_int(text, "AUTOROLE_EXPORT_HAS_TRAINED_CHECKPOINT") != 1:
        raise ValueError("schedule-rule artifacts require checkpoint-bound weights")
    fingerprint = _header_string(text, "AUTOROLE_EXPORT_DATA_FINGERPRINT")
    stage = _header_string(text, "AUTOROLE_EXPORT_CHECKPOINT_STAGE")
    synthetic_identity = (
        fingerprint == "synthetic_no_task_data"
        and stage == "deterministic_runtime_shape_benchmark"
    )
    trained_identity = (
        re.fullmatch(r"[0-9a-f]{64}", fingerprint) is not None
        and stage in {"qat", "multitask_qat"}
    )
    if (not task_trained and not synthetic_identity) or (
        task_trained and not trained_identity
    ):
        raise ValueError("weights header data/stage identity disagrees with roster")
    return RuntimeArtifact(
        spec=ScheduleArtifactSpec(
            label=label,
            checkpoint_sha256=_header_checkpoint(text),
            message_operator=message_operator,
            message_input_dim=(
                _header_int(text, "AUTOROLE_MESSAGE_DIM")
                + _header_int(text, "AUTOROLE_META_DIM")
            ),
            message_embed_dim=_header_int(text, "AUTOROLE_MSG_EMBED_DIM"),
            task_trained=task_trained,
        ),
        generated_dir=generated_dir,
    )


def materialize_validation_artifacts(build_root: Path) -> tuple[RuntimeArtifact, ...]:
    shapes = materialize_runtime_shapes(build_root / "generated")
    if tuple(shape.spec for shape in shapes) != SHAPES:
        raise RuntimeError("materialized shape roster changed")
    one_layer = tuple(
        _runtime_artifact(
            label=f"one_layer_{shape.spec.label.removeprefix('shape_')}",
            generated_dir=shape.generated_dir,
            message_operator="one_layer_relu_mean_sum",
            task_trained=False,
        )
        for shape in shapes
    )
    trained = (
        _runtime_artifact(
            label="trained_current",
            generated_dir=ROOT / "firmware/nrf52840/generated",
            message_operator="two_layer_relu_mean_max",
            task_trained=True,
        ),
        _runtime_artifact(
            label="trained_trajectory",
            generated_dir=(
                ROOT / "firmware/nrf52840/generated/continuous_role_trajectory_v1"
            ),
            message_operator="two_layer_relu_mean_max",
            task_trained=True,
        ),
    )
    artifacts = one_layer + trained
    if tuple(artifact.spec.label for artifact in artifacts) != ARTIFACT_LABELS:
        raise RuntimeError("schedule-rule artifact order changed")
    return artifacts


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
        raise RuntimeError("schedule-rule actual requires a clean launch tree")
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed before schedule-rule setup")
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

    artifacts = materialize_validation_artifacts(build_root)
    by_label = {artifact.spec.label: artifact for artifact in artifacts}
    environment = runtime_environment(sys.executable, zephyr_base)
    resources: dict[str, dict[int, dict[int, dict[str, int]]]] = {
        label: {occupancy: {} for occupancy in VALIDATION_OCCUPANCIES}
        for label in ARTIFACT_LABELS
    }
    images: dict[str, dict[str, dict[str, str]]] = {
        label: {} for label in ARTIFACT_LABELS
    }
    build_commands: list[list[str]] = []
    for artifact in artifacts:
        spec = artifact.spec
        for occupancy in VALIDATION_OCCUPANCIES:
            for batch in VALIDATION_BATCHES:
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
        raise RuntimeError("repository changed before schedule-rule board execution")

    captures: dict[str, dict[int, dict[int, list[Any]]]] = {
        label: {
            occupancy: {batch: [] for batch in VALIDATION_BATCHES}
            for occupancy in VALIDATION_OCCUPANCIES
        }
        for label in ARTIFACT_LABELS
    }
    capture_rows: dict[str, dict[str, Any]] = {
        label: {} for label in ARTIFACT_LABELS
    }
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
            raise RuntimeError("flashed image and schedule-rule cell identity disagree")
        captures[label][occupancy][batch].append(capture)
        capture_rows[label][f"n{occupancy}_batch{batch}_{replicate}"] = (
            runtime_capture_row(capture, raw_text)
        )
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed during schedule-rule execution")

    summary = summarize_schedule_rule_validation(
        tuple(artifact.spec for artifact in artifacts), captures, resources
    )
    result = {
        "schema": "autorole.message-aware-runtime-schedule-rule.v1",
        "audit_id": AUDIT_ID,
        "decision": (
            "GO_AOT_LOWERING_IMPLEMENTATION"
            if summary["primary_gate_passed"]
            else "REWORK_OR_NARROW_SCHEDULE_RULE"
        ),
        "interpretation_boundary": (
            "This no-RF validation freezes a rule fitted on earlier initialized "
            "two-layer cells and evaluates it on a different operator plus two tracked "
            "trained artifacts. It does not implement a compiler or test task quality, "
            "RF, BLE, energy, a second MCU, or a general runtime workload."
        ),
        "primary_gate": {
            "rule": (
                "Every selected batch-4 cell must improve median and p95 cycles by at "
                "least 2%; every rejected batch-4 cell must leave less than 2% median "
                "and p95 benefit. All outputs must be exact, batch-2 brackets within "
                "2%, the conservative RAM estimate must cover actual static growth, "
                "batch-4 RAM delta at most 1 KiB, Flash delta at most 5 KiB, and every "
                "step below 20 ms."
            ),
            "passed": summary["primary_gate_passed"],
        },
        "summary": summary,
        "artifact_roster": [
            {
                **asdict(artifact.spec),
                "generated_dir": str(artifact.generated_dir),
                "weights_header_sha256": sha256_path(
                    artifact.generated_dir / "weights_autorole.h"
                ),
            }
            for artifact in artifacts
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
            "unique_builds": len(build_commands),
            "flash_boots": len(CAPTURE_ORDER),
            "numerical_threads": 1,
            "radio_enabled": False,
            "ppk2_used": False,
            "training": False,
            "task_outcomes_used_by_rule": False,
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
                    "occupancies": list(VALIDATION_OCCUPANCIES),
                    "batches": list(VALIDATION_BATCHES),
                    "unique_builds": (
                        len(ARTIFACT_LABELS)
                        * len(VALIDATION_OCCUPANCIES)
                        * len(VALIDATION_BATCHES)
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
