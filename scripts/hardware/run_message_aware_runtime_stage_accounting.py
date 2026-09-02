#!/usr/bin/env python3
"""Run the bounded nRF52840 in-context runtime stage diagnostic."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any

import serial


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
    openocd_flash_command,
    run_checked,
    runtime_build_command,
    runtime_build_dir,
    runtime_environment,
    runtime_resource_row,
    sha256_path,
)
from autorole.hardware.runtime_dense_decomposition import (  # noqa: E402
    PRIMITIVE_SHAPES,
    whole_operator_observations,
)
from autorole.hardware.runtime_shape_benchmark import (  # noqa: E402
    materialize_runtime_shape_specs,
)
from autorole.hardware.runtime_stage_accounting import (  # noqa: E402
    ARTIFACT_LABELS,
    PROFILE_BATCHES,
    PROFILE_OCCUPANCY,
    PROFILE_SCORED_STEPS,
    PROFILE_WARMUP_STEPS,
    RuntimeStageRun,
    StageArtifactSpec,
    parse_runtime_stage_run,
    summarize_runtime_stage_accounting,
)


AUDIT_ID = "message-aware-runtime-low-perturbation-stage-accounting-v2"
OUTPUT_JSON = ROOT / "outputs/p1r_runtime/message_aware_runtime_stage_accounting_v2.json"
BOARD_MANIFEST = ROOT / "configs/hardware/nrf52840_nodes.yaml"
PROFILE_APP = ROOT / "firmware/nrf52840/runtime_profile"
CMSIS_CONF = ROOT / "firmware/nrf52840/cmsis_nn.conf"
DEFAULT_ZEPHYR_BASE = Path.home() / ".cache/autorole/zephyrproject-3.7/zephyr"
DEFAULT_BUILD_ROOT = Path("/tmp/autorole_message_aware_runtime_stage_accounting")
DEFAULT_OPENOCD_ROOT = Path.home() / ".cache/autorole/openocd/xpack-openocd-0.12.0-7"
NODE_ID = 2
PROBE_SERIAL = "001050247589"
BAUDRATE = 115200
CAPTURE_TIMEOUT_SECONDS = 30.0

FRONTIER_PATH = ROOT / "outputs/p1r_runtime/message_aware_runtime_batch4_frontier_v1.json"
FRONTIER_SHA256 = "c95abfc846b157db232479c75667dcabe6febcc2268c13253632f364aa3ae7ec"
SCHEDULE_PATH = ROOT / "outputs/p1r_runtime/message_aware_runtime_schedule_rule_v1.json"
SCHEDULE_SHA256 = "58feabaafffb896cf800958765f305e4394a30925c0b8f4dd4b93d2c521e2272"
PROSPECTIVE_PATH = ROOT / "outputs/p1r_runtime/message_aware_runtime_operator_cost_validation_v1.json"
PROSPECTIVE_SHA256 = "0de946408356b27131ac0e29de24c8c7e09de94459dedf05dc0a5192fe803b9f"

CAPTURE_ORDER = tuple(
    (label, batch, replicate)
    for label in ARTIFACT_LABELS
    for batch, replicate in ((2, "a"), (4, "target"), (2, "b"))
)


@dataclass(frozen=True)
class RuntimeStageArtifact:
    spec: StageArtifactSpec
    generated_dir: Path
    weights_header_sha256: str


def _safe_json(path: Path, expected_sha256: str) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError(f"unsafe or missing retained input: {path}")
    if sha256_path(path) != expected_sha256:
        raise ValueError(f"retained input SHA-256 changed: {path}")

    def reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key in {path}: {key}")
            result[key] = value
        return result

    return json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=reject_duplicates,
        parse_constant=lambda value: (_ for _ in ()).throw(
            ValueError(f"non-finite JSON value in {path}: {value}")
        ),
    )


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


def _artifact(
    *,
    label: str,
    generated_dir: Path,
    operator: str,
    task_trained: bool,
) -> RuntimeStageArtifact:
    header = generated_dir / "weights_autorole.h"
    if header.is_symlink() or not header.is_file():
        raise ValueError(f"unsafe or missing weights header: {header}")
    text = header.read_text(encoding="utf-8")
    if _header_int(text, "AUTOROLE_EXPORT_HAS_TRAINED_CHECKPOINT") != 1:
        raise ValueError("stage artifacts require checkpoint-bound weights")
    checkpoint = _header_string(text, "AUTOROLE_EXPORT_CHECKPOINT_SHA256")
    fingerprint = _header_string(text, "AUTOROLE_EXPORT_DATA_FINGERPRINT")
    stage = _header_string(text, "AUTOROLE_EXPORT_CHECKPOINT_STAGE")
    synthetic = (
        fingerprint == "synthetic_no_task_data"
        and stage == "deterministic_runtime_shape_benchmark"
    )
    trained = re.fullmatch(r"[0-9a-f]{64}", fingerprint) is not None and stage in {
        "qat",
        "multitask_qat",
    }
    if (task_trained and not trained) or (not task_trained and not synthetic):
        raise ValueError("stage artifact data provenance changed")
    return RuntimeStageArtifact(
        spec=StageArtifactSpec(
            label=label,
            checkpoint_sha256=checkpoint,
            message_operator=operator,
        ),
        generated_dir=generated_dir,
        weights_header_sha256=sha256_path(header),
    )


def materialize_stage_artifacts(build_root: Path) -> tuple[RuntimeStageArtifact, ...]:
    materialized = materialize_runtime_shape_specs(
        build_root / "generated", PRIMITIVE_SHAPES, max_neighbors=PROFILE_OCCUPANCY
    )
    if tuple(row.spec for row in materialized) != PRIMITIVE_SHAPES:
        raise RuntimeError("stage-accounting shape roster changed")
    by_shape = {row.spec.label: row for row in materialized}
    artifacts = []
    for label in ARTIFACT_LABELS:
        if label == "trained_current":
            artifacts.append(
                _artifact(
                    label=label,
                    generated_dir=ROOT / "firmware/nrf52840/generated",
                    operator="two_layer_relu_mean_max",
                    task_trained=True,
                )
            )
            continue
        if label == "trained_trajectory":
            artifacts.append(
                _artifact(
                    label=label,
                    generated_dir=ROOT
                    / "firmware/nrf52840/generated/continuous_role_trajectory_v1",
                    operator="two_layer_relu_mean_max",
                    task_trained=True,
                )
            )
            continue
        one_layer = "one_layer" in label or label.startswith("1layer")
        suffix = label.removeprefix("shape_").removeprefix("one_layer_")
        suffix = suffix.removeprefix("1layer_").removeprefix("2layer_")
        row = by_shape[f"shape_{suffix}"]
        artifacts.append(
            _artifact(
                label=label,
                generated_dir=row.generated_dir,
                operator=(
                    "one_layer_relu_mean_sum"
                    if one_layer
                    else "two_layer_relu_mean_max"
                ),
                task_trained=False,
            )
        )
    result = tuple(artifacts)
    if tuple(row.spec.label for row in result) != ARTIFACT_LABELS:
        raise RuntimeError("stage-accounting artifact order changed")
    return result


def stage_build_dir(build_root: Path, label: str, batch: int) -> Path:
    return runtime_build_dir(
        build_root,
        artifact_label=label,
        arm_name=f"stage_batch{batch}",
        neighbors=PROFILE_OCCUPANCY,
    )


def stage_build_command(
    *, artifact: RuntimeStageArtifact, batch: int, build_root: Path
) -> list[str]:
    if batch not in PROFILE_BATCHES:
        raise ValueError("stage-accounting batch changed")
    command = runtime_build_command(
        python_executable=sys.executable,
        profile_app=PROFILE_APP,
        cmsis_conf=CMSIS_CONF,
        build_root=build_root,
        artifact_label=artifact.spec.label,
        generated_dir=artifact.generated_dir,
        arm_name=f"stage_batch{batch}",
        cmsis=True,
        direct=False,
        message_batch=batch,
        neighbors=PROFILE_OCCUPANCY,
        message_operator=artifact.spec.message_operator,
    )
    command.extend(
        (
            "-DAUTOROLE_RUNTIME_STAGE_PROFILE=1",
            f"-DAUTOROLE_PROFILE_WARMUP_STEPS={PROFILE_WARMUP_STEPS}",
            f"-DAUTOROLE_PROFILE_SCORED_STEPS={PROFILE_SCORED_STEPS}",
        )
    )
    return command


def _capture_stage_profile(
    *,
    serial_port: str,
    flash_command: list[str],
    environment: dict[str, str],
) -> tuple[RuntimeStageRun, str]:
    lines = []
    deadline = time.monotonic() + CAPTURE_TIMEOUT_SECONDS
    with serial.Serial(serial_port, BAUDRATE, timeout=0.1) as port:
        port.reset_input_buffer()
        run_checked(flash_command, root=ROOT, environment=environment)
        while time.monotonic() < deadline:
            raw = port.readline()
            if not raw:
                continue
            line = raw.decode("utf-8", errors="replace").strip()
            if line:
                lines.append(line)
            if line.startswith("ARS DONE "):
                break
        else:
            raise TimeoutError("runtime stage UART capture timed out")
    raw_text = "\n".join(lines) + "\n"
    return parse_runtime_stage_run(raw_text), raw_text


def _capture_row(run: RuntimeStageRun, raw_text: str) -> dict[str, Any]:
    return {
        "runtime": asdict(run.runtime),
        "stage": asdict(run.stage),
        "uart_sha256": hashlib.sha256(raw_text.encode("utf-8")).hexdigest(),
    }


def run_actual(
    *,
    zephyr_base: Path,
    openocd_root: Path,
    build_root: Path,
    output_json: Path = OUTPUT_JSON,
) -> dict[str, Any]:
    head, status = LAUNCH_STATE
    if status:
        raise RuntimeError("stage accounting requires a clean launch tree")
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed before stage-accounting setup")
    if output_json.exists() or output_json.is_symlink():
        raise FileExistsError(f"retained output already exists: {output_json}")
    if not zephyr_base.is_dir():
        raise FileNotFoundError(f"missing Zephyr base: {zephyr_base}")

    retained = {
        "frontier": _safe_json(FRONTIER_PATH, FRONTIER_SHA256),
        "schedule": _safe_json(SCHEDULE_PATH, SCHEDULE_SHA256),
        "prospective": _safe_json(PROSPECTIVE_PATH, PROSPECTIVE_SHA256),
    }
    observations = whole_operator_observations(
        retained["frontier"],
        retained["schedule"],
        retained["prospective"],
        frontier_sha256=FRONTIER_SHA256,
        schedule_sha256=SCHEDULE_SHA256,
        prospective_sha256=PROSPECTIVE_SHA256,
    )
    inventory = discover_boards(BOARD_MANIFEST)
    matches = [board for board in inventory.connected if board.node_id == NODE_ID]
    if len(matches) != 1:
        raise RuntimeError(f"node {NODE_ID} is not uniquely connected")
    board = matches[0]
    if board.probe_serial != PROBE_SERIAL or not board.serial_read_write:
        raise RuntimeError("node2 probe identity or serial permissions changed")

    artifacts = materialize_stage_artifacts(build_root)
    environment = runtime_environment(sys.executable, zephyr_base)
    resources = {label: {} for label in ARTIFACT_LABELS}
    images = {label: {} for label in ARTIFACT_LABELS}
    build_commands = []
    for artifact in artifacts:
        for batch in PROFILE_BATCHES:
            command = stage_build_command(
                artifact=artifact, batch=batch, build_root=build_root
            )
            build_commands.append(command)
            run_checked(command, root=ROOT, environment=environment)
            directory = stage_build_dir(build_root, artifact.spec.label, batch)
            resources[artifact.spec.label][batch] = runtime_resource_row(directory)
            images[artifact.spec.label][f"batch{batch}"] = {
                "build_dir": str(directory),
                "hex_sha256": sha256_path(directory / "zephyr/zephyr.hex"),
            }
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed before stage-accounting execution")

    by_label = {artifact.spec.label: artifact for artifact in artifacts}
    captures = {
        label: {batch: [] for batch in PROFILE_BATCHES}
        for label in ARTIFACT_LABELS
    }
    capture_rows = {label: {} for label in ARTIFACT_LABELS}
    for label, batch, replicate in CAPTURE_ORDER:
        artifact = by_label[label]
        directory = stage_build_dir(build_root, label, batch)
        run, raw_text = _capture_stage_profile(
            serial_port=board.serial_port,
            flash_command=openocd_flash_command(
                hex_path=directory / "zephyr/zephyr.hex",
                openocd_root=openocd_root,
                probe_serial=PROBE_SERIAL,
            ),
            environment=environment,
        )
        if (
            run.runtime.artifact != label
            or run.runtime.checkpoint_sha256 != artifact.spec.checkpoint_sha256
            or run.runtime.message_batch != batch
        ):
            raise RuntimeError("flashed image and stage capture identity disagree")
        captures[label][batch].append(run)
        capture_rows[label][f"batch{batch}_{replicate}"] = _capture_row(
            run, raw_text
        )
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed during stage-accounting execution")

    summary = summarize_runtime_stage_accounting(
        tuple(artifact.spec for artifact in artifacts), captures, observations
    )
    if summary["fused_epilogue_prototype_warranted"]:
        decision = "GO_FUSED_EPILOGUE_PROTOTYPE"
    elif summary["primary_accounting_gate_passed"]:
        decision = "PIVOT_RUNTIME_LOOKUP_NOT_NOVEL"
    else:
        decision = "PIVOT_RUNTIME_STAGE_ACCOUNTING_FAILED"
    result = {
        "schema": "autorole.message-aware-runtime-stage-accounting.v2",
        "audit_id": AUDIT_ID,
        "decision": decision,
        "interpretation_boundary": (
            "This node-2, no-RF profile-only diagnostic instruments the 12 already-"
            "consumed message operators at occupancy six. Because both retained "
            "occupancies eliminate one dense call under B4, the measured stage delta "
            "is compared with all 24 retained occupancy-four/six cells. It opens no "
            "task, shape, training, RF, PPK2, energy or second-MCU outcome."
        ),
        "primary_gate": {
            "passed": summary["primary_accounting_gate_passed"],
            "rule": (
                "Outputs exact; B2 whole-runtime and aggregate brackets within 2%; "
                "component sum, instrumented whole-runtime delta, and every retained "
                "whole-operator median/p95 delta within 96 cycles of aggregate delta."
            ),
        },
        "fusion_gate": {
            "passed": summary["fused_epilogue_prototype_warranted"],
            "rule": (
                "Only after accounting closure, reduction plus finalize must occupy "
                "at least 10% of B4 aggregate median cycles in at least 8/12 labels."
            ),
        },
        "summary": summary,
        "artifact_roster": [
            {
                **asdict(artifact.spec),
                "generated_dir": str(artifact.generated_dir),
                "weights_header_sha256": artifact.weights_header_sha256,
            }
            for artifact in artifacts
        ],
        "capture_order": [list(row) for row in CAPTURE_ORDER],
        "captures": capture_rows,
        "resources": resources,
        "images": images,
        "retained_inputs": {
            "frontier": {"path": str(FRONTIER_PATH), "sha256": FRONTIER_SHA256},
            "schedule": {"path": str(SCHEDULE_PATH), "sha256": SCHEDULE_SHA256},
            "prospective": {
                "path": str(PROSPECTIVE_PATH),
                "sha256": PROSPECTIVE_SHA256,
            },
        },
        "provenance": {
            "git_head": head,
            "git_status_short": list(status),
            "repository_state_verified_before_and_after": True,
            "node_id": board.node_id,
            "probe_serial": board.probe_serial,
            "serial_port": board.serial_port,
            "flash_transport": "openocd_jlink_swd",
            "openocd_root": str(openocd_root),
            "openocd_sha256": sha256_path(openocd_root / "bin/openocd"),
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
            "fresh_task_or_shape_outcomes_opened": False,
        },
    }
    serialized = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed before stage result publication")
    output_json.parent.mkdir(parents=True, exist_ok=True)
    with output_json.open("x", encoding="utf-8") as stream:
        stream.write(serialized)
    return {
        "decision": decision,
        "output": str(output_json),
        "sha256": sha256_path(output_json),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--actual", action="store_true")
    parser.add_argument("--zephyr-base", type=Path, default=DEFAULT_ZEPHYR_BASE)
    parser.add_argument("--openocd-root", type=Path, default=DEFAULT_OPENOCD_ROOT)
    parser.add_argument("--build-root", type=Path, default=DEFAULT_BUILD_ROOT)
    args = parser.parse_args(argv)
    if args.dry_run:
        print(
            json.dumps(
                {
                    "ready": True,
                    "audit_id": AUDIT_ID,
                    "artifact_labels": list(ARTIFACT_LABELS),
                    "occupancy": PROFILE_OCCUPANCY,
                    "batches": list(PROFILE_BATCHES),
                    "unique_builds": len(ARTIFACT_LABELS) * len(PROFILE_BATCHES),
                    "flash_boots": len(CAPTURE_ORDER),
                    "scored_steps_per_boot": PROFILE_SCORED_STEPS,
                    "retained_whole_operator_cells": 24,
                    "writes_output": False,
                    "hardware": False,
                    "radio": False,
                    "ppk2": False,
                    "training": False,
                    "fresh_task_or_shape_outcomes_opened": False,
                },
                sort_keys=True,
            )
        )
        return 0
    print(
        json.dumps(
            run_actual(
                zephyr_base=args.zephyr_base.resolve(),
                openocd_root=args.openocd_root.resolve(),
                build_root=args.build_root.resolve(),
            ),
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
