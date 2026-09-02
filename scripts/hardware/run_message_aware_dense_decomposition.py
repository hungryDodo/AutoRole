#!/usr/bin/env python3
"""Run the bounded nRF52840 dense-primitive composition diagnostic."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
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
    run_checked,
    runtime_environment,
    runtime_resource_row,
    sha256_path,
)
from autorole.hardware.runtime_dense_decomposition import (  # noqa: E402
    PRIMITIVE_BATCHES,
    PRIMITIVE_SHAPES,
    DensePrimitiveCapture,
    DensePrimitiveSpec,
    dense_primitive_specs,
    parse_dense_primitive_capture,
    summarize_dense_primitive_decomposition,
    whole_operator_observations,
)
from autorole.hardware.runtime_shape_benchmark import (  # noqa: E402
    materialize_runtime_shape_specs,
)


AUDIT_ID = "message-aware-runtime-dense-primitive-decomposition-v1"
OUTPUT_JSON = ROOT / "outputs/p1r_runtime/message_aware_runtime_dense_decomposition_v1.json"
BOARD_MANIFEST = ROOT / "configs/hardware/nrf52840_nodes.yaml"
PROFILE_APP = ROOT / "firmware/nrf52840/dense_profile"
CMSIS_CONF = ROOT / "firmware/nrf52840/cmsis_nn.conf"
DEFAULT_ZEPHYR_BASE = Path.home() / ".cache/autorole/zephyrproject-3.7/zephyr"
DEFAULT_BUILD_ROOT = Path("/tmp/autorole_message_aware_dense_decomposition")
NODE_ID = 2
PROBE_SERIAL = "001050247589"
BAUDRATE = 115200
CAPTURE_TIMEOUT_SECONDS = 30.0
DEFAULT_OPENOCD_ROOT = Path.home() / ".cache/autorole/openocd/xpack-openocd-0.12.0-7"

FRONTIER_PATH = ROOT / "outputs/p1r_runtime/message_aware_runtime_batch4_frontier_v1.json"
FRONTIER_SHA256 = "c95abfc846b157db232479c75667dcabe6febcc2268c13253632f364aa3ae7ec"
SCHEDULE_PATH = ROOT / "outputs/p1r_runtime/message_aware_runtime_schedule_rule_v1.json"
SCHEDULE_SHA256 = "58feabaafffb896cf800958765f305e4394a30925c0b8f4dd4b93d2c521e2272"
PROSPECTIVE_PATH = ROOT / "outputs/p1r_runtime/message_aware_runtime_operator_cost_validation_v1.json"
PROSPECTIVE_SHA256 = "0de946408356b27131ac0e29de24c8c7e09de94459dedf05dc0a5192fe803b9f"


@dataclass(frozen=True)
class RuntimePrimitiveArtifact:
    spec: DensePrimitiveSpec
    generated_dir: Path
    weights_header_sha256: str


CAPTURE_ORDER = tuple(
    (f"dense_{shape.label.removeprefix('shape_')}_l{layer}", batch, replicate)
    for shape in PRIMITIVE_SHAPES
    for layer in (0, 2)
    for batch, replicate in ((2, "a"), (4, "target"), (2, "b"))
)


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


def _header_string(text: str, name: str) -> str:
    prefix = f'#define {name} "'
    rows = [line for line in text.splitlines() if line.startswith(prefix)]
    if len(rows) != 1 or not rows[0].endswith('"'):
        raise ValueError(f"weights header is missing {name}")
    return rows[0][len(prefix) : -1]


def materialize_primitive_artifacts(
    build_root: Path,
) -> tuple[RuntimePrimitiveArtifact, ...]:
    shapes = materialize_runtime_shape_specs(
        build_root / "generated", PRIMITIVE_SHAPES, max_neighbors=6
    )
    if tuple(row.spec for row in shapes) != PRIMITIVE_SHAPES:
        raise RuntimeError("materialized primitive shape roster changed")
    by_shape = {row.spec.label: row for row in shapes}
    specs = dense_primitive_specs(
        {row.spec.label: row.checkpoint_sha256 for row in shapes}
    )
    artifacts = []
    for spec in specs:
        row = by_shape[spec.shape_label]
        header = row.generated_dir / "weights_autorole.h"
        if header.is_symlink() or not header.is_file():
            raise ValueError(f"unsafe or missing weights header: {header}")
        text = header.read_text(encoding="utf-8")
        if (
            _header_string(text, "AUTOROLE_EXPORT_DATA_FINGERPRINT")
            != "synthetic_no_task_data"
            or _header_string(text, "AUTOROLE_EXPORT_CHECKPOINT_STAGE")
            != "deterministic_runtime_shape_benchmark"
        ):
            raise ValueError("dense primitive shape has unexpected provenance")
        artifacts.append(
            RuntimePrimitiveArtifact(
                spec=spec,
                generated_dir=row.generated_dir,
                weights_header_sha256=row.header_sha256,
            )
        )
    return tuple(artifacts)


def dense_build_dir(build_root: Path, label: str, batch: int) -> Path:
    return build_root / f"{label}_batch{batch}"


def dense_build_command(
    *,
    artifact: RuntimePrimitiveArtifact,
    batch: int,
    build_root: Path,
) -> list[str]:
    if batch not in PRIMITIVE_BATCHES:
        raise ValueError("dense primitive batch changed")
    return [
        sys.executable,
        "-m",
        "west",
        "build",
        "-p",
        "always",
        "-b",
        "nrf52840dk/nrf52840",
        str(PROFILE_APP),
        "--build-dir",
        str(dense_build_dir(build_root, artifact.spec.label, batch)),
        "--",
        "-DAUTOROLE_DENSE_PROFILE=1",
        f"-DAUTOROLE_GENERATED_DIR={artifact.generated_dir}",
        f"-DAUTOROLE_PROFILE_ARTIFACT_LABEL={artifact.spec.label}",
        f"-DAUTOROLE_DENSE_PROFILE_LAYER={artifact.spec.layer_index}",
        "-DAUTOROLE_PROFILE_WARMUP_STEPS=64",
        "-DAUTOROLE_PROFILE_SCORED_STEPS=2048",
        f"-DAUTOROLE_CMSIS_MESSAGE_BATCH={batch}",
        "-DAUTOROLE_CMSIS_OUTPUT_TILE=64",
        f"-DEXTRA_CONF_FILE={CMSIS_CONF}",
    ]


def _capture_dense_profile(
    *,
    serial_port: str,
    flash_command: list[str],
    environment: dict[str, str],
) -> tuple[DensePrimitiveCapture, str]:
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
            if line.startswith("ADP DONE "):
                break
        else:
            raise TimeoutError("dense primitive UART capture timed out")
    raw_text = "\n".join(lines) + "\n"
    return parse_dense_primitive_capture(raw_text), raw_text


def openocd_flash_command(
    *, hex_path: Path, openocd_root: Path, probe_serial: str
) -> list[str]:
    if hex_path.is_symlink() or not hex_path.is_file():
        raise FileNotFoundError(f"unsafe or missing firmware image: {hex_path}")
    executable = openocd_root / "bin/openocd"
    scripts = openocd_root / "openocd/scripts"
    if executable.is_symlink() or not executable.is_file() or not scripts.is_dir():
        raise FileNotFoundError(f"unsafe or missing OpenOCD installation: {openocd_root}")
    return [
        str(executable),
        "-s",
        str(scripts),
        "-f",
        "interface/jlink.cfg",
        "-c",
        "transport select swd",
        "-c",
        f"adapter serial {probe_serial}",
        "-f",
        "target/nordic/nrf52.cfg",
        "-c",
        f"init; reset halt; program {hex_path.resolve()} verify reset exit",
    ]


def _capture_row(capture: DensePrimitiveCapture, raw_text: str) -> dict[str, Any]:
    return {
        **asdict(capture),
        "summary": capture.summary(),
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
        raise RuntimeError("dense decomposition requires a clean launch tree")
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed before dense decomposition setup")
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

    artifacts = materialize_primitive_artifacts(build_root)
    environment = runtime_environment(sys.executable, zephyr_base)
    resources = {artifact.spec.label: {} for artifact in artifacts}
    images = {artifact.spec.label: {} for artifact in artifacts}
    build_commands = []
    for artifact in artifacts:
        for batch in PRIMITIVE_BATCHES:
            command = dense_build_command(
                artifact=artifact, batch=batch, build_root=build_root
            )
            build_commands.append(command)
            run_checked(command, root=ROOT, environment=environment)
            directory = dense_build_dir(build_root, artifact.spec.label, batch)
            resources[artifact.spec.label][batch] = runtime_resource_row(directory)
            images[artifact.spec.label][f"batch{batch}"] = {
                "build_dir": str(directory),
                "hex_sha256": sha256_path(directory / "zephyr/zephyr.hex"),
            }
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed before dense primitive execution")

    by_label = {artifact.spec.label: artifact for artifact in artifacts}
    captures: dict[int, dict[str, list[DensePrimitiveCapture]]] = {
        batch: {artifact.spec.label: [] for artifact in artifacts}
        for batch in PRIMITIVE_BATCHES
    }
    capture_rows = {artifact.spec.label: {} for artifact in artifacts}
    for label, batch, replicate in CAPTURE_ORDER:
        artifact = by_label[label]
        directory = dense_build_dir(build_root, label, batch)
        capture, raw_text = _capture_dense_profile(
            serial_port=board.serial_port,
            flash_command=openocd_flash_command(
                hex_path=directory / "zephyr/zephyr.hex",
                openocd_root=openocd_root,
                probe_serial=PROBE_SERIAL,
            ),
            environment=environment,
        )
        if (
            capture.artifact != label
            or capture.checkpoint_sha256 != artifact.spec.checkpoint_sha256
            or capture.layer_index != artifact.spec.layer_index
            or capture.input_dim != artifact.spec.input_dim
            or capture.output_dim != artifact.spec.output_dim
            or capture.schedule_rows != batch
        ):
            raise RuntimeError("flashed image and dense primitive identity disagree")
        captures[batch][label].append(capture)
        capture_rows[label][f"batch{batch}_{replicate}"] = _capture_row(
            capture, raw_text
        )
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed during dense primitive execution")

    summary = summarize_dense_primitive_decomposition(
        tuple(artifact.spec for artifact in artifacts), captures, observations
    )
    cmsis_source = (
        zephyr_base.parent
        / "modules/lib/cmsis-nn/Source/NNSupportFunctions/arm_nn_mat_mult_nt_t_s8_s32.c"
    )
    result = {
        "schema": "autorole.message-aware-runtime-dense-decomposition.v1",
        "audit_id": AUDIT_ID,
        "decision": (
            "GO_FREEZE_KERNEL_TAIL_DESCRIPTOR"
            if summary["primary_gate_passed"]
            else "REJECT_PRIMITIVE_COMPOSITION"
        ),
        "interpretation_boundary": (
            "This node-2 no-RF diagnostic profiles two batch-2 calls versus one "
            "batch-4 call for ten already-consumed dense layer positions, then composes "
            "those deltas against 24 retained whole-operator cells. The two trained "
            "operators deliberately use the initialized current-shape primitive as a "
            "dimension-matched weight-transfer check. It opens no new task or shape "
            "outcome and is not a compiler, energy or cross-MCU result."
        ),
        "primary_gate": {
            "passed": summary["primary_gate_passed"],
            "rule": (
                "Every primitive bracket must be exact, stable and have positive median/p95 "
                "savings; summed primitive savings must reproduce median and p95 savings "
                "within 96 cycles in all 24 consumed whole-operator cells."
            ),
        },
        "summary": summary,
        "primitive_roster": [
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
            "cmsis_dense_source": str(cmsis_source),
            "cmsis_dense_source_sha256": sha256_path(cmsis_source),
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
        raise RuntimeError("repository changed before dense result publication")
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
    parser.add_argument("--openocd-root", type=Path, default=DEFAULT_OPENOCD_ROOT)
    parser.add_argument("--build-root", type=Path, default=DEFAULT_BUILD_ROOT)
    args = parser.parse_args(argv)
    if args.dry_run:
        print(
            json.dumps(
                {
                    "ready": True,
                    "audit_id": AUDIT_ID,
                    "primitive_shapes": [asdict(shape) for shape in PRIMITIVE_SHAPES],
                    "primitive_labels": [row[0] for row in CAPTURE_ORDER[::3]],
                    "batches": list(PRIMITIVE_BATCHES),
                    "whole_operator_cells": 24,
                    "unique_builds": len(CAPTURE_ORDER) // 3 * 2,
                    "flash_boots": len(CAPTURE_ORDER),
                    "scored_steps_per_boot": 2048,
                    "retained_input_sha256": [
                        FRONTIER_SHA256,
                        SCHEDULE_SHA256,
                        PROSPECTIVE_SHA256,
                    ],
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
