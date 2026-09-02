#!/usr/bin/env python3
"""Run the bounded two-artifact nRF52840 message-batch runtime pilot."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Callable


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

import serial  # noqa: E402

from autorole.hardware.firmware_report import analyze_firmware  # noqa: E402
from autorole.hardware.inventory import discover_boards  # noqa: E402
from autorole.hardware.runtime_profile import (  # noqa: E402
    RuntimeProfileCapture,
    parse_runtime_profile_capture,
    summarize_runtime_artifact,
)


PILOT_ID = "message-aware-runtime-two-artifact-pilot-v1"
OUTPUT_JSON = ROOT / "outputs/p1r_runtime/message_aware_runtime_two_artifact_pilot_v1.json"
BOARD_MANIFEST = ROOT / "configs/hardware/nrf52840_nodes.yaml"
PROFILE_APP = ROOT / "firmware/nrf52840/runtime_profile"
CMSIS_CONF = ROOT / "firmware/nrf52840/cmsis_nn.conf"
DEFAULT_ZEPHYR_BASE = Path.home() / ".cache/autorole/zephyrproject-3.7/zephyr"
DEFAULT_BUILD_ROOT = Path("/tmp/autorole_message_aware_runtime_pilot")
NODE_ID = 2
PROBE_SERIAL = "001050247589"
BAUDRATE = 115200
CAPTURE_TIMEOUT_SECONDS = 30.0


@dataclass(frozen=True)
class ArtifactSpec:
    label: str
    generated_dir: Path
    capture_order: tuple[str, ...]


@dataclass(frozen=True)
class ArmSpec:
    name: str
    cmsis: bool
    direct: bool
    message_batch: int


ARTIFACTS = (
    ArtifactSpec(
        label="current_q7",
        generated_dir=ROOT / "firmware/nrf52840/generated",
        capture_order=(
            "cmsis_batch1",
            "cmsis_batch2",
            "cmsis_batch2",
            "cmsis_batch1",
            "scalar",
            "direct",
        ),
    ),
    ArtifactSpec(
        label="trajectory_q7",
        generated_dir=(
            ROOT / "firmware/nrf52840/generated/continuous_role_trajectory_v1"
        ),
        capture_order=(
            "direct",
            "scalar",
            "cmsis_batch2",
            "cmsis_batch1",
            "cmsis_batch1",
            "cmsis_batch2",
        ),
    ),
)
ARMS = (
    ArmSpec("scalar", cmsis=False, direct=False, message_batch=1),
    ArmSpec("direct", cmsis=False, direct=True, message_batch=1),
    ArmSpec("cmsis_batch1", cmsis=True, direct=False, message_batch=1),
    ArmSpec("cmsis_batch2", cmsis=True, direct=False, message_batch=2),
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _environment(zephyr_base: Path) -> dict[str, str]:
    environment = os.environ.copy()
    environment["ZEPHYR_BASE"] = str(zephyr_base)
    environment["PATH"] = str(Path(sys.executable).resolve().parent) + os.pathsep + environment.get("PATH", "")
    return environment


def _build_dir(build_root: Path, artifact: ArtifactSpec, arm: ArmSpec) -> Path:
    return build_root / f"{artifact.label}_{arm.name}"


def _build_command(
    build_root: Path,
    artifact: ArtifactSpec,
    arm: ArmSpec,
) -> list[str]:
    command = [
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
        str(_build_dir(build_root, artifact, arm)),
        "--",
        "-DAUTOROLE_RUNTIME_PROFILE=1",
        f"-DAUTOROLE_GENERATED_DIR={artifact.generated_dir}",
        f"-DAUTOROLE_PROFILE_ARTIFACT_LABEL={artifact.label}",
        f"-DAUTOROLE_USE_CMSIS_NN={int(arm.cmsis)}",
        f"-DAUTOROLE_USE_DIRECT_DSP={int(arm.direct)}",
        "-DAUTOROLE_CMSIS_OUTPUT_TILE=64",
        f"-DAUTOROLE_CMSIS_MESSAGE_BATCH={arm.message_batch}",
    ]
    if arm.cmsis or arm.direct:
        command.append(f"-DEXTRA_CONF_FILE={CMSIS_CONF}")
    return command


def _flash_command(build_dir: Path, zephyr_base: Path) -> list[str]:
    return [
        sys.executable,
        "-m",
        "west",
        "-z",
        str(zephyr_base),
        "flash",
        "--build-dir",
        str(build_dir),
        "--runner",
        "jlink",
        "--dev-id",
        PROBE_SERIAL,
    ]


def _run_checked(command: list[str], *, environment: dict[str, str]) -> None:
    result = subprocess.run(
        command,
        cwd=ROOT,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode:
        detail = (result.stdout + "\n" + result.stderr)[-8000:]
        raise RuntimeError(f"command failed ({result.returncode}): {command}\n{detail}")


def _capture_profile(
    *,
    serial_port: str,
    flash_command: list[str],
    environment: dict[str, str],
    serial_factory: Callable[..., Any] = serial.Serial,
    run_checked: Callable[..., None] = _run_checked,
    timeout_seconds: float = CAPTURE_TIMEOUT_SECONDS,
) -> tuple[RuntimeProfileCapture, str]:
    lines: list[str] = []
    deadline = time.monotonic() + timeout_seconds
    with serial_factory(serial_port, BAUDRATE, timeout=0.1) as port:
        port.reset_input_buffer()
        run_checked(flash_command, environment=environment)
        while time.monotonic() < deadline:
            raw = port.readline()
            if not raw:
                continue
            line = raw.decode("utf-8", errors="replace").strip()
            if line:
                lines.append(line)
            if line.startswith("ARP DONE "):
                break
        else:
            raise TimeoutError("runtime profile UART capture timed out")
    raw_text = "\n".join(lines) + "\n"
    return parse_runtime_profile_capture(raw_text), raw_text


def _resource_row(build_dir: Path) -> dict[str, int]:
    report = analyze_firmware(build_dir)
    return {
        "flash_bytes": int(report["flash"]["used_bytes"]),
        "static_ram_bytes": int(report["ram"]["static_used_bytes"]),
    }


def _capture_row(capture: RuntimeProfileCapture, raw_text: str) -> dict[str, Any]:
    return {
        **asdict(capture),
        "summary": capture.summary(),
        "uart_sha256": hashlib.sha256(raw_text.encode("utf-8")).hexdigest(),
    }


def run_actual(
    *,
    zephyr_base: Path,
    build_root: Path,
    output_json: Path = OUTPUT_JSON,
) -> dict[str, Any]:
    head, status = LAUNCH_STATE
    if status:
        raise RuntimeError("runtime pilot actual requires a clean launch tree")
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed before runtime pilot setup")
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
    environment = _environment(zephyr_base)

    arm_by_name = {arm.name: arm for arm in ARMS}
    resources: dict[str, dict[str, dict[str, int]]] = {}
    images: dict[str, dict[str, dict[str, str]]] = {}
    build_commands: list[list[str]] = []
    for artifact in ARTIFACTS:
        resources[artifact.label] = {}
        images[artifact.label] = {}
        for arm in ARMS:
            command = _build_command(build_root, artifact, arm)
            build_commands.append(command)
            _run_checked(command, environment=environment)
            directory = _build_dir(build_root, artifact, arm)
            resources[artifact.label][arm.name] = _resource_row(directory)
            hex_path = directory / "zephyr/zephyr.hex"
            images[artifact.label][arm.name] = {
                "hex_sha256": _sha256(hex_path),
                "build_dir": str(directory),
            }
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed before runtime pilot board execution")

    artifact_rows: list[dict[str, Any]] = []
    for artifact in ARTIFACTS:
        grouped: dict[str, list[RuntimeProfileCapture]] = {
            arm.name: [] for arm in ARMS
        }
        raw_rows: dict[str, list[dict[str, Any]]] = {
            arm.name: [] for arm in ARMS
        }
        for arm_name in artifact.capture_order:
            arm = arm_by_name[arm_name]
            capture, raw_text = _capture_profile(
                serial_port=board.serial_port,
                flash_command=_flash_command(
                    _build_dir(build_root, artifact, arm), zephyr_base
                ),
                environment=environment,
            )
            if capture.artifact != artifact.label:
                raise RuntimeError("flashed image and runtime artifact label disagree")
            grouped[arm_name].append(capture)
            raw_rows[arm_name].append(_capture_row(capture, raw_text))
        summary = summarize_runtime_artifact(grouped, resources[artifact.label])
        artifact_rows.append(
            {
                **summary,
                "capture_order": list(artifact.capture_order),
                "captures": raw_rows,
                "images": images[artifact.label],
            }
        )
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed during runtime pilot execution")

    overall_pass = all(row["primary_gate_passed"] for row in artifact_rows)
    result = {
        "schema": "autorole.message-aware-runtime-pilot.v1",
        "pilot_id": PILOT_ID,
        "decision": (
            "GO_MESSAGE_AWARE_RUNTIME_SUCCESSOR"
            if overall_pass
            else "CLOSE_TESTED_MESSAGE_BATCH_ROUTE"
        ),
        "interpretation_boundary": (
            "This no-RF board pilot tests deterministic int8 runtime latency and static "
            "image resources for one message batching implementation. It is not BLE, "
            "energy, task-quality, or general-runtime evidence."
        ),
        "primary_gate": {
            "rule": (
                "Both independent trained artifacts must preserve exact outputs, improve "
                "pooled median and nearest-rank p95 cycles by at least 5%, keep paired "
                "boot medians within 2%, add at most 1024 B static RAM and 5120 B Flash, "
                "and keep every measured step below 20 ms."
            ),
            "passed": overall_pass,
        },
        "artifacts": artifact_rows,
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
            "flash_boots": sum(len(spec.capture_order) for spec in ARTIFACTS),
            "radio_enabled": False,
            "ppk2_used": False,
            "training": False,
        },
    }
    serialized = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    output_json.parent.mkdir(parents=True, exist_ok=True)
    with output_json.open("x", encoding="utf-8") as stream:
        stream.write(serialized)
    return {
        "decision": result["decision"],
        "output": str(output_json),
        "sha256": _sha256(output_json),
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
                    "pilot_id": PILOT_ID,
                    "artifacts": [spec.label for spec in ARTIFACTS],
                    "arms": [arm.name for arm in ARMS],
                    "flash_boots": sum(len(spec.capture_order) for spec in ARTIFACTS),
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
