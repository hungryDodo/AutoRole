from __future__ import annotations

from dataclasses import asdict
import hashlib
import os
from pathlib import Path
import subprocess
import time
from typing import Any, Callable

import serial

from autorole.hardware.firmware_report import analyze_firmware
from autorole.hardware.runtime_profile import (
    RuntimeProfileCapture,
    parse_runtime_profile_capture,
)


def sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def runtime_environment(python_executable: str, zephyr_base: Path) -> dict[str, str]:
    environment = os.environ.copy()
    environment["ZEPHYR_BASE"] = str(zephyr_base)
    environment["PATH"] = (
        str(Path(python_executable).parent)
        + os.pathsep
        + environment.get("PATH", "")
    )
    return environment


def runtime_build_dir(
    build_root: Path,
    *,
    artifact_label: str,
    arm_name: str,
    neighbors: int,
) -> Path:
    return build_root / f"{artifact_label}_n{neighbors}_{arm_name}"


def runtime_build_command(
    *,
    python_executable: str,
    profile_app: Path,
    cmsis_conf: Path,
    build_root: Path,
    artifact_label: str,
    generated_dir: Path,
    arm_name: str,
    cmsis: bool,
    direct: bool,
    message_batch: int,
    neighbors: int,
    message_operator: str = "two_layer_relu_mean_max",
) -> list[str]:
    if cmsis and direct:
        raise ValueError("CMSIS and direct kernels are mutually exclusive")
    if message_batch <= 0 or neighbors <= 0:
        raise ValueError("message batch and neighbors must be positive")
    operator_values = {
        "two_layer_relu_mean_max": 0,
        "one_layer_relu_mean_sum": 1,
    }
    if message_operator not in operator_values:
        raise ValueError("unsupported runtime message operator")
    command = [
        python_executable,
        "-m",
        "west",
        "build",
        "-p",
        "always",
        "-b",
        "nrf52840dk/nrf52840",
        str(profile_app),
        "--build-dir",
        str(
            runtime_build_dir(
                build_root,
                artifact_label=artifact_label,
                arm_name=arm_name,
                neighbors=neighbors,
            )
        ),
        "--",
        "-DAUTOROLE_RUNTIME_PROFILE=1",
        f"-DAUTOROLE_GENERATED_DIR={generated_dir}",
        f"-DAUTOROLE_PROFILE_ARTIFACT_LABEL={artifact_label}",
        f"-DAUTOROLE_PROFILE_NEIGHBORS={neighbors}",
        f"-DAUTOROLE_USE_CMSIS_NN={int(cmsis)}",
        f"-DAUTOROLE_USE_DIRECT_DSP={int(direct)}",
        "-DAUTOROLE_CMSIS_OUTPUT_TILE=64",
        f"-DAUTOROLE_CMSIS_MESSAGE_BATCH={message_batch}",
        "-DAUTOROLE_RUNTIME_PROFILE_ONE_LAYER_MAP_REDUCE="
        f"{operator_values[message_operator]}",
    ]
    if cmsis or direct:
        command.append(f"-DEXTRA_CONF_FILE={cmsis_conf}")
    return command


def runtime_flash_command(
    *,
    python_executable: str,
    build_dir: Path,
    zephyr_base: Path,
    probe_serial: str,
) -> list[str]:
    return [
        python_executable,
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
        probe_serial,
    ]


def openocd_flash_command(
    *, hex_path: Path, openocd_root: Path, probe_serial: str
) -> list[str]:
    if hex_path.is_symlink() or not hex_path.is_file():
        raise FileNotFoundError(f"unsafe or missing firmware image: {hex_path}")
    executable = openocd_root / "bin/openocd"
    scripts = openocd_root / "openocd/scripts"
    if executable.is_symlink() or not executable.is_file() or not scripts.is_dir():
        raise FileNotFoundError(
            f"unsafe or missing OpenOCD installation: {openocd_root}"
        )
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


def run_checked(
    command: list[str],
    *,
    root: Path,
    environment: dict[str, str],
) -> None:
    result = subprocess.run(
        command,
        cwd=root,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode:
        detail = (result.stdout + "\n" + result.stderr)[-8000:]
        raise RuntimeError(f"command failed ({result.returncode}): {command}\n{detail}")


def capture_runtime_profile(
    *,
    serial_port: str,
    baudrate: int,
    flash_command: list[str],
    root: Path,
    environment: dict[str, str],
    timeout_seconds: float,
    serial_factory: Callable[..., Any] = serial.Serial,
    command_runner: Callable[..., None] = run_checked,
) -> tuple[RuntimeProfileCapture, str]:
    lines: list[str] = []
    deadline = time.monotonic() + timeout_seconds
    with serial_factory(serial_port, baudrate, timeout=0.1) as port:
        port.reset_input_buffer()
        command_runner(flash_command, root=root, environment=environment)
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


def runtime_resource_row(build_dir: Path) -> dict[str, int]:
    report = analyze_firmware(build_dir)
    return {
        "flash_bytes": int(report["flash"]["used_bytes"]),
        "static_ram_bytes": int(report["ram"]["static_used_bytes"]),
    }


def runtime_capture_row(
    capture: RuntimeProfileCapture,
    raw_text: str,
) -> dict[str, Any]:
    return {
        **asdict(capture),
        "summary": capture.summary(),
        "uart_sha256": hashlib.sha256(raw_text.encode("utf-8")).hexdigest(),
    }


__all__ = [
    "capture_runtime_profile",
    "openocd_flash_command",
    "run_checked",
    "runtime_build_command",
    "runtime_build_dir",
    "runtime_capture_row",
    "runtime_environment",
    "runtime_flash_command",
    "runtime_resource_row",
    "sha256_path",
]
