#!/usr/bin/env python3
"""Archive a Zephyr ELF/HEX pair and its static resource profile."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from autorole.hardware.firmware_report import analyze_firmware
from autorole.train.checkpoints import sha256_file
from autorole.utils.provenance import (
    file_evidence,
    generator_provenance,
    source_snapshot,
    zephyr_build_environment,
)


FIRMWARE_SOURCE_PATHS = (
    "firmware/nrf52840/CMakeLists.txt",
    "firmware/nrf52840/prj_direct_radio.conf",
    "firmware/nrf52840/prj_onchip_temp.conf",
    "firmware/nrf52840/cmsis_nn.conf",
    "firmware/nrf52840/prj.conf",
    "firmware/nrf52840/prj_ota.conf",
    "firmware/nrf52840/include/autorole_config.h",
    "firmware/nrf52840/include/ble_mailbox_codec.h",
    "firmware/nrf52840/include/ble_mailbox_transport.h",
    "firmware/nrf52840/include/debug.h",
    "firmware/nrf52840/include/dense_q7.h",
    "firmware/nrf52840/include/direct_radio_schedule.h",
    "firmware/nrf52840/include/int8_nn.h",
    "firmware/nrf52840/include/int8_nn_contract.h",
    "firmware/nrf52840/include/mailbox.h",
    "firmware/nrf52840/include/ota_smp.h",
    "firmware/nrf52840/include/roles.h",
    "firmware/nrf52840/include/runtime_boot_report.h",
    "firmware/nrf52840/include/runtime_cadence.h",
    "firmware/nrf52840/include/runtime_queue.h",
    "firmware/nrf52840/include/runtime_schedule.h",
    "firmware/nrf52840/include/runtime_telemetry.h",
    "firmware/nrf52840/include/runtime_usb_relay.h",
    "firmware/nrf52840/include/sensor_source.h",
    "firmware/nrf52840/include/sensor_source_quantize.h",
    "firmware/nrf52840/src/debug.cpp",
    "firmware/nrf52840/src/ble_mailbox_codec.cpp",
    "firmware/nrf52840/src/ble_mailbox_transport.cpp",
    "firmware/nrf52840/src/dense_q7.cpp",
    "firmware/nrf52840/src/direct_radio_schedule.cpp",
    "firmware/nrf52840/src/int8_nn.cpp",
    "firmware/nrf52840/src/mailbox.cpp",
    "firmware/nrf52840/src/main.cpp",
    "firmware/nrf52840/src/ota_smp.cpp",
    "firmware/nrf52840/src/roles.cpp",
    "firmware/nrf52840/src/runtime_boot_report.cpp",
    "firmware/nrf52840/src/runtime_cadence.cpp",
    "firmware/nrf52840/src/runtime_queue.cpp",
    "firmware/nrf52840/src/runtime_schedule.cpp",
    "firmware/nrf52840/src/runtime_telemetry.cpp",
    "firmware/nrf52840/src/runtime_usb_relay.cpp",
    "firmware/nrf52840/src/sensor_source.cpp",
)
REPORT_SOURCE_PATHS = (
    "scripts/hardware/profile_firmware.py",
    "src/autorole/hardware/firmware_report.py",
    "src/autorole/utils/provenance.py",
)
BUILD_INPUT_PATHS = {
    "cmake_cache": Path("CMakeCache.txt"),
    "kconfig": Path("zephyr/.config"),
    "devicetree": Path("zephyr/zephyr.dts"),
}
_NUMERIC_MACRO_RE = re.compile(
    r"^#define\s+(AUTOROLE_[A-Z0-9_]+)\s+(-?\d+)\s*$", re.MULTILINE
)
_STRING_MACRO_RE = re.compile(
    r'^#define\s+(AUTOROLE_[A-Z0-9_]+)\s+"([^"]*)"\s*$', re.MULTILINE
)


def _cmake_cache_values(path: Path) -> dict[str, str]:
    values = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        key_and_type, separator, value = raw_line.partition("=")
        if not separator or ":" not in key_and_type:
            continue
        key, _ = key_and_type.split(":", 1)
        if key == "BOARD" or key == "ZEPHYR_BASE" or key.startswith("AUTOROLE_"):
            values[key] = value
    return dict(sorted(values.items()))


def _is_within(path: Path, directory: Path) -> bool:
    return path == directory or directory in path.parents


def _kernel_contract(values: dict[str, str]) -> dict[str, object]:
    flags = {}
    for name in ("AUTOROLE_USE_CMSIS_NN", "AUTOROLE_USE_DIRECT_DSP"):
        value = values.get(name)
        if value not in {"0", "1"}:
            raise ValueError(f"CMake cache has invalid {name}")
        flags[name] = value == "1"
    if all(flags.values()):
        raise ValueError("CMSIS-NN and direct DSP cannot both be enabled")
    kernel = (
        "cmsis_s8_s32_tile"
        if flags["AUTOROLE_USE_CMSIS_NN"]
        else "direct_smlad_q7"
        if flags["AUTOROLE_USE_DIRECT_DSP"]
        else "scalar_q7"
    )
    try:
        tile = int(values["AUTOROLE_CMSIS_OUTPUT_TILE"])
        batch = int(values["AUTOROLE_CMSIS_MESSAGE_BATCH"])
    except (KeyError, ValueError) as error:
        raise ValueError("CMake cache lacks valid CMSIS tile/batch values") from error
    if tile <= 0 or batch <= 0:
        raise ValueError("CMSIS tile and message batch must be positive")
    return {
        "kernel": kernel,
        "use_cmsis_nn": flags["AUTOROLE_USE_CMSIS_NN"],
        "use_direct_dsp": flags["AUTOROLE_USE_DIRECT_DSP"],
        "cmsis_output_tile": tile,
        "cmsis_message_batch": batch,
    }


def _header_export_contract(path: Path) -> dict[str, object]:
    text = path.read_text(encoding="utf-8")
    numeric = dict(_NUMERIC_MACRO_RE.findall(text))
    strings = dict(_STRING_MACRO_RE.findall(text))
    try:
        trained = int(numeric["AUTOROLE_EXPORT_HAS_TRAINED_CHECKPOINT"])
        checkpoint_sha256 = strings["AUTOROLE_EXPORT_CHECKPOINT_SHA256"]
        data_fingerprint = strings["AUTOROLE_EXPORT_DATA_FINGERPRINT"]
        checkpoint_stage = strings["AUTOROLE_EXPORT_CHECKPOINT_STAGE"]
    except (KeyError, ValueError) as error:
        raise ValueError("weights header lacks complete export provenance") from error
    if trained not in {0, 1}:
        raise ValueError("weights header has invalid trained-checkpoint marker")
    if trained and (
        len(checkpoint_sha256) != 64
        or any(character not in "0123456789abcdef" for character in checkpoint_sha256)
    ):
        raise ValueError("trained weights header has invalid checkpoint SHA-256")
    if not trained and checkpoint_sha256 != "untrained":
        raise ValueError("untrained weights header has inconsistent checkpoint identity")
    return {
        "has_trained_checkpoint": bool(trained),
        "checkpoint_sha256": checkpoint_sha256,
        "data_fingerprint": data_fingerprint,
        "checkpoint_stage": checkpoint_stage,
    }


def _check_build_freshness(build_dir: Path) -> dict[str, object]:
    result = subprocess.run(
        ["ninja", "-n"],
        cwd=build_dir,
        capture_output=True,
        text=True,
        check=False,
    )
    output = "\n".join(part.strip() for part in (result.stdout, result.stderr) if part.strip())
    if result.returncode != 0 or "no work to do" not in output.lower():
        raise ValueError("Zephyr build is stale; rebuild it before archiving")
    return {"command": ["ninja", "-n"], "returncode": 0, "output": output}


def _copy_atomic(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f".{destination.name}.", dir=destination.parent, delete=False
        ) as handle:
            temporary = Path(handle.name)
        shutil.copy2(source, temporary)
        temporary.replace(destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _write_atomic(destination: Path, text: str) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f".{destination.name}.", dir=destination.parent, delete=False
        ) as handle:
            temporary = Path(handle.name)
            handle.write(text.encode("utf-8"))
        temporary.replace(destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument(
        "--kernel",
        choices=("scalar_q7", "direct_smlad_q7", "cmsis_s8_s32_tile"),
        required=True,
    )
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--weights-header", type=Path)
    parser.add_argument(
        "--replace",
        action="store_true",
        help="replace an existing report and archived files after collision checks",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    plan = {
        "build_dir": str(args.build_dir),
        "artifact_dir": str(args.artifact_dir),
        "out": str(args.out),
        "label": args.label,
        "kernel": args.kernel,
        "checkpoint": None if args.checkpoint is None else str(args.checkpoint),
        "weights_header": (
            None if args.weights_header is None else str(args.weights_header)
        ),
        "replace": args.replace,
    }
    if args.dry_run:
        print(json.dumps({**plan, "dry_run": True}, indent=2, sort_keys=True))
        return

    source_elf = args.build_dir / "zephyr" / "zephyr.elf"
    source_hex = args.build_dir / "zephyr" / "zephyr.hex"
    if not source_elf.is_file() or not source_hex.is_file():
        parser.error("build directory lacks zephyr.elf or zephyr.hex")
    for optional in (args.checkpoint, args.weights_header):
        if optional is not None and not optional.is_file():
            parser.error(f"evidence file does not exist: {optional}")

    build_inputs = {
        name: args.build_dir / relative
        for name, relative in BUILD_INPUT_PATHS.items()
    }
    missing_inputs = [str(path) for path in build_inputs.values() if not path.is_file()]
    if missing_inputs:
        parser.error(f"build directory lacks provenance inputs: {', '.join(missing_inputs)}")

    artifact_dir = args.artifact_dir.resolve()
    out_path = args.out.resolve()
    if _is_within(out_path, artifact_dir):
        parser.error("--out must be outside --artifact-dir to protect firmware artifacts")
    archived_elf = artifact_dir / "zephyr.elf"
    archived_hex = artifact_dir / "zephyr.hex"
    archived_header = artifact_dir / "weights_autorole.h"
    archived_inputs = {
        name: artifact_dir / "build_inputs" / relative.name
        for name, relative in BUILD_INPUT_PATHS.items()
    }
    cmake_values = _cmake_cache_values(build_inputs["cmake_cache"])
    zephyr_base = Path(cmake_values.get("ZEPHYR_BASE", ""))
    if not zephyr_base.is_dir():
        parser.error("CMake cache lacks a valid ZEPHYR_BASE")
    generated_dir = Path(cmake_values.get("AUTOROLE_GENERATED_DIR", ""))
    if not generated_dir.is_absolute():
        generated_dir = args.build_dir / generated_dir
    actual_header = (generated_dir / "weights_autorole.h").resolve()
    if not actual_header.is_file():
        parser.error("CMake build lacks its actual weights_autorole.h")
    if (
        args.weights_header is not None
        and args.weights_header.resolve() != actual_header
    ):
        parser.error("--weights-header disagrees with AUTOROLE_GENERATED_DIR")
    try:
        export_contract = _header_export_contract(actual_header)
    except ValueError as error:
        parser.error(str(error))
    if export_contract["has_trained_checkpoint"]:
        if args.checkpoint is None:
            parser.error("trained weights header requires --checkpoint evidence")
        if sha256_file(args.checkpoint) != export_contract["checkpoint_sha256"]:
            parser.error("--checkpoint SHA-256 disagrees with the weights header")
    elif args.checkpoint is not None:
        parser.error("untrained weights header cannot be paired with --checkpoint")

    sources = {
        source_elf.resolve(),
        source_hex.resolve(),
        actual_header,
        *(path.resolve() for path in build_inputs.values()),
        *(path.resolve() for path in (args.checkpoint,) if path is not None),
    }
    destinations = {
        archived_elf,
        archived_hex,
        archived_header,
        out_path,
        *archived_inputs.values(),
    }
    if sources & destinations or len(destinations) != 4 + len(archived_inputs):
        parser.error(
            "source, firmware artifacts, build inputs, and report must be distinct"
        )
    existing = sorted(str(path) for path in destinations if path.exists())
    if existing and not args.replace:
        parser.error(
            "refusing to overwrite existing profile outputs without --replace: "
            + ", ".join(existing)
        )
    try:
        kernel_contract = _kernel_contract(cmake_values)
    except ValueError as error:
        parser.error(str(error))
    if args.kernel != kernel_contract["kernel"]:
        parser.error(
            f"--kernel {args.kernel} disagrees with CMake build "
            f"{kernel_contract['kernel']}"
        )
    try:
        build_freshness = _check_build_freshness(args.build_dir)
    except ValueError as error:
        parser.error(str(error))

    resources = analyze_firmware(args.build_dir)
    _copy_atomic(source_elf, archived_elf)
    _copy_atomic(source_hex, archived_hex)
    _copy_atomic(actual_header, archived_header)
    for name, source in build_inputs.items():
        _copy_atomic(source, archived_inputs[name])
    resources["elf"] = str(archived_elf.resolve())
    report = {
        "schema": "autorole.firmware-static-profile.v1",
        "dry_run": False,
        "label": args.label,
        "kernel": args.kernel,
        "build_directory_retention": "caller_managed_not_archived",
        "resources": resources,
        "artifacts": {
            "diagnostic_elf": file_evidence(
                archived_elf,
                purpose="section_symbol_and_stack_diagnostics",
                reproducible=False,
            ),
            "firmware_image": file_evidence(
                archived_hex,
                purpose="flashable_firmware_identity",
                reproducible=True,
            ),
        },
        "checkpoint": (
            None
            if args.checkpoint is None
            else file_evidence(args.checkpoint, purpose="qat_checkpoint")
        ),
        "weights_header": file_evidence(
            archived_header,
            purpose="quantized_weights_c_header",
            reproducible=True,
        ),
        "export_contract": export_contract,
        "build_contract": cmake_values,
        "kernel_contract": kernel_contract,
        "build_freshness": build_freshness,
        "build_inputs": {
            name: file_evidence(
                path,
                purpose=f"zephyr_{name}",
                reproducible=name != "cmake_cache",
            )
            for name, path in sorted(archived_inputs.items())
        },
        "build_source_snapshot": source_snapshot(ROOT, FIRMWARE_SOURCE_PATHS),
        "report_generator_source_snapshot": source_snapshot(
            ROOT, REPORT_SOURCE_PATHS
        ),
        "build_environment": zephyr_build_environment(zephyr_base),
        "generator": generator_provenance(ROOT, Path(__file__)),
        "limitations": [
            "static profile is not board boot, latency, energy, or runtime stack evidence",
            "compiler stack frames are per function rather than whole-call-chain high-water",
            "the caller-managed build directory is not archived by this report",
        ],
    }
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    _write_atomic(out_path, rendered)
    print(rendered, end="")


if __name__ == "__main__":
    main()
