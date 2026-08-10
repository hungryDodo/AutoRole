#!/usr/bin/env python3
"""Build and publish a hash-bound nRF52840 marker power-profile image."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from autorole.hardware.power_profile_build import (
    ResourceModelEvidence,
    load_resource_model_evidence,
    publish_power_profile_artifact,
)


def _zephyr_paths() -> tuple[Path, Path]:
    zephyr = Path(
        os.environ.get(
            "ZEPHYR_BASE", Path.home() / ".cache/autorole/zephyrproject-3.7/zephyr"
        )
    ).resolve()
    sdk = Path(
        os.environ.get(
            "ZEPHYR_SDK_INSTALL_DIR", Path.home() / ".cache/autorole/zephyr-sdk-0.16.8"
        )
    ).resolve()
    return zephyr, sdk


def _command(
    args: argparse.Namespace,
    zephyr: Path,
    model_evidence: ResourceModelEvidence | None,
) -> list[str]:
    marker_config = ROOT / "firmware/nrf52840/power_profile/marker.conf"
    command = [
        "uv",
        "run",
        "west",
        "-z",
        str(zephyr),
        "build",
        "-p",
        "always",
        "-b",
        args.board,
        str(ROOT / "firmware/nrf52840/power_profile"),
        "--build-dir",
        str(args.build_dir.resolve()),
        "--",
        "-DAUTOROLE_PROFILE_POWER=1",
        f"-DAUTOROLE_POWER_ROLE_SECONDS={args.role_seconds}",
        f"-DAUTOROLE_POWER_BATCH_REPEATS={args.batch_repeats}",
        "-DAUTOROLE_POWER_GPIO_MARKERS=1",
        "-DAUTOROLE_POWER_UART_MARKERS=0",
        f"-DEXTRA_CONF_FILE={marker_config}",
    ]
    if model_evidence is None:
        return command
    use_cmsis = model_evidence.kernel == "cmsis_s8_s32_tile"
    use_direct = model_evidence.kernel == "direct_smlad_q7"
    effective_tile = model_evidence.cmsis_output_tile or 64
    if use_cmsis or use_direct:
        command[-1] = (
            f"-DEXTRA_CONF_FILE={marker_config};{ROOT / 'firmware/nrf52840/cmsis_nn.conf'}"
        )
    command.extend(
        [
            f"-DAUTOROLE_GENERATED_DIR={model_evidence.generated_dir}",
            "-DCMAKE_CXX_FLAGS="
            f"-DAUTOROLE_USE_CMSIS_NN={int(use_cmsis)} "
            f"-DAUTOROLE_USE_DIRECT_DSP={int(use_direct)} "
            f"-DAUTOROLE_CMSIS_OUTPUT_TILE={effective_tile} "
            f"-DAUTOROLE_CMSIS_MESSAGE_BATCH={model_evidence.cmsis_message_batch}",
        ]
    )
    return command


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--board", default="nrf52840dk/nrf52840")
    parser.add_argument("--role-seconds", type=int, default=30)
    parser.add_argument("--batch-repeats", type=int, default=256)
    parser.add_argument(
        "--build-dir", type=Path, default=Path("/tmp/autorole-power-marker-batch256")
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("artifacts/firmware/power_profile_marker_batch256"),
    )
    parser.add_argument(
        "--resource-report",
        type=Path,
        help="Capacity resource report containing the exact QAT artifact to profile.",
    )
    parser.add_argument(
        "--artifact-identity",
        help="Exact artifact identity SHA-256 selected from --resource-report.",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        if args.role_seconds <= 0 or args.batch_repeats <= 0:
            raise ValueError("role-seconds and batch-repeats must be positive")
        if (args.resource_report is None) != (args.artifact_identity is None):
            raise ValueError(
                "--resource-report and --artifact-identity must be provided together"
            )
        model_evidence = (
            None
            if args.resource_report is None
            else load_resource_model_evidence(
                args.resource_report, str(args.artifact_identity)
            )
        )
        zephyr, sdk = _zephyr_paths()
        command = _command(args, zephyr, model_evidence)
        plan = {
            "schema": "autorole.power-profile-build-plan",
            "schema_version": 1,
            "board": args.board,
            "build_dir": str(args.build_dir.resolve()),
            "out_dir": str(args.out_dir.resolve()),
            "operator_batch_repeats": args.batch_repeats,
            "role_seconds": args.role_seconds,
            "gpio_markers_enabled": True,
            "uart_markers_enabled": False,
            "logging_enabled": False,
            "model_evidence": (
                None if model_evidence is None else model_evidence.plan_dict()
            ),
            "command": command,
        }
        if args.dry_run:
            print(json.dumps(plan, indent=2, sort_keys=True))
            return
        if args.out_dir.exists():
            raise FileExistsError(f"artifact output already exists: {args.out_dir.resolve()}")
        if not zephyr.is_dir() or not sdk.is_dir():
            raise FileNotFoundError("cached Zephyr base or SDK is missing")
        environment = os.environ.copy()
        environment.update(
            ZEPHYR_BASE=str(zephyr),
            ZEPHYR_SDK_INSTALL_DIR=str(sdk),
            ZEPHYR_TOOLCHAIN_VARIANT="zephyr",
        )
        sdk_host_bin = sdk / "sysroots/x86_64-pokysdk-linux/usr/bin"
        environment["PATH"] = f"{sdk_host_bin}:{environment.get('PATH', '')}"
        subprocess.run(command, cwd=ROOT, env=environment, check=True)
        hex_path = args.build_dir.resolve() / "zephyr/zephyr.hex"
        manifest_path, manifest = publish_power_profile_artifact(
            hex_path,
            args.out_dir,
            repeats=args.batch_repeats,
            role_seconds=args.role_seconds,
            model_evidence=model_evidence,
        )
        print(
            json.dumps(
                {
                    **plan,
                    "manifest": str(manifest_path),
                    "firmware_sha256": manifest["firmware_sha256"],
                },
                indent=2,
                sort_keys=True,
            )
        )
    except (FileExistsError, FileNotFoundError, OSError, subprocess.CalledProcessError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
