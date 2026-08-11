#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from autorole.graph.topology import named_topology
from autorole.hardware.inventory import discover_boards
from autorole.hardware.firmware_report import analyze_firmware
from autorole.hardware.relay import SerialRelay, route_table
from autorole.hardware.smoke_acceptance import all_nodes_ready, normal_scenario_passed


DEFAULT_MANIFEST = ROOT / "configs/hardware/nrf52840_nodes.yaml"
DEFAULT_BUILD_ROOT = Path("/tmp/autorole_board_farm")
DEFAULT_OPENOCD_ROOT = Path.home() / ".cache/autorole/openocd/xpack-openocd-0.12.0-7"
DEFAULT_GENERATED_DIR = ROOT / "firmware/nrf52840/generated"
MODEL_MACROS = (
    "SENSOR_DIM",
    "HIDDEN_DIM",
    "MESSAGE_DIM",
    "TASK_DIM",
    "META_DIM",
    "SENSOR_EMBED_DIM",
    "MSG_EMBED_DIM",
    "STATE_DEPTH",
    "ROLE_COUNT",
    "MAX_NEIGHBORS",
)


def _west_prefix() -> list[str]:
    command = ["west"]
    zephyr_base = os.environ.get("ZEPHYR_BASE")
    if zephyr_base:
        command.extend(["-z", zephyr_base])
    return command


def _west_cwd() -> Path:
    zephyr_base = os.environ.get("ZEPHYR_BASE")
    return Path(zephyr_base).resolve().parent if zephyr_base else ROOT


def _inventory(args):
    return discover_boards(args.manifest, args.by_id, args.block_by_id)


def _selected_boards(inventory, node_ids):
    if not node_ids:
        return inventory.connected
    requested = set(node_ids)
    selected = tuple(board for board in inventory.connected if board.node_id in requested)
    missing = requested - {board.node_id for board in selected}
    if missing:
        raise ValueError(f"requested node IDs are not connected: {sorted(missing)}")
    return selected


def identity_pattern(node_id: int) -> str:
    pairs = ("12", "13", "14", "23", "24")
    if node_id < 0 or node_id >= len(pairs):
        raise ValueError(f"identity LED pattern only supports node IDs 0..4, got {node_id}")
    return pairs[node_id]


def _generated_model_definitions(generated_dir: Path) -> list[str]:
    header = generated_dir / "weights_autorole.h"
    if not header.is_file():
        raise FileNotFoundError(f"missing exported model header: {header}")
    text = header.read_text(encoding="utf-8")
    values = dict(
        re.findall(r"^#define AUTOROLE_([A-Z0-9_]+)\s+(-?\d+)\s*$", text, re.MULTILINE)
    )
    values.setdefault("STATE_DEPTH", "2")
    missing = [name for name in MODEL_MACROS if name not in values]
    if missing:
        raise ValueError(f"exported model header lacks dimensions: {missing}")
    return [f"-DAUTOROLE_{name}={values[name]}" for name in MODEL_MACROS]


def command_discover(args) -> int:
    inventory = _inventory(args)
    print(json.dumps(inventory.as_dict(), indent=2, sort_keys=True))
    required = args.require_count if args.require_count is not None else inventory.expected_count
    return 0 if len(inventory.connected) >= required else 2


def _build_command(
    node_id: int,
    build_root: Path,
    telemetry: int = 1,
    base_period_ms: int = 20,
    identify_leds: bool = False,
    inference_stride: int = 1,
    generated_dir: Path = DEFAULT_GENERATED_DIR,
    use_cmsis_nn: bool = False,
    cmsis_output_tile: int = 64,
    cmsis_message_batch: int = 1,
    use_direct_dsp: bool = False,
) -> list[str]:
    if use_cmsis_nn and use_direct_dsp:
        raise ValueError("CMSIS-NN and direct DSP kernels are mutually exclusive")
    if inference_stride <= 0:
        raise ValueError("inference stride must be positive")
    command = _west_prefix() + [
        "build",
        "-p",
        "always",
        "-b",
        "nrf52840dk/nrf52840",
        str(ROOT / "firmware/nrf52840"),
        "--build-dir",
        str((build_root / f"node_{node_id}").resolve()),
        "--",
        f"-DAUTOROLE_NODE_ID={node_id}",
        f"-DAUTOROLE_DEBUG_LEDS={1 if identify_leds else 0}",
        f"-DAUTOROLE_IDENTIFY_LEDS={1 if identify_leds else 0}",
        f"-DAUTOROLE_TELEMETRY={telemetry}",
        "-DAUTOROLE_USB_RELAY=1",
        f"-DAUTOROLE_BASE_PERIOD_MS={base_period_ms}",
        f"-DAUTOROLE_INFERENCE_STRIDE={inference_stride}",
        f"-DAUTOROLE_GENERATED_DIR={generated_dir.resolve()}",
        f"-DAUTOROLE_USE_CMSIS_NN={1 if use_cmsis_nn else 0}",
        f"-DAUTOROLE_CMSIS_OUTPUT_TILE={cmsis_output_tile}",
        f"-DAUTOROLE_CMSIS_MESSAGE_BATCH={cmsis_message_batch}",
        f"-DAUTOROLE_USE_DIRECT_DSP={1 if use_direct_dsp else 0}",
        *_generated_model_definitions(generated_dir),
    ]
    if use_cmsis_nn or use_direct_dsp:
        command.append(
            f"-DEXTRA_CONF_FILE={ROOT / 'firmware/nrf52840/cmsis_nn.conf'}"
        )
    return command


def _openocd_command(board, hex_path: Path, args) -> list[str]:
    root = args.openocd_root.resolve()
    executable = root / "bin/openocd"
    commands = "init; "
    if args.recover:
        commands += "nrf52_recover; "
    commands += "reset halt; program /firmware/zephyr.hex verify reset exit"
    openocd_args = [
        "/openocd/bin/openocd" if args.docker_image else str(executable),
        "-s",
        "/openocd/openocd/scripts" if args.docker_image else str(root / "openocd/scripts"),
        "-f",
        "interface/jlink.cfg",
        "-c",
        "transport select swd",
        "-c",
        f"adapter serial {board.probe_serial}",
        "-f",
        "target/nordic/nrf52.cfg",
        "-c",
        commands if args.docker_image else commands.replace("/firmware/zephyr.hex", str(hex_path.resolve())),
    ]
    if not args.docker_image:
        return openocd_args
    return [
        "docker",
        "run",
        "--rm",
        "--privileged",
        "-v",
        f"{root}:/openocd:ro",
        "-v",
        f"{hex_path.resolve().parent}:/firmware:ro",
        args.docker_image,
        *openocd_args,
    ]


def _resource_summary(report: dict) -> dict:
    return {
        "flash_bytes": report["flash"]["used_bytes"],
        "flash_percent": report["flash"]["percent"],
        "static_ram_bytes": report["ram"]["static_used_bytes"],
        "static_ram_percent": report["ram"]["percent"],
        "exported_parameter_bytes": report["exported_parameters"]["bytes"],
    }


def command_build(args) -> int:
    inventory = _inventory(args)
    if not inventory.connected:
        print("error: no configured boards are connected", file=sys.stderr)
        return 2
    try:
        boards = _selected_boards(inventory, args.node_id)
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    for board in boards:
        command = _build_command(
            board.node_id,
            args.build_root,
            args.telemetry,
            args.base_period_ms,
            args.identify_leds,
            args.inference_stride,
            args.generated_dir,
            args.cmsis_nn,
            args.cmsis_output_tile,
            args.cmsis_message_batch,
            args.direct_dsp,
        )
        row = {"node_id": board.node_id, "command": command}
        if args.identify_leds:
            row["identity"] = {
                "led_pair": identity_pattern(board.node_id),
                "period_ms": 1000,
                "on_ms": 200,
            }
        print(json.dumps(row))
        if not args.dry_run:
            subprocess.run(command, cwd=_west_cwd(), check=True)
            resources = analyze_firmware(
                (args.build_root / f"node_{board.node_id}").resolve()
            )
            print(json.dumps({"node_id": board.node_id, "resources": _resource_summary(resources)}))
    return 0


def command_flash(args) -> int:
    inventory = _inventory(args)
    if not inventory.connected:
        print("error: no configured boards are connected", file=sys.stderr)
        return 2
    try:
        boards = _selected_boards(inventory, args.node_id)
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    for board in boards:
        build_dir = args.build_root / f"node_{board.node_id}"
        hex_path = build_dir / "zephyr/zephyr.hex"
        if not args.dry_run and not hex_path.exists():
            print(f"error: missing build artifact: {hex_path}", file=sys.stderr)
            return 2
        command = _west_prefix() + [
            "flash",
            "--build-dir",
            str(build_dir),
            "--runner",
            "jlink",
            "--dev-id",
            board.probe_serial,
        ]
        method = args.method
        if method == "auto":
            method = "openocd" if (args.openocd_root / "bin/openocd").is_file() else "west"
        if method == "msd":
            if board.mass_storage_mount is None or not board.mass_storage_writable:
                print(f"error: node {board.node_id} has no writable J-Link mass-storage mount", file=sys.stderr)
                return 2
            destination = Path(board.mass_storage_mount) / f"autorole-node-{board.node_id}.hex"
            print(json.dumps({"node_id": board.node_id, "probe_serial": board.probe_serial, "method": method, "source": str(hex_path), "destination": str(destination)}))
            if not args.dry_run:
                with hex_path.open("rb") as source, destination.open("wb") as target:
                    shutil.copyfileobj(source, target)
                    target.flush()
                    os.fsync(target.fileno())
                time.sleep(args.settle_seconds)
                failures = list(Path(board.mass_storage_mount).glob("FAIL*.TXT"))
                if failures:
                    print(f"error: J-Link MSD reported failure for node {board.node_id}: {failures[0].read_text(errors='replace')}", file=sys.stderr)
                    return 2
        elif method == "openocd":
            if not (args.openocd_root / "bin/openocd").is_file():
                print(f"error: missing OpenOCD executable under {args.openocd_root}", file=sys.stderr)
                return 2
            command = _openocd_command(board, hex_path, args)
            print(json.dumps({"node_id": board.node_id, "probe_serial": board.probe_serial, "method": method, "recover": args.recover, "command": command}))
            if not args.dry_run:
                subprocess.run(command, cwd=ROOT, check=True)
        else:
            print(json.dumps({"node_id": board.node_id, "probe_serial": board.probe_serial, "method": method, "command": command}))
            if not args.dry_run:
                subprocess.run(command, cwd=_west_cwd(), check=True)
    return 0


def command_topology(args) -> int:
    kinds = ("line", "star", "ring", "mesh", "random_connected") if args.topology == "all" else (args.topology,)
    for kind in kinds:
        topology = named_topology(args.nodes, kind, max(args.nodes - 1, 1), args.seed)
        print(json.dumps({"topology": kind, "routes": route_table(topology)}, sort_keys=True))
    return 0


def command_relay(args) -> int:
    inventory = _inventory(args)
    if args.dry_run:
        topology = named_topology(args.nodes, args.topology, max(args.nodes - 1, 1), args.seed)
        print(json.dumps({"topology": args.topology, "nodes": args.nodes, "routes": route_table(topology)}, sort_keys=True))
        return 0
    if len(inventory.connected) != args.nodes:
        print(f"error: relay requested {args.nodes} nodes but discovered {len(inventory.connected)}", file=sys.stderr)
        return 2
    if not all(board.serial_read_write for board in inventory.connected):
        print("error: one or more serial ports lack read/write permission", file=sys.stderr)
        return 2
    topology = named_topology(args.nodes, args.topology, max(args.nodes - 1, 1), args.seed)
    relay = SerialRelay(
        inventory.connected,
        topology,
        drop_probability=args.drop_probability,
        delay_ms=args.delay_ms,
        seed=args.seed,
    )
    if args.log_file is not None:
        args.log_file.parent.mkdir(parents=True, exist_ok=True)
    log_file = args.log_file.open("a", encoding="utf-8") if args.log_file is not None else None
    try:
        def sink(line: str) -> None:
            print(line)
            if log_file is not None:
                log_file.write(line + "\n")
                log_file.flush()

        stats = relay.run(
            args.duration,
            log_sink=sink,
            disconnect_node=args.disconnect_node,
            recover_after_s=args.recover_after,
        )
    finally:
        if log_file is not None:
            log_file.close()
    if stats["tx_packets"] == 0:
        print("error: no complete AR1 TX packets observed", file=sys.stderr)
        return 3
    if stats["scheduled_deliveries"] > 0 and stats["delivered_packets"] == 0:
        print("error: relay scheduled packets but delivered none", file=sys.stderr)
        return 3
    return 0


def command_smoke(args) -> int:
    inventory = _inventory(args)
    if len(inventory.connected) != args.nodes:
        print(f"error: smoke requested {args.nodes} nodes but discovered {len(inventory.connected)}", file=sys.stderr)
        return 2
    if not all(board.serial_read_write for board in inventory.connected):
        print("error: one or more serial ports lack read/write permission", file=sys.stderr)
        return 2

    args.log_file.parent.mkdir(parents=True, exist_ok=True)
    results = []
    failures = []
    with args.log_file.open("w", encoding="utf-8") as log_file:
        def sink(line: str) -> None:
            print(line)
            log_file.write(line + "\n")
            log_file.flush()

        for index, kind in enumerate(("line", "star", "ring", "mesh", "random_connected")):
            sink(json.dumps({"event": "scenario_start", "scenario": kind, "nodes": args.nodes}))
            topology = named_topology(args.nodes, kind, max(args.nodes - 1, 1), args.seed)
            relay = SerialRelay(inventory.connected, topology, seed=args.seed + index)
            stats = relay.run(args.duration, log_sink=sink)
            passed = normal_scenario_passed(stats, topology)
            results.append({"scenario": kind, "passed": passed, "stats": stats})
            if not passed:
                failures.append(kind)

        topology = named_topology(args.nodes, "random_connected", max(args.nodes - 1, 1), args.seed)
        sink(json.dumps({"event": "scenario_start", "scenario": "loss_100_percent", "nodes": args.nodes}))
        loss_stats = SerialRelay(
            inventory.connected,
            topology,
            drop_probability=1.0,
            seed=args.seed,
        ).run(args.fault_duration, log_sink=sink)
        loss_passed = all_nodes_ready(loss_stats, args.nodes) and loss_stats["tx_packets"] > 0 and loss_stats["dropped_packets"] > 0 and loss_stats["delivered_packets"] == 0
        results.append({"scenario": "loss_100_percent", "passed": loss_passed, "stats": loss_stats})
        if not loss_passed:
            failures.append("loss_100_percent")

        disconnected_node = args.nodes - 1
        sink(json.dumps({"event": "scenario_start", "scenario": "delay_disconnect_recover", "nodes": args.nodes, "disconnected_node": disconnected_node}))
        recovery_stats = SerialRelay(
            inventory.connected,
            topology,
            delay_ms=args.delay_ms,
            seed=args.seed,
        ).run(
            args.fault_duration,
            log_sink=sink,
            disconnect_node=disconnected_node,
            recover_after_s=args.fault_duration / 2.0,
        )
        recovery_passed = (
            all_nodes_ready(recovery_stats, args.nodes)
            and recovery_stats["disconnect_events"] == 1
            and recovery_stats["recovery_events"] == 1
            and recovery_stats["delivered_packets"] > 0
            and recovery_stats["rx_acks"] > 0
        )
        results.append({"scenario": "delay_disconnect_recover", "passed": recovery_passed, "stats": recovery_stats})
        if not recovery_passed:
            failures.append("delay_disconnect_recover")

        summary = {
            "event": "hardware_smoke_summary",
            "nodes": args.nodes,
            "passed": not failures,
            "failed_scenarios": failures,
            "results": results,
        }
        sink(json.dumps(summary, sort_keys=True))
    return 0 if not failures else 3


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Discover, build, flash, and relay AutoRole nRF52840 boards")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--by-id", type=Path, default=Path("/dev/serial/by-id"))
    parser.add_argument("--block-by-id", type=Path, default=Path("/dev/disk/by-id"))
    subparsers = parser.add_subparsers(dest="command", required=True)

    discover = subparsers.add_parser("discover")
    discover.add_argument("--require-count", type=int)
    discover.set_defaults(func=command_discover)

    build = subparsers.add_parser("build")
    build.add_argument("--build-root", type=Path, default=DEFAULT_BUILD_ROOT)
    build.add_argument("--telemetry", type=int, choices=[0, 1], default=1)
    build.add_argument("--base-period-ms", type=int, default=20)
    build.add_argument("--inference-stride", type=int, default=1)
    build.add_argument("--generated-dir", type=Path, default=DEFAULT_GENERATED_DIR)
    build.add_argument(
        "--identify-leds",
        action="store_true",
        help="pulse a unique two-LED node code for 200 ms once per second",
    )
    build.add_argument("--cmsis-nn", action="store_true")
    build.add_argument("--cmsis-output-tile", type=int, default=64)
    build.add_argument("--cmsis-message-batch", type=int, default=1)
    build.add_argument("--direct-dsp", action="store_true")
    build.add_argument("--node-id", type=int, action="append")
    build.add_argument("--dry-run", action="store_true")
    build.set_defaults(func=command_build)

    flash = subparsers.add_parser("flash")
    flash.add_argument("--build-root", type=Path, default=DEFAULT_BUILD_ROOT)
    flash.add_argument("--method", choices=["auto", "openocd", "msd", "west"], default="auto")
    flash.add_argument("--openocd-root", type=Path, default=DEFAULT_OPENOCD_ROOT)
    flash.add_argument("--docker-image", default=os.environ.get("AUTOROLE_HARDWARE_DOCKER_IMAGE", ""))
    flash.add_argument("--recover", action="store_true", help="Mass-erase and unlock protected nRF52 targets before programming")
    flash.add_argument("--settle-seconds", type=float, default=3.0)
    flash.add_argument("--node-id", type=int, action="append")
    flash.add_argument("--dry-run", action="store_true")
    flash.set_defaults(func=command_flash)

    topology = subparsers.add_parser("topology")
    topology.add_argument("--topology", choices=["line", "star", "ring", "mesh", "random_connected", "all"], default="all")
    topology.add_argument("--nodes", type=int, default=5)
    topology.add_argument("--seed", type=int, default=23)
    topology.set_defaults(func=command_topology)

    relay = subparsers.add_parser("relay")
    relay.add_argument("--topology", choices=["line", "star", "ring", "mesh", "random_connected"], default="ring")
    relay.add_argument("--nodes", type=int, default=5)
    relay.add_argument("--seed", type=int, default=23)
    relay.add_argument("--drop-probability", type=float, default=0.0)
    relay.add_argument("--delay-ms", type=int, default=0)
    relay.add_argument("--duration", type=float, default=10.0)
    relay.add_argument("--disconnect-node", type=int)
    relay.add_argument("--recover-after", type=float)
    relay.add_argument("--log-file", type=Path)
    relay.add_argument("--dry-run", action="store_true")
    relay.set_defaults(func=command_relay)

    smoke = subparsers.add_parser("smoke")
    smoke.add_argument("--nodes", type=int, default=5)
    smoke.add_argument("--seed", type=int, default=23)
    smoke.add_argument("--duration", type=float, default=6.0)
    smoke.add_argument("--fault-duration", type=float, default=6.0)
    smoke.add_argument("--delay-ms", type=int, default=100)
    smoke.add_argument("--log-file", type=Path, default=ROOT / "artifacts/hardware/board-smoke.jsonl")
    smoke.set_defaults(func=command_smoke)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    raise SystemExit(args.func(args))


if __name__ == "__main__":
    main()
