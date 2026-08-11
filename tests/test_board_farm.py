from __future__ import annotations

import json
from pathlib import Path
import runpy
import subprocess
import sys

import pytest
import yaml

from autorole.graph.topology import named_topology
from autorole.hardware.inventory import discover_boards
from autorole.hardware.firmware_report import parse_stack_usage_line
from autorole.hardware.relay import RelayPacket, SerialRelay, encode_rx, parse_tx_line, route_table
from autorole.hardware.smoke_acceptance import all_nodes_ready, normal_scenario_passed


BOARD_FARM = runpy.run_path("scripts/hardware/board_farm.py", run_name="board_farm_test")


ROOT = Path(__file__).resolve().parents[1]


def test_hardware_manifest_has_five_stable_unique_nodes():
    manifest = yaml.safe_load(
        (ROOT / "configs/hardware/nrf52840_nodes.yaml").read_text(encoding="utf-8")
    )
    nodes = manifest["nodes"]

    assert manifest["expected_count"] == 5
    assert sorted(node["node_id"] for node in nodes) == list(range(5))
    assert len({str(node["probe_serial"]) for node in nodes}) == 5


def test_board_build_identity_marker_is_explicit(tmp_path):
    command = BOARD_FARM["_build_command"](
        2,
        tmp_path,
        telemetry=1,
        base_period_ms=20,
        identify_leds=True,
    )
    assert "-DAUTOROLE_NODE_ID=2" in command
    assert "-DAUTOROLE_DEBUG_LEDS=1" in command
    assert "-DAUTOROLE_IDENTIFY_LEDS=1" in command
    assert [BOARD_FARM["identity_pattern"](node) for node in range(5)] == [
        "12",
        "13",
        "14",
        "23",
        "24",
    ]


def test_board_build_resolves_relative_build_root_before_west_changes_cwd():
    command = BOARD_FARM["_build_command"](2, Path("relative-build"))
    build_dir = command[command.index("--build-dir") + 1]

    assert build_dir == str((ROOT / "relative-build/node_2").resolve())


def test_west_commands_run_from_configured_workspace(monkeypatch, tmp_path):
    zephyr = tmp_path / "workspace" / "zephyr"
    monkeypatch.setenv("ZEPHYR_BASE", str(zephyr))
    assert BOARD_FARM["_west_cwd"]() == zephyr.parent.resolve()


def test_board_build_uses_exported_model_dimensions(tmp_path):
    header = ROOT / "firmware/nrf52840/generated/weights_autorole.h"
    (tmp_path / "weights_autorole.h").write_text(
        "\n".join(
            "#define AUTOROLE_SENSOR_DIM 5"
            if line.startswith("#define AUTOROLE_SENSOR_DIM ")
            else line
            for line in header.read_text(encoding="utf-8").splitlines()
        )
        + "\n",
        encoding="utf-8",
    )

    command = BOARD_FARM["_build_command"](0, tmp_path / "build", generated_dir=tmp_path)

    assert "-DAUTOROLE_SENSOR_DIM=5" in command
    assert "-DAUTOROLE_MAX_NEIGHBORS=6" in command
    assert f"-DAUTOROLE_GENERATED_DIR={tmp_path.resolve()}" in command


def test_board_build_exposes_measured_cmsis_kernel_schedule(tmp_path):
    command = BOARD_FARM["_build_command"](
        0,
        tmp_path / "build",
        inference_stride=4,
        use_cmsis_nn=True,
        cmsis_output_tile=32,
        cmsis_message_batch=2,
    )

    assert "-DAUTOROLE_INFERENCE_STRIDE=4" in command
    assert "-DAUTOROLE_USE_CMSIS_NN=1" in command
    assert "-DAUTOROLE_CMSIS_OUTPUT_TILE=32" in command
    assert "-DAUTOROLE_CMSIS_MESSAGE_BATCH=2" in command
    assert any(value.startswith("-DEXTRA_CONF_FILE=") for value in command)


def test_board_build_rejects_nonpositive_inference_stride(tmp_path):
    with pytest.raises(ValueError, match="inference stride must be positive"):
        BOARD_FARM["_build_command"](0, tmp_path / "build", inference_stride=0)


def test_board_build_resource_output_is_compact():
    summary = BOARD_FARM["_resource_summary"](
        {
            "flash": {"used_bytes": 10, "percent": 1.0},
            "ram": {"static_used_bytes": 20, "percent": 2.0},
            "exported_parameters": {"bytes": 3, "symbols": 99},
            "allocated_sections": [{"name": ".text"}],
        }
    )
    assert summary == {
        "flash_bytes": 10,
        "flash_percent": 1.0,
        "static_ram_bytes": 20,
        "static_ram_percent": 2.0,
        "exported_parameter_bytes": 3,
    }


def test_hardware_smoke_requires_step_coverage_from_every_board():
    complete = {"step_nodes": [0, 1, 2], "mailbox_clear_nodes": [0, 1, 2]}
    assert all_nodes_ready(complete, 3)
    assert not all_nodes_ready({**complete, "step_nodes": [0, 2]}, 3)
    assert not all_nodes_ready({**complete, "mailbox_clear_nodes": [0, 2]}, 3)


def test_hardware_smoke_rejects_neighbors_from_previous_topology():
    topology = named_topology(3, "line", max_neighbors=2)
    stats = {
        "step_nodes": [0, 1, 2],
        "mailbox_clear_nodes": [0, 1, 2],
        "max_neighbors": {"0": 1, "1": 2, "2": 1},
        "tx_packets": 3,
        "delivered_packets": 4,
        "rx_acks": 4,
    }
    assert normal_scenario_passed(stats, topology)
    assert not normal_scenario_passed(
        {**stats, "max_neighbors": {"0": 2, "1": 2, "2": 1}}, topology
    )


def test_stack_usage_parser_preserves_function_and_bytes():
    row = parse_stack_usage_line("/tmp/main.cpp:186:13:void {anonymous}::inference_thread(void*)\t144\tstatic")
    assert row is not None
    assert row.function == "void {anonymous}::inference_thread(void*)"
    assert row.bytes == 144
    assert row.qualifier == "static"


def test_inventory_uses_probe_serial_mapping_not_tty_order(tmp_path):
    by_id = tmp_path / "by-id"
    by_id.mkdir()
    devices = tmp_path / "devices"
    devices.mkdir()
    for serial, tty in (("222", "ttyACM0"), ("111", "ttyACM8")):
        target = devices / tty
        target.touch()
        (by_id / f"usb-SEGGER_J-Link_{serial}-if00").symlink_to(target)
    manifest = tmp_path / "boards.yaml"
    manifest.write_text(
        "expected_count: 3\nnodes:\n"
        "  - {node_id: 0, probe_serial: '111'}\n"
        "  - {node_id: 1, probe_serial: '222'}\n"
        "  - {node_id: 2, probe_serial: '333'}\n",
        encoding="utf-8",
    )

    inventory = discover_boards(manifest, by_id, tmp_path / "missing-block-by-id")
    assert [(board.node_id, board.probe_serial) for board in inventory.connected] == [
        (0, "111"),
        (1, "222"),
    ]
    assert inventory.missing_configured_serials == ("333",)
    assert not inventory.complete


def test_ar1_relay_protocol_and_routes():
    packet = parse_tx_line("AR1 TX node=2 seq=17 payload=-4,0,127")
    assert packet == RelayPacket(2, 17, (-4, 0, 127))
    assert encode_rx(packet) == b"AR1 RX src=2 seq=17 payload=-4,0,127\n"
    assert parse_tx_line("AR1 STEP node=2 seq=17") is None

    ring = named_topology(5, "ring", max_neighbors=4)
    routes = route_table(ring)
    assert routes[0] == (1, 4)
    assert routes[2] == (1, 3)


def test_relay_clears_each_mailbox_before_measuring_topology():
    class Port:
        def __init__(self, reply: bytes):
            self.reply = reply
            self.writes = []
            self.reset_count = 0

        def write(self, payload: bytes):
            self.writes.append(payload)

        def readline(self):
            reply, self.reply = self.reply, b""
            return reply

        def reset_input_buffer(self):
            self.reset_count += 1

    ports = {node: Port(f"AR1 CLEAR_OK node={node}\n".encode()) for node in range(3)}
    assert SerialRelay._clear_mailboxes(ports, timeout_s=0.1) == [0, 1, 2]
    assert all(port.writes == [b"AR1 CLEAR\n"] for port in ports.values())
    assert all(port.reset_count == 1 for port in ports.values())


def test_board_farm_five_topology_and_relay_dry_runs():
    topology = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/hardware/board_farm.py"),
            "topology",
            "--topology",
            "all",
            "--nodes",
            "5",
            "--seed",
            "23",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    rows = [json.loads(line) for line in topology.stdout.splitlines()]
    assert {row["topology"] for row in rows} == {
        "line",
        "star",
        "ring",
        "mesh",
        "random_connected",
    }

    relay = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/hardware/board_farm.py"),
            "relay",
            "--topology",
            "random_connected",
            "--nodes",
            "5",
            "--seed",
            "23",
            "--dry-run",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(relay.stdout)["nodes"] == 5

    help_result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/hardware/board_farm.py"), "smoke", "--help"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "delay-ms" in help_result.stdout
