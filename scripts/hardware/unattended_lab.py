#!/usr/bin/env python3
"""Read-only preflight and deterministic plan for the five-node/one-PPK2 fixture."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import yaml

from autorole.hardware.inventory import discover_boards
from autorole.hardware.ppk2 import discover_ppk2
from autorole.hardware.service_power import (
    ConnectionState,
    PpkPowerRoute,
    PowerState,
    ServiceMode,
    ServicePowerState,
    ServicePowerViolation,
    SolderBridgeState,
    Sw6Position,
    Sw10Position,
    validate_service_state,
    validate_transition,
)


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FIXTURE = ROOT / "configs/hardware/unattended_lab.yaml"
DEFAULT_BOARDS = ROOT / "configs/hardware/nrf52840_nodes.yaml"

STATES = (
    ("OFF_SAFE", "force PPK output off, stop sampling, close stale programmers"),
    ("INVENTORY", "bind five logical nodes, PPK2 and the exact measurement probe by serial"),
    ("BUILD", "build and hash firmware/model; record linked Flash and static SRAM"),
    ("FLASH_OTHERS", "program and verify non-measurement nodes by onboard probe serial"),
    ("POWER_DUT_FOR_SWD", "power the measurement DUT from PPK2 while monitoring the current cutoff"),
    ("FLASH_DUT", "program and verify the measurement DUT through the declared exact probe"),
    ("RELEASE_SWD", "close the debugger before any accepted application-power interval"),
    ("POWER_CYCLE", "power-cycle VDD_nRF only after the reconnect gate passes"),
    ("CAPTURE", "capture lossless current words and the declared D0-D7 marker contract"),
    ("VERIFY", "fail closed on raw, marker, identity, overcurrent or timeout defects"),
    ("ANALYZE", "derive energy with provenance, then return to OFF_SAFE"),
)

SERVICE_STATE_FIELDS = frozenset(
    {
        "sw6",
        "sw10",
        "sb40",
        "ppk_output",
        "ppk_effective_mv",
        "ppk_power_route",
        "ppk_digital_path",
        "j2_support",
        "j3_target",
        "other_target_supply",
    }
)


def _enum(enum_type, value, context: str):
    if not isinstance(value, str):
        raise ValueError(f"{context} must be an explicit string")
    try:
        return enum_type(value)
    except ValueError as exc:
        choices = ", ".join(member.value for member in enum_type)
        raise ValueError(f"{context} must be one of: {choices}") from exc


def parse_service_power_state(raw: object, context: str) -> ServicePowerState:
    """Parse one complete operator-declared snapshot without inferring hardware state."""
    if not isinstance(raw, dict):
        raise ValueError(f"{context} must be a mapping")
    keys = frozenset(raw)
    missing = sorted(SERVICE_STATE_FIELDS - keys)
    extra = sorted(keys - SERVICE_STATE_FIELDS)
    if missing or extra:
        raise ValueError(f"{context} fields mismatch: missing={missing}, extra={extra}")
    voltage = raw["ppk_effective_mv"]
    if not isinstance(voltage, int) or isinstance(voltage, bool):
        raise ValueError(f"{context}.ppk_effective_mv must be an integer")
    return ServicePowerState(
        sw6=_enum(Sw6Position, raw["sw6"], f"{context}.sw6"),
        sw10=_enum(Sw10Position, raw["sw10"], f"{context}.sw10"),
        sb40=_enum(SolderBridgeState, raw["sb40"], f"{context}.sb40"),
        ppk_output=_enum(PowerState, raw["ppk_output"], f"{context}.ppk_output"),
        ppk_effective_mv=voltage,
        ppk_power_route=_enum(
            PpkPowerRoute,
            raw["ppk_power_route"],
            f"{context}.ppk_power_route",
        ),
        ppk_digital_path=_enum(
            ConnectionState,
            raw["ppk_digital_path"],
            f"{context}.ppk_digital_path",
        ),
        j2_support=_enum(PowerState, raw["j2_support"], f"{context}.j2_support"),
        j3_target=_enum(PowerState, raw["j3_target"], f"{context}.j3_target"),
        other_target_supply=_enum(
            PowerState,
            raw["other_target_supply"],
            f"{context}.other_target_supply",
        ),
    )


def _canonical_state(state: ServicePowerState) -> dict:
    return {
        "sw6": state.sw6.value,
        "sw10": state.sw10.value,
        "sb40": state.sb40.value,
        "ppk_output": state.ppk_output.value,
        "ppk_effective_mv": state.ppk_effective_mv,
        "ppk_power_route": state.ppk_power_route.value,
        "ppk_digital_path": state.ppk_digital_path.value,
        "j2_support": state.j2_support.value,
        "j3_target": state.j3_target.value,
        "other_target_supply": state.other_target_supply.value,
    }


def validate_declared_service_plan(config: dict) -> dict:
    """Validate declared service snapshots and transitions before any device operation."""
    raw_plan = config.get("service_power_plan")
    if not isinstance(raw_plan, dict):
        raise ValueError("service_power_plan must be declared")
    raw_steps = raw_plan.get("steps")
    if not isinstance(raw_steps, list) or not raw_steps:
        raise ValueError("service_power_plan.steps must be a non-empty list")

    canonical_steps = []
    previous: ServicePowerState | None = None
    labels: set[str] = set()
    for index, raw_step in enumerate(raw_steps):
        context = f"service_power_plan.steps[{index}]"
        if not isinstance(raw_step, dict):
            raise ValueError(f"{context} must be a mapping")
        label = raw_step.get("label")
        if not isinstance(label, str) or not label.strip() or label in labels:
            raise ValueError(f"{context}.label must be a unique non-empty string")
        labels.add(label)
        expected = _enum(ServiceMode, raw_step.get("expected_mode"), f"{context}.expected_mode")
        state = parse_service_power_state(raw_step.get("state"), f"{context}.state")
        try:
            mode = validate_service_state(state, expected=expected)
            if previous is not None:
                validate_transition(previous, state)
        except ServicePowerViolation as exc:
            raise ValueError(f"{context} rejected: {exc}") from exc
        canonical_steps.append(
            {
                "order": index,
                "label": label,
                "mode": mode.value,
                "state": _canonical_state(state),
            }
        )
        previous = state

    return {
        "purpose": str(raw_plan.get("purpose", "unspecified")),
        "declaration_only": True,
        "physical_state_observed": False,
        "validated": True,
        "steps": canonical_steps,
    }


def load_fixture(path: Path) -> dict:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if data.get("schema") != "autorole.unattended-lab" or data.get("schema_version") != 2:
        raise ValueError("unsupported unattended-lab fixture schema")
    if data.get("mode") != "fixed_representative":
        raise ValueError("only fixed_representative mode is currently supported")
    expected = tuple(int(value) for value in data.get("expected_node_ids", ()))
    if expected != tuple(range(5)):
        raise ValueError("the current fixture requires expected_node_ids [0, 1, 2, 3, 4]")
    if int(data.get("measurement_node_id", -1)) not in expected:
        raise ValueError("measurement_node_id must be one of expected_node_ids")
    if not 1700 <= int(data.get("voltage_mv", 0)) <= 3600:
        raise ValueError("voltage_mv must remain within the nRF52840 VDD range")
    if data.get("programmer_mode") not in {"onboard_jlink", "external_p18"}:
        raise ValueError("programmer_mode must be onboard_jlink or external_p18")
    switches = data.get("switch_contract")
    if not isinstance(switches, dict):
        raise ValueError("switch_contract must be a mapping")
    if "marker_mapping_verified" in switches:
        raise ValueError(
            "marker_mapping_verified is ambiguous; separate wiring and capture evidence"
        )
    for field in ("marker_wiring_confirmed", "marker_capture_verified"):
        if type(switches.get(field)) is not bool:
            raise ValueError(f"switch_contract.{field} must be an explicit boolean")
    validate_declared_service_plan(data)
    return data


def fixture_plan(config: dict) -> dict:
    measurement_node = int(config["measurement_node_id"])
    return {
        "schema": "autorole.unattended-lab-plan",
        "schema_version": 2,
        "mode": config["mode"],
        "measurement_node_id": measurement_node,
        "ppk2_serial": str(config["ppk2_serial"]),
        "programmer_mode": config["programmer_mode"],
        "external_programmer_serial": config.get("external_programmer_serial"),
        "states": [
            {"order": index, "state": state, "action": action}
            for index, (state, action) in enumerate(STATES)
        ],
        "failure_transition": "OFF_SAFE",
        "claim_scope": "declarative_plan_only_no_flash_measure_executor",
        "execution_available": False,
        "parallel_measurement_nodes": 1,
        "non_measurement_node_ids": [
            value for value in config["expected_node_ids"] if value != measurement_node
        ],
        "service_power_plan": validate_declared_service_plan(config),
    }


def fixture_preflight(config: dict, board_inventory, ppk_records) -> dict:
    service_plan = validate_declared_service_plan(config)
    measurement_node = int(config["measurement_node_id"])
    connected_nodes = {board.node_id for board in board_inventory.connected}
    required_onboard_nodes = set(config["expected_node_ids"])
    onboard_probe_serials = {
        board.probe_serial for board in board_inventory.connected
    } | set(board_inventory.missing_configured_serials)
    unconfigured_probe_serials = set(board_inventory.unconfigured_serials)
    known_probe_serials = onboard_probe_serials | unconfigured_probe_serials
    external_serial = config.get("external_programmer_serial")
    programmer_mode = str(config["programmer_mode"])
    ppk_serials = {record.serial_number for record in ppk_records}
    measurement_blockers = []

    missing_nodes = sorted(required_onboard_nodes - connected_nodes)
    if missing_nodes:
        measurement_blockers.append(f"fixture nodes are not connected: {missing_nodes}")
    reflash_blockers = list(measurement_blockers)
    if programmer_mode == "external_p18":
        if not external_serial:
            reflash_blockers.append("external_programmer_serial is not configured")
        elif str(external_serial) in onboard_probe_serials:
            reflash_blockers.append(
                f"external programmer {external_serial} is assigned to an onboard node"
            )
        elif str(external_serial) not in unconfigured_probe_serials:
            reflash_blockers.append(f"external programmer {external_serial} is not enumerated")
    elif config.get("power_cycle_swd_reconnect_verified") is not True:
        reflash_blockers.append(
            "onboard SWD reconnect after a PPK target-power cycle is not verified"
        )
    if str(config["ppk2_serial"]) not in ppk_serials:
        measurement_blockers.append(f"PPK2 {config['ppk2_serial']} is not enumerated")

    switches = config.get("switch_contract") or {}
    expected_switches = {
        "sw6": "DEFAULT",
        "sw9": "VDD",
        "sw10": "OFF",
        "sw8": "ON",
        "sb40": "OPEN",
        "ppk_power_route": "P22_VDD_nRF",
        "j3_connected": False,
        "j2_support_power": True,
    }
    mismatches = {
        key: {"expected": value, "configured": switches.get(key)}
        for key, value in expected_switches.items()
        if switches.get(key) != value
    }
    if mismatches:
        measurement_blockers.append("fixed DUT switch/wiring contract is not acknowledged")
    marker_wiring_confirmed = switches["marker_wiring_confirmed"]
    marker_capture_verified = switches["marker_capture_verified"]
    if not marker_wiring_confirmed:
        measurement_blockers.append("physical D0-D7 marker wiring is not confirmed")
    elif not marker_capture_verified:
        measurement_blockers.append(
            "end-to-end D0-D7 marker capture has not passed; physical wiring is confirmed"
        )

    for blocker in measurement_blockers:
        if blocker not in reflash_blockers:
            reflash_blockers.append(blocker)

    executor_path = ROOT / "scripts/hardware/run_exact_power_session.py"
    executor_implemented = executor_path.is_file()
    automation_blockers = list(reflash_blockers)
    if not executor_implemented:
        automation_blockers.append(
            "reflash-then-measure executor and failure drills are not implemented"
        )
    paper_blockers = list(automation_blockers)
    if not (config.get("acceptance") or {}).get("official_csv_golden", False):
        paper_blockers.append("official Power Profiler CSV conversion golden is incomplete")
    return {
        "schema": "autorole.unattended-lab-preflight",
        "schema_version": 2,
        "automation_ready": not automation_blockers,
        "fixture_preflight_ready": not reflash_blockers,
        "unattended_executor_implemented": executor_implemented,
        "measurement_automation_ready": not measurement_blockers,
        "reflash_preflight_ready": not reflash_blockers,
        "reflash_automation_ready": not automation_blockers,
        "paper_ready": not paper_blockers,
        "blockers": automation_blockers,
        "preflight_blockers": reflash_blockers,
        "measurement_blockers": measurement_blockers,
        "reflash_blockers": reflash_blockers,
        "paper_blockers": paper_blockers,
        "connected_node_ids": sorted(connected_nodes),
        "required_onboard_node_ids": sorted(required_onboard_nodes),
        "known_probe_serials": sorted(known_probe_serials),
        "programmer_mode": programmer_mode,
        "ppk2_serials": sorted(ppk_serials),
        "switch_mismatches": mismatches,
        "marker_wiring_confirmed": marker_wiring_confirmed,
        "marker_capture_verified": marker_capture_verified,
        "service_power_plan": service_plan,
    }


def command_plan(args: argparse.Namespace) -> int:
    config = load_fixture(args.fixture)
    payload = fixture_plan(config)
    payload["dry_run"] = bool(args.dry_run)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


def command_preflight(args: argparse.Namespace) -> int:
    config = load_fixture(args.fixture)
    inventory = discover_boards(args.boards, args.by_id, args.block_by_id)
    ppk_records = discover_ppk2(args.by_id)
    payload = fixture_preflight(config, inventory, ppk_records)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if payload["fixture_preflight_ready"] else 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, default=DEFAULT_FIXTURE)
    parser.add_argument("--boards", type=Path, default=DEFAULT_BOARDS)
    parser.add_argument("--by-id", type=Path, default=Path("/dev/serial/by-id"))
    parser.add_argument("--block-by-id", type=Path, default=Path("/dev/disk/by-id"))
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan", help="print the write-free fixture state machine")
    plan.add_argument("--dry-run", action="store_true")
    plan.set_defaults(func=command_plan)
    preflight = commands.add_parser("preflight", help="run read-only identity and wiring checks")
    preflight.set_defaults(func=command_preflight)
    return parser


def main() -> int:
    try:
        args = build_parser().parse_args()
        return int(args.func(args))
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
