from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import yaml

from autorole.hardware.inventory import discover_boards
from autorole.hardware.ppk2 import discover_ppk2


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/hardware/unattended_lab.py"
SPEC = importlib.util.spec_from_file_location("unattended_lab", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
LAB = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(LAB)


def _service_state(**changes):
    state = {
        "sw6": "nrf_only",
        "sw10": "on",
        "ppk_output": "on",
        "ppk_effective_mv": 3000,
        "ppk_power_path": "connected",
        "ppk_digital_path": "connected",
        "j2_support": "on",
        "j3_target": "off",
        "other_target_supply": "off",
    }
    state.update(changes)
    return state


def _ppk_service_plan():
    measurement = _service_state()
    flashing = _service_state(sw6="default")
    return {
        "purpose": "test_manual_ppk_flash",
        "steps": [
            {"label": "measurement", "expected_mode": "measurement", "state": measurement},
            {
                "label": "flash",
                "expected_mode": "ppk_powered_flash",
                "state": flashing,
            },
            {"label": "restored", "expected_mode": "measurement", "state": measurement},
        ],
    }


def _devices(tmp_path: Path):
    by_id = tmp_path / "by-id"
    devices = tmp_path / "devices"
    by_id.mkdir()
    devices.mkdir()
    board_serials = ["100", "101", "102", "103", "104"]
    for index, serial in enumerate(board_serials):
        target = devices / f"ttyACM{index}"
        target.touch()
        (by_id / f"usb-SEGGER_J-Link_{serial}-if00").symlink_to(target)
    external = devices / "ttyACM10"
    external.touch()
    (by_id / "usb-SEGGER_J-Link_999-if00").symlink_to(external)
    for interface, index in (("01", 20), ("03", 21)):
        target = devices / f"ttyACM{index}"
        target.touch()
        (by_id / f"usb-Nordic_Semiconductor_PPK2_PPK-if{interface}").symlink_to(target)
    return by_id, board_serials


def _manifests(tmp_path: Path, board_serials: list[str], external: str | None):
    boards = tmp_path / "boards.yaml"
    boards.write_text(
        "expected_count: 5\nnodes:\n"
        + "".join(
            f"  - {{node_id: {index}, probe_serial: '{serial}'}}\n"
            for index, serial in enumerate(board_serials)
        ),
        encoding="utf-8",
    )
    fixture = tmp_path / "fixture.yaml"
    fixture.write_text(
        yaml.safe_dump(
            {
                "schema": "autorole.unattended-lab",
                "schema_version": 1,
                "mode": "fixed_representative",
                "expected_node_ids": [0, 1, 2, 3, 4],
                "measurement_node_id": 0,
                "ppk2_serial": "PPK",
                "external_programmer_serial": external,
                "voltage_mv": 3000,
                "switch_contract": {
                    "sw6": "nRF ONLY",
                    "sw9": "VDD",
                    "sw10": "ON",
                    "j3_connected": False,
                    "j2_support_power": True,
                    "marker_mapping_verified": True,
                },
                "service_power_plan": _ppk_service_plan(),
                "acceptance": {"official_csv_golden": False},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return boards, fixture


def test_fixture_plan_is_write_free_and_returns_to_off_safe():
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "plan", "--dry-run"],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(result.stdout)
    assert payload["dry_run"] is True
    assert payload["states"][0]["state"] == "OFF_SAFE"
    assert payload["failure_transition"] == "OFF_SAFE"
    assert payload["claim_scope"] == "declarative_plan_only_no_flash_measure_executor"
    assert payload["execution_available"] is False
    assert payload["parallel_measurement_nodes"] == 1
    service = payload["service_power_plan"]
    assert service["validated"] is True
    assert service["declaration_only"] is True
    assert service["physical_state_observed"] is False
    assert [step["mode"] for step in service["steps"]] == [
        "measurement",
        "ppk_powered_flash",
        "measurement",
    ]


def test_preflight_separates_fixture_executor_and_paper_gates(tmp_path):
    by_id, serials = _devices(tmp_path)
    boards_path, fixture_path = _manifests(tmp_path, serials, "999")
    config = LAB.load_fixture(fixture_path)
    inventory = discover_boards(boards_path, by_id, tmp_path / "block")
    ppk = discover_ppk2(by_id)

    payload = LAB.fixture_preflight(config, inventory, ppk)

    assert payload["fixture_preflight_ready"] is True
    assert payload["automation_ready"] is False
    assert payload["unattended_executor_implemented"] is False
    assert payload["measurement_automation_ready"] is True
    assert payload["reflash_preflight_ready"] is True
    assert payload["reflash_automation_ready"] is False
    assert payload["paper_ready"] is False
    assert payload["preflight_blockers"] == []
    assert payload["blockers"] == [
        "reflash-then-measure executor and failure drills are not implemented"
    ]
    assert any(
        "official Power Profiler CSV" in blocker
        for blocker in payload["paper_blockers"]
    )


def test_preflight_reports_missing_external_programmer(tmp_path):
    by_id, serials = _devices(tmp_path)
    boards_path, fixture_path = _manifests(tmp_path, serials, None)
    config = LAB.load_fixture(fixture_path)
    inventory = discover_boards(boards_path, by_id, tmp_path / "block")

    payload = LAB.fixture_preflight(config, inventory, discover_ppk2(by_id))

    assert payload["automation_ready"] is False
    assert payload["measurement_automation_ready"] is True
    assert payload["reflash_automation_ready"] is False
    assert "external_programmer_serial is not configured" in payload["blockers"]


def test_preflight_rejects_an_onboard_probe_as_the_external_p18_programmer(tmp_path):
    by_id, serials = _devices(tmp_path)
    boards_path, fixture_path = _manifests(tmp_path, serials, serials[1])
    config = LAB.load_fixture(fixture_path)
    inventory = discover_boards(boards_path, by_id, tmp_path / "block")

    payload = LAB.fixture_preflight(config, inventory, discover_ppk2(by_id))

    assert payload["fixture_preflight_ready"] is False
    assert payload["reflash_preflight_ready"] is False
    assert any("assigned to an onboard node" in row for row in payload["blockers"])


def test_illegal_service_plan_fails_before_preflight_device_discovery(tmp_path, monkeypatch):
    by_id, serials = _devices(tmp_path)
    boards_path, fixture_path = _manifests(tmp_path, serials, "999")
    raw = yaml.safe_load(fixture_path.read_text(encoding="utf-8"))
    flash = raw["service_power_plan"]["steps"][1]["state"]
    flash["ppk_output"] = "off"
    flash["ppk_effective_mv"] = 0
    fixture_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    discoveries = []
    monkeypatch.setattr(
        LAB,
        "discover_boards",
        lambda *args: discoveries.append(("boards", args)),
    )
    monkeypatch.setattr(
        LAB,
        "discover_ppk2",
        lambda *args: discoveries.append(("ppk2", args)),
    )
    args = SimpleNamespace(
        fixture=fixture_path,
        boards=boards_path,
        by_id=by_id,
        block_by_id=tmp_path / "block",
    )

    with pytest.raises(ValueError, match="service_power_plan.*rejected"):
        LAB.command_preflight(args)
    assert discoveries == []


def test_standard_j2_flash_plan_is_accepted_when_ppk_and_digital_are_isolated():
    isolated = _service_state(
        sw6="default",
        sw10="off",
        ppk_output="off",
        ppk_effective_mv=0,
        ppk_power_path="isolated",
        ppk_digital_path="isolated",
        j2_support="off",
    )
    flashing = dict(isolated, j2_support="on")
    config = {
        "service_power_plan": {
            "purpose": "test_standard_j2_flash",
            "steps": [
                {"label": "isolated", "expected_mode": "isolated", "state": isolated},
                {
                    "label": "flash",
                    "expected_mode": "j2_powered_flash",
                    "state": flashing,
                },
                {"label": "safe", "expected_mode": "isolated", "state": isolated},
            ],
        }
    }

    payload = LAB.validate_declared_service_plan(config)

    assert [step["mode"] for step in payload["steps"]] == [
        "isolated",
        "j2_powered_flash",
        "isolated",
    ]


def test_cross_route_service_transition_fails_closed():
    j2_flash = _service_state(
        sw6="default",
        sw10="off",
        ppk_output="off",
        ppk_effective_mv=0,
        ppk_power_path="isolated",
        ppk_digital_path="isolated",
        j2_support="on",
    )
    config = {
        "service_power_plan": {
            "steps": [
                {
                    "label": "measurement",
                    "expected_mode": "measurement",
                    "state": _service_state(),
                },
                {
                    "label": "wrong_route",
                    "expected_mode": "j2_powered_flash",
                    "state": j2_flash,
                },
            ]
        }
    }

    with pytest.raises(ValueError, match="transition.*not approved"):
        LAB.validate_declared_service_plan(config)
