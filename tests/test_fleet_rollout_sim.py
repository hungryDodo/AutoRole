from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

from autorole.hardware.fleet_manifest import FLEET_SCHEMA, UPDATE_SCHEMA
from autorole.hardware.fleet_rollout_sim import (
    FailureInjection,
    SIMULATION_SCHEMA,
    simulate_fleet_rollout,
)
from autorole.hardware.fleet_update import load_fleet_manifest, load_update_manifest


ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "scripts/hardware/plan_fleet_update.py"


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _inputs(
    tmp_path: Path, *, node_count: int = 6, batch_size: int = 2
) -> tuple[Path, Path]:
    current = tmp_path / "release-v1.bin"
    target = tmp_path / "release-v2.bin"
    current.write_bytes(b"fleet-simulation-current-image")
    target.write_bytes(b"fleet-simulation-target-image")
    current_hash = _digest(current.read_bytes())
    target_hash = _digest(target.read_bytes())
    fleet = {
        "schema": FLEET_SCHEMA,
        "fleet_id": "simulated-dongles",
        "revision": 1,
        "nodes": [
            {
                "node_id": node,
                "hardware_uid": f"uid-{node}",
                "probe_serial": f"probe-{node}",
                "current_image_sha256": (
                    target_hash if node == node_count - 1 else current_hash
                ),
                "transport_capabilities": ["ble_smp", "wired_usb_dfu"],
            }
            for node in range(node_count)
        ],
    }
    update = {
        "schema": UPDATE_SCHEMA,
        "update_id": "simulated-update",
        "revision": 1,
        "fleet_id": fleet["fleet_id"],
        "fleet_revision": fleet["revision"],
        "images": [
            {
                "image_id": "release-v1",
                "version": "1.0.0",
                "artifact_path": current.name,
                "sha256": current_hash,
                "size_bytes": current.stat().st_size,
            },
            {
                "image_id": "release-v2",
                "version": "2.0.0",
                "artifact_path": target.name,
                "sha256": target_hash,
                "size_bytes": target.stat().st_size,
            },
        ],
        "targets": [
            {
                "node_id": node,
                "hardware_uid": f"uid-{node}",
                "expected_current_image_sha256": (
                    target_hash if node == node_count - 1 else current_hash
                ),
                "image_id": "release-v2",
                "rollback_image_id": (
                    "release-v2" if node == node_count - 1 else "release-v1"
                ),
            }
            for node in range(node_count)
        ],
        "rollout": {
            "batch_size": batch_size,
            "canary_size": 1,
            "transport_preference": ["wired_usb_dfu", "ble_smp"],
            "require_test_boot": True,
            "require_self_test": True,
            "require_confirmation": True,
            "rollback_on_failure": True,
            "halt_on_failure": True,
        },
    }
    fleet_path = tmp_path / "fleet.yaml"
    update_path = tmp_path / "update.yaml"
    fleet_path.write_text(yaml.safe_dump(fleet, sort_keys=False), encoding="utf-8")
    update_path.write_text(yaml.safe_dump(update, sort_keys=False), encoding="utf-8")
    return fleet_path, update_path


def _simulate(
    tmp_path: Path,
    failure: FailureInjection | None = None,
    *,
    node_count: int = 6,
    batch_size: int = 2,
) -> dict:
    fleet_path, update_path = _inputs(
        tmp_path, node_count=node_count, batch_size=batch_size
    )
    return simulate_fleet_rollout(
        load_fleet_manifest(fleet_path),
        load_update_manifest(update_path),
        failure=failure,
    )


def test_successful_simulation_is_deterministic_and_crosses_every_barrier(
    tmp_path: Path,
) -> None:
    first = _simulate(tmp_path)
    second = _simulate(tmp_path)

    assert first == second
    assert first["schema"] == SIMULATION_SCHEMA
    assert first["hardware_mutated"] is False
    assert first["ready_to_execute_real_update"] is False
    assert first["succeeded"] is True
    assert first["state_counts"] == {"already_at_target": 1, "confirmed": 5}
    assert sum(
        row["action"] == "release_batch_confirmation" for row in first["journal"]
    ) == 3
    assert len(first["report_sha256"]) == 64


def test_thirty_node_simulation_uses_canary_then_bounded_batches(
    tmp_path: Path,
) -> None:
    report = _simulate(tmp_path, node_count=30, batch_size=5)

    assert report["succeeded"] is True
    assert report["state_counts"] == {"already_at_target": 1, "confirmed": 29}
    barriers = [
        row for row in report["journal"] if row["action"] == "release_batch_confirmation"
    ]
    assert [row["batch_id"] for row in barriers] == list(range(7))


def test_transfer_interruption_halts_canary_without_false_rollback(
    tmp_path: Path,
) -> None:
    report = _simulate(
        tmp_path,
        FailureInjection("0", "transfer_and_verify_hash"),
    )

    assert report["succeeded"] is False
    assert report["halted_batch"] == 0
    assert report["final_states"]["0"] == "blocked"
    assert report["state_counts"] == {
        "already_at_target": 1,
        "blocked": 5,
    }
    assert not any(row["to_state"] == "rolled_back" for row in report["journal"])


@pytest.mark.parametrize(
    "action",
    [
        "test_boot_unconfirmed_image",
        "run_target_self_test",
        "verify_unconfirmed_target_hash",
    ],
)
def test_preconfirmation_failure_rolls_back_the_whole_active_batch(
    tmp_path: Path,
    action: str,
) -> None:
    report = _simulate(
        tmp_path,
        FailureInjection("2", action),
    )

    assert report["halted_batch"] == 1
    assert report["final_states"]["0"] == "confirmed"
    assert report["final_states"]["1"] == "rolled_back"
    assert report["final_states"]["2"] == "rolled_back"
    assert report["final_states"]["3"] == "blocked"
    assert sum(
        row["outcome"] == "simulated_rollback_success"
        for row in report["journal"]
    ) == 2


def test_partial_confirmation_failure_separates_quarantine_and_rollback(
    tmp_path: Path,
) -> None:
    report = _simulate(
        tmp_path,
        FailureInjection("2", "request_confirmation_after_batch_barrier"),
    )

    assert report["final_states"]["1"] == "manual_recovery_required"
    assert report["final_states"]["2"] == "rolled_back"
    assert report["final_states"]["3"] == "blocked"
    assert any(
        row["action"] == "quarantine_after_partial_confirmation"
        for row in report["journal"]
    )


def test_confirmation_verify_failure_quarantines_every_active_member(
    tmp_path: Path,
) -> None:
    report = _simulate(
        tmp_path,
        FailureInjection("2", "verify_confirmed_target_hash"),
    )

    assert report["final_states"]["1"] == "manual_recovery_required"
    assert report["final_states"]["2"] == "manual_recovery_required"
    assert report["final_states"]["3"] == "blocked"


def test_simulation_rejects_unreachable_or_incomplete_failure_requests(
    tmp_path: Path,
) -> None:
    fleet_path, update_path = _inputs(tmp_path)
    fleet = load_fleet_manifest(fleet_path)
    update = load_update_manifest(update_path)

    with pytest.raises(ValueError, match="requires an update"):
        simulate_fleet_rollout(
            fleet,
            update,
            failure=FailureInjection("5", "run_target_self_test"),
        )
    with pytest.raises(ValueError, match="unsupported simulated"):
        simulate_fleet_rollout(
            fleet,
            update,
            failure=FailureInjection("0", "invented_action"),
        )


def test_cli_simulation_is_explicitly_read_only(tmp_path: Path) -> None:
    fleet_path, update_path = _inputs(tmp_path)
    common = ["--fleet", str(fleet_path), "--update", str(update_path)]
    refused = subprocess.run(
        [sys.executable, str(CLI), "simulate", *common],
        check=False,
        capture_output=True,
        text=True,
    )
    assert refused.returncode == 2
    assert "requires --dry-run" in refused.stderr

    completed = subprocess.run(
        [
            sys.executable,
            str(CLI),
            "simulate",
            *common,
            "--dry-run",
            "--fail-node",
            "0",
            "--fail-action",
            "transfer_and_verify_hash",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(completed.stdout)
    assert payload["hardware_mutated"] is False
    assert payload["failure_injection_consumed"] is True
