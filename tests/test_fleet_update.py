from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

from autorole.hardware.fleet_update import (
    FLEET_SCHEMA,
    PLAN_SCHEMA,
    UPDATE_SCHEMA,
    build_rollout_plan,
    load_fleet_manifest,
    load_update_manifest,
)


ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "scripts/hardware/plan_fleet_update.py"


def _digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _inputs(
    tmp_path: Path,
    *,
    node_count: int = 6,
    batch_size: int = 2,
) -> tuple[Path, Path, dict, dict, str]:
    artifact = tmp_path / "autorole-v2.bin"
    artifact.write_bytes(b"deterministic-nrf52840-image-v2")
    target_hash = _digest(artifact.read_bytes())
    rollback_images = []
    rollback_image_ids = {}
    current_hashes = {}
    for node in range(node_count):
        if node == node_count - 1:
            current_hashes[node] = target_hash
            rollback_image_ids[node] = "shared-release"
            continue
        rollback = tmp_path / f"autorole-v1-node-{node}.bin"
        rollback.write_bytes(f"old-{node}".encode())
        current_hashes[node] = _digest(rollback.read_bytes())
        rollback_image_ids[node] = f"rollback-node-{node}"
        rollback_images.append(
            {
                "image_id": rollback_image_ids[node],
                "version": f"1.0.{node}",
                "artifact_path": rollback.name,
                "sha256": current_hashes[node],
                "size_bytes": rollback.stat().st_size,
            }
        )
    capability_cycle = (
        ["ble_smp", "wired_usb_dfu"],
        ["ble_smp"],
        ["mesh_blob"],
        ["wired_usb_dfu"],
        ["mesh_blob", "ble_smp"],
    )
    fleet = {
        "schema": FLEET_SCHEMA,
        "fleet_id": "lab-dongles",
        "revision": 3,
        "nodes": [
            {
                "node_id": node,
                "hardware_uid": f"52840-{node:04d}",
                "probe_serial": f"probe-{node:04d}",
                "current_image_sha256": current_hashes[node],
                "transport_capabilities": capability_cycle[node % len(capability_cycle)],
            }
            for node in reversed(range(node_count))
        ],
    }
    update = {
        "schema": UPDATE_SCHEMA,
        "update_id": "release-2026-08",
        "revision": 2,
        "fleet_id": fleet["fleet_id"],
        "fleet_revision": fleet["revision"],
        "images": [
            {
                "image_id": "shared-release",
                "version": "2.0.0",
                "artifact_path": artifact.name,
                "sha256": target_hash,
                "size_bytes": artifact.stat().st_size,
            },
            *rollback_images,
        ],
        "targets": [
            {
                "node_id": node,
                "hardware_uid": f"52840-{node:04d}",
                "expected_current_image_sha256": current_hashes[node],
                "image_id": "shared-release",
                "rollback_image_id": rollback_image_ids[node],
            }
            for node in reversed(range(node_count))
        ],
        "rollout": {
            "batch_size": batch_size,
            "canary_size": 1,
            "transport_preference": ["wired_usb_dfu", "ble_smp", "mesh_blob"],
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
    return fleet_path, update_path, fleet, update, target_hash


def test_rollout_plan_is_deterministic_batched_and_explicitly_non_executing(
    tmp_path: Path,
) -> None:
    fleet_path, update_path, _, _, target_hash = _inputs(tmp_path)
    fleet = load_fleet_manifest(fleet_path)
    update = load_update_manifest(update_path)

    first = build_rollout_plan(fleet, update)
    second = build_rollout_plan(
        load_fleet_manifest(fleet_path),
        load_update_manifest(update_path),
    )

    assert first == second
    assert first["schema"] == PLAN_SCHEMA
    assert first["execution_mode"] == "dry_run_read_only"
    assert first["ready_to_execute"] is False
    assert first["execution_blocker"] == (
        "real_transport_and_device_attestation_not_implemented"
    )
    assert first["rollback_artifacts_bound"] is True
    assert first["claim_scope"] == "host_plan_only_no_dfu_or_ota_transport_execution"
    assert first["targeted_node_count"] == 6
    assert first["planned_update_count"] == 5
    assert [len(batch["nodes"]) for batch in first["batches"]] == [1, 2, 2]
    assert first["batches"][0]["kind"] == "canary"
    assert first["batches"][1]["start_condition"] == "previous_batch_all_confirmed"
    assert first["already_at_target"] == [
        {
            "node_id": "5",
            "hardware_uid": "52840-0005",
            "current_image_sha256": target_hash,
            "target_image_sha256": target_hash,
            "state": "already_at_target",
        }
    ]

    nodes = [node for batch in first["batches"] for node in batch["nodes"]]
    assert [node["node_id"] for node in nodes] == ["0", "1", "2", "3", "4"]
    assert {node["node_id"]: node["selected_transport"] for node in nodes} == {
        "0": "wired_usb_dfu",
        "1": "ble_smp",
        "2": "mesh_blob",
        "3": "wired_usb_dfu",
        "4": "ble_smp",
    }
    assert all(node["target_image_sha256"] == target_hash for node in nodes)
    assert all(node["current_image_sha256"] != target_hash for node in nodes)
    actions = [step["action"] for step in nodes[0]["success_path"]]
    assert actions == [
        "transfer_and_verify_hash",
        "test_boot_unconfirmed_image",
        "run_target_self_test",
        "verify_unconfirmed_target_hash",
        "request_confirmation_after_batch_barrier",
        "verify_confirmed_target_hash",
    ]
    assert nodes[0]["success_path"][3]["expected_image_sha256"] == target_hash
    assert first["batches"][1]["pre_confirmation_barrier"] == {
        "requires_all_nodes_state": "target_hash_verified",
        "action": "release_batch_confirmation",
        "failure_policy": "rollback_all_unconfirmed_nodes_before_any_confirmation",
    }
    assert "manual_recovery" in first["batches"][1]["partial_confirmation_failure_policy"]
    assert nodes[0]["rollback"]["ready"] is True
    assert nodes[0]["rollback"]["artifact_sha256"] == nodes[0]["current_image_sha256"]
    assert nodes[0]["rollback"]["success_state"] == "rolled_back"
    assert nodes[0]["rollback"]["failure_state"] == "manual_recovery_required"
    assert len(first["plan_sha256"]) == 64


def test_thirty_node_plan_keeps_one_canary_and_bounded_batches(tmp_path: Path) -> None:
    fleet_path, update_path, _, _, _ = _inputs(
        tmp_path,
        node_count=30,
        batch_size=5,
    )
    plan = build_rollout_plan(
        load_fleet_manifest(fleet_path),
        load_update_manifest(update_path),
    )

    assert plan["targeted_node_count"] == 30
    assert plan["planned_update_count"] == 29
    assert [len(batch["nodes"]) for batch in plan["batches"]] == [1, 5, 5, 5, 5, 5, 3]
    assert plan["already_at_target"][0]["node_id"] == "29"


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda fleet, update: update["rollout"].update(batch_size=6), "cap 5"),
        (
            lambda fleet, update: update["rollout"].update(require_self_test=False),
            "gates must be true",
        ),
        (
            lambda fleet, update: fleet["nodes"][0].update(
                transport_capabilities=["invented_radio"]
            ),
            "unsupported transports",
        ),
        (
            lambda fleet, update: fleet["nodes"][0].update(
                hardware_uid=fleet["nodes"][1]["hardware_uid"]
            ),
            "duplicate hardware_uid",
        ),
        (
            lambda fleet, update: update["targets"][0].pop("rollback_image_id"),
            "missing fields",
        ),
    ],
)
def test_manifest_validation_fails_closed(
    tmp_path: Path,
    mutation,
    message: str,
) -> None:
    fleet_path, update_path, fleet, update, _ = _inputs(tmp_path)
    mutation(fleet, update)
    fleet_path.write_text(yaml.safe_dump(fleet), encoding="utf-8")
    update_path.write_text(yaml.safe_dump(update), encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        fleet_manifest = load_fleet_manifest(fleet_path)
        update_manifest = load_update_manifest(update_path)
        build_rollout_plan(fleet_manifest, update_manifest)


def test_artifact_and_transport_mismatches_block_the_whole_plan(tmp_path: Path) -> None:
    fleet_path, update_path, fleet, update, _ = _inputs(tmp_path)
    update["images"][0]["sha256"] = "0" * 64
    update_path.write_text(yaml.safe_dump(update), encoding="utf-8")
    with pytest.raises(ValueError, match="artifact SHA-256"):
        load_update_manifest(update_path)

    fleet_path, update_path, _, _, _ = _inputs(tmp_path)
    loaded_fleet = load_fleet_manifest(fleet_path)
    loaded_update = load_update_manifest(update_path)
    (tmp_path / "autorole-v2.bin").write_bytes(b"changed-after-validation")
    with pytest.raises(ValueError, match="artifact .* changed"):
        build_rollout_plan(loaded_fleet, loaded_update)

    fleet_path, update_path, _, _, _ = _inputs(tmp_path)
    loaded_fleet = load_fleet_manifest(fleet_path)
    loaded_update = load_update_manifest(update_path)
    (tmp_path / "autorole-v1-node-0.bin").write_bytes(b"changed-rollback")
    with pytest.raises(ValueError, match="artifact .* changed"):
        build_rollout_plan(loaded_fleet, loaded_update)

    _, update_path, fleet, update, _ = _inputs(tmp_path)
    update["rollout"]["transport_preference"] = ["wired_usb_dfu"]
    update_path.write_text(yaml.safe_dump(update), encoding="utf-8")
    with pytest.raises(ValueError, match=r"no allowed transport.*['\"]1['\"]"):
        build_rollout_plan(
            load_fleet_manifest(fleet_path),
            load_update_manifest(update_path),
        )


def test_unknown_target_node_and_unknown_fields_are_rejected(tmp_path: Path) -> None:
    fleet_path, update_path, fleet, update, _ = _inputs(tmp_path)
    update["targets"][0]["node_id"] = 99
    update_path.write_text(yaml.safe_dump(update), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown fleet nodes"):
        build_rollout_plan(
            load_fleet_manifest(fleet_path),
            load_update_manifest(update_path),
        )

    fleet["unexpected"] = "typo"
    fleet_path.write_text(yaml.safe_dump(fleet), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown fields"):
        load_fleet_manifest(fleet_path)


def test_duplicate_yaml_keys_are_rejected_instead_of_silently_overwritten(
    tmp_path: Path,
) -> None:
    fleet_path, update_path, _, _, _ = _inputs(tmp_path)
    fleet_text = fleet_path.read_text(encoding="utf-8")
    fleet_path.write_text(
        fleet_text.replace("revision: 3", "revision: 3\nrevision: 4"),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate YAML key: 'revision'"):
        load_fleet_manifest(fleet_path)

    update_text = update_path.read_text(encoding="utf-8")
    update_path.write_text(
        update_text.replace("batch_size: 2", "batch_size: 2\n  batch_size: 1"),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate YAML key: 'batch_size'"):
        load_update_manifest(update_path)


def test_plan_binds_fleet_revision_hardware_identity_and_current_hash(tmp_path: Path) -> None:
    fleet_path, update_path, fleet, update, _ = _inputs(tmp_path)
    update["fleet_revision"] += 1
    update_path.write_text(yaml.safe_dump(update), encoding="utf-8")
    with pytest.raises(ValueError, match="fleet_id/revision"):
        build_rollout_plan(
            load_fleet_manifest(fleet_path),
            load_update_manifest(update_path),
        )

    fleet_path, update_path, fleet, update, _ = _inputs(tmp_path)
    update["targets"][0]["hardware_uid"] = "wrong-chip"
    update_path.write_text(yaml.safe_dump(update), encoding="utf-8")
    with pytest.raises(ValueError, match="hardware identity mismatch"):
        build_rollout_plan(
            load_fleet_manifest(fleet_path),
            load_update_manifest(update_path),
        )

    fleet_path, update_path, fleet, update, _ = _inputs(tmp_path)
    update["targets"][0]["expected_current_image_sha256"] = "a" * 64
    update_path.write_text(yaml.safe_dump(update), encoding="utf-8")
    with pytest.raises(ValueError, match="current image hash mismatch"):
        build_rollout_plan(
            load_fleet_manifest(fleet_path),
            load_update_manifest(update_path),
        )

    fleet_path, update_path, fleet, update, _ = _inputs(tmp_path)
    update["targets"][0]["rollback_image_id"] = update["targets"][1][
        "rollback_image_id"
    ]
    update_path.write_text(yaml.safe_dump(update), encoding="utf-8")
    with pytest.raises(ValueError, match="rollback artifact hash mismatch"):
        build_rollout_plan(
            load_fleet_manifest(fleet_path),
            load_update_manifest(update_path),
        )


def test_public_dataclasses_cannot_bypass_fail_closed_invariants(tmp_path: Path) -> None:
    fleet_path, update_path, _, _, _ = _inputs(tmp_path)
    fleet = load_fleet_manifest(fleet_path)
    update = load_update_manifest(update_path)

    oversized = replace(update, rollout=replace(update.rollout, batch_size=30))
    with pytest.raises(ValueError, match="cap 5"):
        build_rollout_plan(fleet, oversized)

    duplicate_identity = replace(
        fleet,
        nodes=(fleet.nodes[0], fleet.nodes[0], *fleet.nodes[1:]),
    )
    with pytest.raises(ValueError, match="duplicate node_id"):
        build_rollout_plan(duplicate_identity, update)

    unknown_transport = replace(
        update,
        rollout=replace(update.rollout, transport_preference=("invented_radio",)),
    )
    with pytest.raises(ValueError, match="unsupported transports"):
        build_rollout_plan(fleet, unknown_transport)


def test_cli_is_read_only_and_plan_requires_dry_run(tmp_path: Path) -> None:
    fleet_path, update_path, _, _, _ = _inputs(tmp_path)
    common = ["--fleet", str(fleet_path), "--update", str(update_path)]
    before = {
        path.relative_to(tmp_path): path.read_bytes()
        for path in tmp_path.iterdir()
        if path.is_file()
    }

    validate = [sys.executable, str(CLI), "validate", *common]
    first = subprocess.run(validate, check=True, capture_output=True, text=True)
    second = subprocess.run(validate, check=True, capture_output=True, text=True)
    assert first.stdout == second.stdout
    validated = json.loads(first.stdout)
    assert validated["valid"] is True
    assert validated["ready_to_execute"] is False

    refused = subprocess.run(
        [sys.executable, str(CLI), "plan", *common],
        check=False,
        capture_output=True,
        text=True,
    )
    assert refused.returncode != 0
    assert "requires --dry-run" in refused.stderr

    planned = subprocess.run(
        [sys.executable, str(CLI), "plan", *common, "--dry-run"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(planned.stdout)["execution_mode"] == "dry_run_read_only"
    after = {
        path.relative_to(tmp_path): path.read_bytes()
        for path in tmp_path.iterdir()
        if path.is_file()
    }
    assert after == before
