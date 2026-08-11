from __future__ import annotations

import hashlib
from pathlib import Path

import yaml

from autorole.hardware.fleet_executor import (
    ActionObservation,
    DeviceAttestation,
    HardwareExecutionAuthorization,
    execute_fleet_rollout,
)
from autorole.hardware.fleet_manifest import FLEET_SCHEMA, UPDATE_SCHEMA
from autorole.hardware.fleet_update import (
    build_rollout_plan,
    load_fleet_manifest,
    load_update_manifest,
)


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _inputs(tmp_path: Path, node_count: int = 5):
    old = tmp_path / "old.bin"
    new = tmp_path / "new.bin"
    old.write_bytes(b"old-firmware")
    new.write_bytes(b"new-firmware")
    old_sha = _digest(old.read_bytes())
    new_sha = _digest(new.read_bytes())
    fleet = {
        "schema": FLEET_SCHEMA,
        "fleet_id": "executor-fixture",
        "revision": 1,
        "nodes": [
            {
                "node_id": str(index),
                "hardware_uid": f"uid-{index}",
                "probe_serial": f"probe-{index}",
                "current_image_sha256": old_sha,
                "transport_capabilities": ["wired_usb_dfu"],
            }
            for index in range(node_count)
        ],
    }
    update = {
        "schema": UPDATE_SCHEMA,
        "update_id": "executor-update",
        "revision": 1,
        "fleet_id": fleet["fleet_id"],
        "fleet_revision": 1,
        "images": [
            {
                "image_id": "old",
                "version": "1",
                "artifact_path": old.name,
                "sha256": old_sha,
                "size_bytes": old.stat().st_size,
            },
            {
                "image_id": "new",
                "version": "2",
                "artifact_path": new.name,
                "sha256": new_sha,
                "size_bytes": new.stat().st_size,
            },
        ],
        "targets": [
            {
                "node_id": str(index),
                "hardware_uid": f"uid-{index}",
                "expected_current_image_sha256": old_sha,
                "image_id": "new",
                "rollback_image_id": "old",
            }
            for index in range(node_count)
        ],
        "rollout": {
            "batch_size": 5,
            "canary_size": 1,
            "transport_preference": ["wired_usb_dfu"],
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
    return (
        load_fleet_manifest(fleet_path),
        load_update_manifest(update_path),
        old_sha,
        new_sha,
    )


class FakeTransport:
    name = "wired_usb_dfu"
    evidence_class = "deterministic_fake"

    def __init__(self, old_sha: str, new_sha: str, *, mutates_hardware: bool = False):
        self.mutates_hardware = mutates_hardware
        self.old_sha = old_sha
        self.new_sha = new_sha
        self.calls: list[tuple[str, str]] = []
        self.failure: tuple[str, str] | None = None
        self.failure_mutation_started: bool | None = None
        self.failure_hardware_mutated = False
        self.failure_evidence_class = "transport_observation_unclassified"
        self.invalid_verification_observation = False
        self.attestation_counts: dict[str, int] = {}
        self.drift_on_reattest: str | None = None

    def attest(self, node: dict) -> DeviceAttestation:
        self.calls.append((node["node_id"], "attest"))
        count = self.attestation_counts.get(node["node_id"], 0) + 1
        self.attestation_counts[node["node_id"]] = count
        return DeviceAttestation(
            node_id=node["node_id"],
            hardware_uid=(
                "drifted-device"
                if self.drift_on_reattest == node["node_id"] and count > 1
                else node["hardware_uid"]
            ),
            probe_serial=node["probe_serial"],
            current_image_sha256=self.old_sha,
            available_transports=(self.name,),
            test_boot_available=True,
            rollback_path_available=True,
            rollback_artifact_sha256=self.old_sha,
        )

    def run_action(self, action: str, node: dict) -> ActionObservation:
        node_id = node["node_id"]
        self.calls.append((node_id, action))
        if self.failure == (node_id, action):
            return ActionObservation(
                success=False,
                mutation_started=self.failure_mutation_started,
                hardware_mutated=self.failure_hardware_mutated,
                evidence_class=self.failure_evidence_class,
                detail="injected",
            )
        if action == "verify_unconfirmed_target_hash":
            if self.invalid_verification_observation:
                return ActionObservation(
                    success=True, observed_image_sha256=self.old_sha,
                    hardware_mutated=True, evidence_class="observed_test_transport",
                )
            return ActionObservation(success=True, observed_image_sha256=self.new_sha)
        if action == "verify_confirmed_target_hash":
            return ActionObservation(
                success=True,
                observed_image_sha256=self.new_sha,
                confirmed=True,
            )
        if action == "restore_or_reboot_previous_confirmed_image":
            return ActionObservation(success=True, observed_image_sha256=self.old_sha)
        return ActionObservation(success=True)


def test_executor_attests_all_nodes_before_first_mutating_action(tmp_path: Path):
    fleet, update, old_sha, new_sha = _inputs(tmp_path)
    transport = FakeTransport(old_sha, new_sha)

    report = execute_fleet_rollout(fleet, update, transport)

    assert report["succeeded"] is True
    assert report["hardware_mutated"] is False
    assert report["state_counts"] == {"confirmed": 5}
    assert [call for call in transport.calls[:5]] == [
        (str(index), "attest") for index in range(5)
    ]
    assert transport.calls[5:7] == [
        ("0", "attest"),
        ("0", "transfer_and_verify_hash"),
    ]
    assert len(report["report_sha256"]) == 64


def test_mutating_transport_requires_explicit_hardware_authority(tmp_path: Path):
    fleet, update, old_sha, new_sha = _inputs(tmp_path)
    transport = FakeTransport(old_sha, new_sha, mutates_hardware=True)

    try:
        execute_fleet_rollout(fleet, update, transport)
    except ValueError as exc:
        assert "authorization" in str(exc)
    else:
        raise AssertionError("mutating transport ran without explicit authority")
    assert transport.calls == []

    plan = build_rollout_plan(fleet, update)
    wrong = HardwareExecutionAuthorization(
        fleet_manifest_sha256=fleet.manifest_sha256,
        update_manifest_sha256=update.manifest_sha256,
        plan_sha256="f" * 64,
        transport=transport.name,
    )
    try:
        execute_fleet_rollout(fleet, update, transport, authorization=wrong)
    except ValueError as exc:
        assert "plan_sha256" in str(exc)
    else:
        raise AssertionError("wrong authorization was accepted")
    assert wrong.plan_sha256 != plan["plan_sha256"]
    assert transport.calls == []


def test_runtime_identity_mismatch_fails_before_any_action(tmp_path: Path):
    fleet, update, old_sha, new_sha = _inputs(tmp_path)
    transport = FakeTransport(old_sha, new_sha)
    original = transport.attest

    def mismatch(node: dict) -> DeviceAttestation:
        attestation = original(node)
        if node["node_id"] == "2":
            return DeviceAttestation(
                **{**attestation.__dict__, "hardware_uid": "wrong-device"}
            )
        return attestation

    transport.attest = mismatch  # type: ignore[method-assign]

    try:
        execute_fleet_rollout(fleet, update, transport)
    except ValueError as exc:
        assert "hardware_uid" in str(exc)
    else:
        raise AssertionError("identity mismatch was accepted")
    assert all(action == "attest" for _, action in transport.calls)


def test_canary_failure_rolls_back_and_halts_later_batch(tmp_path: Path):
    fleet, update, old_sha, new_sha = _inputs(tmp_path, node_count=8)
    transport = FakeTransport(old_sha, new_sha)
    transport.failure = ("0", "run_target_self_test")

    report = execute_fleet_rollout(fleet, update, transport)

    assert report["succeeded"] is False
    assert report["halted_batch"] == 0
    assert report["final_states"]["0"] == "rolled_back"
    assert set(report["final_states"].values()) == {"rolled_back", "blocked"}
    assert not any(node != "0" and action != "attest" for node, action in transport.calls)


def test_transfer_failure_defaults_to_rollback_when_write_state_is_unknown(tmp_path: Path):
    fleet, update, old_sha, new_sha = _inputs(tmp_path)
    transport = FakeTransport(old_sha, new_sha)
    transport.failure = ("0", "transfer_and_verify_hash")

    report = execute_fleet_rollout(fleet, update, transport)

    assert report["final_states"]["0"] == "rolled_back"
    assert ("0", "restore_or_reboot_previous_confirmed_image") in transport.calls


def test_transfer_can_skip_rollback_only_when_no_write_is_attested(tmp_path: Path):
    fleet, update, old_sha, new_sha = _inputs(tmp_path)
    transport = FakeTransport(old_sha, new_sha)
    transport.failure = ("0", "transfer_and_verify_hash")
    transport.failure_mutation_started = False

    report = execute_fleet_rollout(fleet, update, transport)

    assert report["final_states"]["0"] == "blocked"
    assert ("0", "restore_or_reboot_previous_confirmed_image") not in transport.calls


def test_failed_validation_preserves_observed_mutation_and_evidence(tmp_path: Path):
    fleet, update, old_sha, new_sha = _inputs(tmp_path)
    transport = FakeTransport(old_sha, new_sha, mutates_hardware=True)
    transport.invalid_verification_observation = True
    plan = build_rollout_plan(fleet, update)
    authorization = HardwareExecutionAuthorization(
        fleet.manifest_sha256, update.manifest_sha256,
        plan["plan_sha256"], transport.name,
    )

    report = execute_fleet_rollout(
        fleet, update, transport, authorization=authorization
    )

    assert report["hardware_mutated"] is True
    assert report["hardware_mutation_observed"] is True
    assert report["final_states"]["0"] in {"rolled_back", "manual_recovery_required"}
    assert report["claim_scope"] == "hardware_mutation_observed"
    assert "observed_test_transport" in report["observation_evidence_classes"]


def test_observed_mutation_after_confirmation_requires_manual_recovery(tmp_path: Path):
    fleet, update, old_sha, new_sha = _inputs(tmp_path)
    transport = FakeTransport(old_sha, new_sha, mutates_hardware=True)
    transport.failure = ("0", "verify_confirmed_target_hash")
    transport.failure_hardware_mutated = True
    plan = build_rollout_plan(fleet, update)
    authorization = HardwareExecutionAuthorization(
        fleet.manifest_sha256, update.manifest_sha256,
        plan["plan_sha256"], transport.name,
    )

    report = execute_fleet_rollout(
        fleet, update, transport, authorization=authorization
    )

    assert report["final_states"]["0"] == "manual_recovery_required"
    assert report["hardware_mutation_observed"] is True


def test_later_batch_is_reattested_before_any_new_mutation(tmp_path: Path):
    fleet, update, old_sha, new_sha = _inputs(tmp_path)
    transport = FakeTransport(old_sha, new_sha)
    transport.drift_on_reattest = "1"

    report = execute_fleet_rollout(fleet, update, transport)

    assert report["halted_batch"] == 1
    assert report["final_states"]["0"] == "confirmed"
    assert set(report["final_states"][str(index)] for index in range(1, 5)) == {"blocked"}
    assert not any(
        node in {"1", "2", "3", "4"} and action != "attest"
        for node, action in transport.calls
    )


def test_partial_confirmation_failure_quarantines_uncertain_node(tmp_path: Path):
    fleet, update, old_sha, new_sha = _inputs(tmp_path)
    transport = FakeTransport(old_sha, new_sha)
    transport.failure = ("2", "request_confirmation_after_batch_barrier")

    report = execute_fleet_rollout(fleet, update, transport)

    assert report["halted_batch"] == 1
    assert report["final_states"]["0"] == "confirmed"
    assert report["final_states"]["1"] == "manual_recovery_required"
    assert report["final_states"]["2"] == "rolled_back"
    assert report["final_states"]["3"] == "rolled_back"
    assert report["final_states"]["4"] == "rolled_back"
