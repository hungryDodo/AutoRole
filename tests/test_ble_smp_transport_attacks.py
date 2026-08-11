from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from autorole.hardware.ble_smp_transport import (
    BleSmpFleetTransport,
    SmpImage,
    SmpResult,
    SmpStatus,
    SmpUploadReceipt,
)
from autorole.hardware.fleet_executor import ActionObservation, execute_fleet_rollout
from autorole.hardware.fleet_update import build_rollout_plan, load_fleet_manifest, load_update_manifest
from ble_smp_test_support import FakeSmpClient, authorization, inputs, loaded


def test_structurally_signed_artifact_derives_and_binds_device_digest(tmp_path: Path):
    fleet_path, update_path, _, update, _, _ = inputs(tmp_path, 1)
    update["images"][1]["mcuboot_image_sha256"] = "f" * 64
    update_path.write_text(yaml.safe_dump(update), encoding="utf-8")
    with pytest.raises(ValueError, match="does not match signed artifact"):
        load_update_manifest(update_path)


def test_artifact_inode_size_and_sha_are_rechecked_before_client_call(tmp_path: Path):
    fleet, update, paths = loaded(tmp_path, 1)
    target = Path(paths[1]).parent / "target.hex"
    target.write_bytes(target.read_bytes() + b"tamper")
    client = FakeSmpClient(paths[4], paths[5])
    with pytest.raises(ValueError, match="artifact size changed|identity changed|SHA-256 changed"):
        execute_fleet_rollout(
            fleet, update, BleSmpFleetTransport(client),
            authorization=authorization(fleet, update),
        )
    assert client.calls == []


def test_already_current_ble_requires_full_digest_and_runtime_attestation(tmp_path: Path):
    fleet_path, update_path, fleet_raw, update_raw, _, target_device = inputs(tmp_path, 1)
    target = update_raw["images"][1]
    fleet_raw["nodes"][0]["current_image_sha256"] = target["sha256"]
    fleet_raw["nodes"][0]["current_mcuboot_image_sha256"] = target_device
    update_raw["targets"][0]["expected_current_image_sha256"] = target["sha256"]
    update_raw["targets"][0]["expected_current_mcuboot_image_sha256"] = target_device
    update_raw["targets"][0]["rollback_image_id"] = "target"
    fleet_path.write_text(yaml.safe_dump(fleet_raw), encoding="utf-8")
    update_path.write_text(yaml.safe_dump(update_raw), encoding="utf-8")
    fleet, update = load_fleet_manifest(fleet_path), load_update_manifest(update_path)
    plan = build_rollout_plan(fleet, update)
    assert plan["already_at_target"][0]["runtime_attestation_required"] is True
    client = FakeSmpClient(target_device, target_device)
    report = execute_fleet_rollout(
        fleet, update, BleSmpFleetTransport(client), authorization=authorization(fleet, update)
    )
    assert report["succeeded"] is True
    assert report["attestations"][0]["observation"]["current_mcuboot_image_sha256"] == target_device


@pytest.mark.parametrize("remove_digest", [True, False])
def test_already_current_legacy_or_device_mismatch_is_rejected(
    tmp_path: Path, remove_digest: bool
):
    fleet_path, update_path, fleet_raw, update_raw, _, _ = inputs(tmp_path, 1)
    target = update_raw["images"][1]
    fleet_raw["nodes"][0]["current_image_sha256"] = target["sha256"]
    update_raw["targets"][0]["expected_current_image_sha256"] = target["sha256"]
    update_raw["targets"][0]["rollback_image_id"] = "target"
    if remove_digest:
        fleet_raw["nodes"][0].pop("current_mcuboot_image_sha256")
        update_raw["images"][1].pop("mcuboot_image_sha256")
        update_raw["targets"][0].pop("expected_current_mcuboot_image_sha256")
    fleet_path.write_text(yaml.safe_dump(fleet_raw), encoding="utf-8")
    update_path.write_text(yaml.safe_dump(update_raw), encoding="utf-8")
    fleet, update = load_fleet_manifest(fleet_path), load_update_manifest(update_path)
    if remove_digest:
        client = FakeSmpClient("a" * 64, "b" * 64)
        with pytest.raises(ValueError, match="explicit"):
            execute_fleet_rollout(
                fleet, update, BleSmpFleetTransport(client),
                authorization=authorization(fleet, update),
            )
        assert client.calls == []
    else:
        with pytest.raises(ValueError, match="already-at-target|must agree|rollback MCUboot"):
            build_rollout_plan(fleet, update)


def test_rollback_assignment_digest_inconsistency_blocks_plan(tmp_path: Path):
    fleet_path, update_path, _, update_raw, _, target_device = inputs(tmp_path, 1)
    update_raw["targets"][0]["expected_current_mcuboot_image_sha256"] = target_device
    update_path.write_text(yaml.safe_dump(update_raw), encoding="utf-8")
    with pytest.raises(ValueError, match="MCUboot image hash mismatch|must agree"):
        build_rollout_plan(load_fleet_manifest(fleet_path), load_update_manifest(update_path))


@pytest.mark.parametrize("attack", ["slot", "active", "confirmed"])
def test_secondary_must_be_inactive_unconfirmed_slot_one(tmp_path: Path, attack: str):
    fleet, update, paths = loaded(tmp_path, 1)
    client = FakeSmpClient(paths[4], paths[5])
    client.invalid_secondary = attack
    report = execute_fleet_rollout(
        fleet, update, BleSmpFleetTransport(client), authorization=authorization(fleet, update)
    )
    assert report["final_states"]["0"] in {"rolled_back", "manual_recovery_required"}


@pytest.mark.parametrize("attack", ["offset", "total", "digest"])
def test_upload_receipt_is_monotonic_complete_and_digest_bound(tmp_path: Path, attack: str):
    fleet, update, paths = loaded(tmp_path, 1)
    client = FakeSmpClient(paths[4], paths[5])
    client.receipt_attack = attack
    report = execute_fleet_rollout(
        fleet, update, BleSmpFleetTransport(client), authorization=authorization(fleet, update)
    )
    assert report["succeeded"] is False


def test_midrollout_uid_spoof_is_rejected_on_action_reconnect(tmp_path: Path):
    fleet, update, paths = loaded(tmp_path, 1)
    client = FakeSmpClient(paths[4], paths[5])
    client.spoof_uid_after_status = 2  # initial inventory and batch attestation pass
    report = execute_fleet_rollout(
        fleet, update, BleSmpFleetTransport(client), authorization=authorization(fleet, update)
    )
    assert report["succeeded"] is False
    assert not any(action == "upload" for _, action in client.calls)


def test_confirm_is_conditioned_on_fresh_uid_digest_and_boot_epoch(tmp_path: Path):
    fleet, update, paths = loaded(tmp_path, 1)
    client = FakeSmpClient(paths[4], paths[5])
    report = execute_fleet_rollout(
        fleet, update, BleSmpFleetTransport(client), authorization=authorization(fleet, update)
    )
    assert report["succeeded"] is True
    assert len(client.confirm_bindings) == 1
    uid, image_digest, boot_epoch = client.confirm_bindings[0]
    assert uid == "uid-0"
    assert image_digest == paths[5]
    assert type(boot_epoch) is int and boot_epoch > 1


def test_strict_dataclasses_reject_bool_as_integer():
    with pytest.raises(TypeError, match="slot"):
        SmpImage("a" * 64, True, False, False)
    with pytest.raises(TypeError, match="boot_epoch"):
        SmpStatus("uid", True, True, True, True, True, "a" * 64, True)
    with pytest.raises(TypeError, match="resume_from"):
        SmpUploadReceipt(True, True, (0, 1), 1, "a" * 64)


@pytest.mark.parametrize(
    "factory",
    [
        lambda: SmpResult(True, mutation_started=False, hardware_mutated=True),
        lambda: SmpUploadReceipt(
            True, 0, (0, 1), 1, "a" * 64,
            mutation_started=False, hardware_mutated=True,
        ),
        lambda: ActionObservation(
            True, mutation_started=False, hardware_mutated=True
        ),
    ],
)
def test_mutation_evidence_cannot_contradict_mutation_start(factory):
    with pytest.raises(ValueError, match="hardware_mutated"):
        factory()
