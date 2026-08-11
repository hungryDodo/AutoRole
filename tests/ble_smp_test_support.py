from __future__ import annotations

import hashlib
from pathlib import Path
import struct
from typing import BinaryIO

from intelhex import IntelHex
import yaml

from autorole.hardware.ble_smp_transport import (
    SmpImage,
    SmpResult,
    SmpStatus,
    SmpUploadReceipt,
)
from autorole.hardware.fleet_executor import HardwareExecutionAuthorization
from autorole.hardware.fleet_update import (
    build_rollout_plan,
    load_fleet_manifest,
    load_update_manifest,
)


def digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def signed_hex(path: Path, image_digest: str, payload: bytes) -> None:
    header = struct.pack(
        "<IIHHIIBBHII", 0x96F3B83D, 0, 512, 0, len(payload), 0, 1, 0, 0, 1, 0
    )
    tlv = struct.pack("<HH", 0x6907, 4 + 4 + 32 + 4 + 256)
    tlv += struct.pack("<BBH", 0x10, 0, 32) + bytes.fromhex(image_digest)
    tlv += struct.pack("<BBH", 0x20, 0, 256) + bytes(256)
    image = IntelHex()
    image.frombytes(header + bytes(512 - len(header)) + payload + tlv, offset=0xC000)
    image.write_hex_file(str(path))


def inputs(tmp_path: Path, count: int = 5):
    tmp_path.mkdir(parents=True, exist_ok=True)
    old_device, target_device = digest(b"old-mcuboot"), digest(b"target-mcuboot")
    old, target = tmp_path / "old.hex", tmp_path / "target.hex"
    signed_hex(old, old_device, b"old-payload")
    signed_hex(target, target_device, b"target-payload")
    old_host, target_host = digest(old.read_bytes()), digest(target.read_bytes())
    fleet = {
        "schema": "autorole.fleet.v1",
        "fleet_id": "ble-fixture",
        "revision": 1,
        "nodes": [
            {
                "node_id": str(index),
                "hardware_uid": f"uid-{index}",
                "current_image_sha256": old_host,
                "current_mcuboot_image_sha256": old_device,
                "transport_capabilities": ["ble_smp"],
            }
            for index in range(count)
        ],
    }
    images = [
        {
            "image_id": "old", "version": "1", "artifact_path": old.name,
            "sha256": old_host, "mcuboot_image_sha256": old_device,
            "size_bytes": old.stat().st_size,
        },
        {
            "image_id": "target", "version": "2", "artifact_path": target.name,
            "sha256": target_host, "mcuboot_image_sha256": target_device,
            "size_bytes": target.stat().st_size,
        },
    ]
    update = {
        "schema": "autorole.fleet-update.v2", "update_id": "ble-update",
        "revision": 1, "fleet_id": fleet["fleet_id"], "fleet_revision": 1,
        "images": images,
        "targets": [
            {
                "node_id": str(index), "hardware_uid": f"uid-{index}",
                "expected_current_image_sha256": old_host,
                "expected_current_mcuboot_image_sha256": old_device,
                "image_id": "target", "rollback_image_id": "old",
            }
            for index in range(count)
        ],
        "rollout": {
            "batch_size": 2, "canary_size": 1, "transport_preference": ["ble_smp"],
            "require_test_boot": True, "require_self_test": True,
            "require_confirmation": True, "rollback_on_failure": True,
            "halt_on_failure": True,
        },
    }
    fleet_path, update_path = tmp_path / "fleet.yaml", tmp_path / "update.yaml"
    fleet_path.write_text(yaml.safe_dump(fleet), encoding="utf-8")
    update_path.write_text(yaml.safe_dump(update), encoding="utf-8")
    return fleet_path, update_path, fleet, update, old_device, target_device


def loaded(tmp_path: Path, count: int = 5):
    paths = inputs(tmp_path, count)
    return load_fleet_manifest(paths[0]), load_update_manifest(paths[1]), paths


def authorization(fleet, update) -> HardwareExecutionAuthorization:
    plan = build_rollout_plan(fleet, update)
    return HardwareExecutionAuthorization(
        fleet.manifest_sha256, update.manifest_sha256, plan["plan_sha256"], "ble_smp"
    )


class FakeSmpClient:
    evidence_class = "deterministic_fake_smp_no_io"
    hardware_io = False

    def __init__(self, old: str, target: str):
        self.old, self.target = old, target
        self.fail: tuple[str, str] | None = None
        self.unauthenticated = False
        self.test_boot_available = True
        self.self_test_available = True
        self.self_test_fails: set[str] = set()
        self.drop_stage: set[str] = set()
        self.invalid_secondary: str | None = None
        self.corrupt_after_test: set[str] = set()
        self.corrupt_after_confirm: set[str] = set()
        self.spoof_uid_after_status: int | None = None
        self.status_count = 0
        self.resume_offset: int = 0
        self.receipt_attack: str | None = None
        self.calls: list[tuple[str, str]] = []
        self.confirm_bindings: list[tuple[str, str, int]] = []
        self.upload_prefix = b""
        self.upload_total_bytes: int | None = None
        self.upload_host_sha256: str | None = None
        self.state: dict[str, dict[str, object]] = {}

    def _node(self, node: dict) -> dict[str, object]:
        return self.state.setdefault(
            node["node_id"],
            {"active": self.old, "confirmed": True, "staged": False,
             "test": False, "epoch": 1},
        )

    def _result(self, node: dict, action: str, mutation: bool | None = None) -> SmpResult:
        self.calls.append((node["node_id"], action))
        if self.fail == (node["node_id"], action):
            return SmpResult(False, mutation, detail=f"injected {action}")
        return SmpResult(True, mutation)

    def connect(self, node: dict) -> SmpResult:
        return self._result(node, "connect", False)

    def status(self, node: dict) -> SmpStatus:
        self.calls.append((node["node_id"], "status"))
        self.status_count += 1
        state = self._node(node)
        active, epoch = str(state["active"]), int(state["epoch"])
        spoofed = (
            self.spoof_uid_after_status is not None
            and self.status_count > self.spoof_uid_after_status
        )
        self_test_passed = node["node_id"] not in self.self_test_fails
        return SmpStatus(
            "spoofed" if spoofed else node["hardware_uid"],
            not self.unauthenticated, self.test_boot_available,
            self.self_test_available, self_test_passed, True, active, epoch,
            active if self_test_passed else None,
            epoch if self_test_passed else None,
        )

    def image_list(self, node: dict) -> tuple[SmpImage, ...]:
        self.calls.append((node["node_id"], "image_list"))
        state = self._node(node)
        active, confirmed = str(state["active"]), bool(state["confirmed"])
        result = [SmpImage(active, 0, True, confirmed)]
        if bool(state["staged"]) and active != self.target:
            slot = 0 if self.invalid_secondary == "slot" else 1
            is_active = self.invalid_secondary == "active"
            is_confirmed = self.invalid_secondary == "confirmed"
            result.append(SmpImage(self.target, slot, is_active, is_confirmed))
        elif active == self.target:
            result.append(SmpImage(self.old, 1, False, True))
        return tuple(result)

    def upload_offset(self, node: dict, digest_value: str) -> int:
        self.calls.append((node["node_id"], "upload_offset"))
        return self.resume_offset

    def upload(
        self, node: dict, artifact: BinaryIO, *, resume_from: int, total_bytes: int,
        host_artifact_sha256: str, mcuboot_image_sha256: str,
    ) -> SmpUploadReceipt:
        self.calls.append((node["node_id"], "upload"))
        uploaded = artifact.read()
        self.upload_prefix = uploaded[:4] if resume_from == 0 else b""
        self.upload_total_bytes = total_bytes
        self.upload_host_sha256 = host_artifact_sha256
        if self.fail == (node["node_id"], "upload"):
            return SmpUploadReceipt(
                False, resume_from, (resume_from,), total_bytes, None, None,
                detail="injected upload",
            )
        if node["node_id"] not in self.drop_stage:
            self._node(node)["staged"] = True
        offsets = (resume_from, total_bytes) if resume_from < total_bytes else (total_bytes,)
        receipt_total, final = total_bytes, mcuboot_image_sha256
        if self.receipt_attack == "offset":
            offsets = (resume_from, resume_from)
        elif self.receipt_attack == "total":
            receipt_total += 1
        elif self.receipt_attack == "digest":
            final = self.old
        return SmpUploadReceipt(
            True, resume_from, offsets, receipt_total, final, True,
            evidence_class=self.evidence_class,
        )

    def request_test_boot(
        self, node: dict, *, hardware_uid: str, digest: str, boot_epoch: int
    ) -> SmpResult:
        result = self._result(node, "request_test_boot", True)
        state = self._node(node)
        if result.success and hardware_uid == node["hardware_uid"] and digest == self.target:
            if boot_epoch == state["epoch"] and bool(state["staged"]):
                state["test"] = True
        return result

    def reset(self, node: dict) -> SmpResult:
        result = self._result(node, "reset", True)
        if not result.success:
            return result
        state = self._node(node)
        state["epoch"] = int(state["epoch"]) + 1
        if bool(state["test"]):
            state.update(active=self.target, confirmed=False, test=False)
            if node["node_id"] in self.corrupt_after_test:
                state["active"] = self.old
        elif state["active"] == self.target and not bool(state["confirmed"]):
            state.update(active=self.old, confirmed=True, staged=False)
        elif node["node_id"] in self.corrupt_after_confirm:
            state.update(active=self.old, confirmed=True, staged=False)
        return result

    def confirm(
        self, node: dict, *, hardware_uid: str, digest: str, boot_epoch: int
    ) -> SmpResult:
        result = self._result(node, "confirm", True)
        state = self._node(node)
        self.confirm_bindings.append((hardware_uid, digest, boot_epoch))
        if result.success and hardware_uid == node["hardware_uid"]:
            if digest == state["active"] and boot_epoch == state["epoch"]:
                state["confirmed"] = True
        return result
