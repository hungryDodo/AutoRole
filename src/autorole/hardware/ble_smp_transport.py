"""Injected BLE-SMP fleet contract with no concrete BLE or network dependency."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from io import BytesIO
import os
from pathlib import Path
from typing import Any, BinaryIO, Protocol

from autorole.hardware.fleet_artifact import validated_mcuboot_binary
from autorole.hardware.fleet_executor import ActionObservation, DeviceAttestation


BLE_SMP_TRANSPORT = "ble_smp"


def _exact_bool(value: Any, field: str) -> None:
    if type(value) is not bool:
        raise TypeError(f"{field} must be bool")


def _integer(value: Any, field: str, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise TypeError(f"{field} must be an int >= {minimum}")
    return value


def _digest(value: Any, field: str) -> str:
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError(f"BLE SMP requires explicit {field}")
    try:
        int(value, 16)
    except ValueError as exc:
        raise ValueError(f"BLE SMP requires explicit {field}") from exc
    return value.lower()


@dataclass(frozen=True)
class SmpImage:
    mcuboot_image_sha256: str
    slot: int
    active: bool
    confirmed: bool

    def __post_init__(self) -> None:
        _digest(self.mcuboot_image_sha256, "SMP image digest")
        _integer(self.slot, "SMP image slot")
        _exact_bool(self.active, "SMP image active")
        _exact_bool(self.confirmed, "SMP image confirmed")


@dataclass(frozen=True)
class SmpStatus:
    hardware_uid: str
    authenticated: bool
    test_boot_available: bool
    self_test_available: bool
    self_test_passed: bool
    rollback_path_available: bool
    active_mcuboot_image_sha256: str
    boot_epoch: int
    self_test_mcuboot_image_sha256: str | None = None
    self_test_boot_epoch: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.hardware_uid, str) or not self.hardware_uid:
            raise TypeError("hardware_uid must be a non-empty string")
        for field in (
            "authenticated",
            "test_boot_available",
            "self_test_available",
            "self_test_passed",
            "rollback_path_available",
        ):
            _exact_bool(getattr(self, field), field)
        _digest(self.active_mcuboot_image_sha256, "status active image digest")
        _integer(self.boot_epoch, "boot_epoch")
        if self.self_test_mcuboot_image_sha256 is not None:
            _digest(self.self_test_mcuboot_image_sha256, "self-test image digest")
        if self.self_test_boot_epoch is not None:
            _integer(self.self_test_boot_epoch, "self_test_boot_epoch")


@dataclass(frozen=True)
class SmpResult:
    success: bool
    mutation_started: bool | None = None
    hardware_mutated: bool = False
    evidence_class: str = "injected_client_no_hardware_evidence"
    detail: str = ""

    def __post_init__(self) -> None:
        _exact_bool(self.success, "SMP result success")
        if self.mutation_started is not None:
            _exact_bool(self.mutation_started, "SMP result mutation_started")
        _exact_bool(self.hardware_mutated, "SMP result hardware_mutated")
        if self.hardware_mutated and self.mutation_started is False:
            raise ValueError("hardware_mutated cannot be true when mutation_started is false")
        if not isinstance(self.evidence_class, str) or not self.evidence_class:
            raise TypeError("SMP result evidence_class must be a non-empty string")
        if not isinstance(self.detail, str):
            raise TypeError("SMP result detail must be a string")
        if self.success == bool(self.detail):
            raise ValueError("SMP result success/detail are incoherent")


@dataclass(frozen=True)
class SmpUploadReceipt:
    success: bool
    resume_from: int
    offsets: tuple[int, ...]
    total_bytes: int
    final_mcuboot_image_sha256: str | None
    mutation_started: bool | None = None
    hardware_mutated: bool = False
    evidence_class: str = "injected_client_no_hardware_evidence"
    detail: str = ""

    def __post_init__(self) -> None:
        _exact_bool(self.success, "upload success")
        _integer(self.resume_from, "upload resume_from")
        _integer(self.total_bytes, "upload total_bytes", minimum=1)
        if not isinstance(self.offsets, tuple) or not self.offsets:
            raise TypeError("upload offsets must be a non-empty tuple")
        for offset in self.offsets:
            _integer(offset, "upload offset")
        if self.final_mcuboot_image_sha256 is not None:
            _digest(self.final_mcuboot_image_sha256, "upload final image digest")
        if self.mutation_started is not None:
            _exact_bool(self.mutation_started, "upload mutation_started")
        _exact_bool(self.hardware_mutated, "upload hardware_mutated")
        if self.hardware_mutated and self.mutation_started is False:
            raise ValueError("hardware_mutated cannot be true when mutation_started is false")
        if not isinstance(self.evidence_class, str) or not self.evidence_class:
            raise TypeError("upload evidence_class must be a non-empty string")
        if not isinstance(self.detail, str):
            raise TypeError("upload detail must be a string")
        if self.success == bool(self.detail):
            raise ValueError("upload success/detail are incoherent")


class SmpClient(Protocol):
    evidence_class: str
    hardware_io: bool

    def connect(self, node: dict[str, Any]) -> SmpResult: ...
    def status(self, node: dict[str, Any]) -> SmpStatus: ...
    def image_list(self, node: dict[str, Any]) -> tuple[SmpImage, ...]: ...
    def upload_offset(self, node: dict[str, Any], digest: str) -> int: ...
    def upload(
        self,
        node: dict[str, Any],
        artifact: BinaryIO,
        *,
        resume_from: int,
        total_bytes: int,
        host_artifact_sha256: str,
        mcuboot_image_sha256: str,
    ) -> SmpUploadReceipt: ...
    def request_test_boot(
        self, node: dict[str, Any], *, hardware_uid: str, digest: str, boot_epoch: int
    ) -> SmpResult: ...
    def reset(self, node: dict[str, Any]) -> SmpResult: ...
    def confirm(
        self, node: dict[str, Any], *, hardware_uid: str, digest: str, boot_epoch: int
    ) -> SmpResult: ...


def _require_ble_contract(node: dict[str, Any]) -> dict[str, Any]:
    if node.get("selected_transport") != BLE_SMP_TRANSPORT:
        raise ValueError("BLE SMP adapter received another transport")
    if node.get("probe_serial") is not None:
        raise ValueError("BLE SMP cannot attest a DK J-Link probe serial")
    rollback = node.get("rollback")
    if not isinstance(rollback, dict):
        raise ValueError("BLE SMP requires an explicit rollback contract")
    fields: dict[str, Any] = {
        "current_host": node.get("current_image_sha256"),
        "current_device": node.get("current_mcuboot_image_sha256"),
        "target_host": node.get("target_image_sha256"),
        "target_device": node.get("target_mcuboot_image_sha256"),
        "rollback_host": rollback.get("artifact_sha256"),
        "rollback_device": rollback.get("mcuboot_image_sha256"),
    }
    for key in tuple(fields):
        fields[key] = _digest(fields[key], key)
    for prefix in ("current", "target", "rollback"):
        if fields[f"{prefix}_host"] == fields[f"{prefix}_device"]:
            raise ValueError(f"BLE SMP rejects conflated {prefix} host/device SHA-256")
    if fields["current_device"] != fields["rollback_device"]:
        raise ValueError("BLE SMP rollback digest does not match current device digest")
    for prefix, source in (("target", node), ("rollback", rollback)):
        resolved = source.get("artifact_resolved_path")
        if not isinstance(resolved, str) or not Path(resolved).is_absolute():
            raise ValueError(f"BLE SMP requires absolute {prefix} artifact identity")
        fields[f"{prefix}_path"] = resolved
        fields[f"{prefix}_size"] = _integer(
            source.get("target_image_size_bytes" if prefix == "target" else "artifact_size_bytes"),
            f"{prefix} artifact size",
            minimum=1,
        )
        fields[f"{prefix}_device_id"] = _integer(
            source.get("artifact_stat_device"), f"{prefix} artifact stat device"
        )
        fields[f"{prefix}_inode"] = _integer(
            source.get("artifact_stat_inode"), f"{prefix} artifact inode", minimum=1
        )
    return fields


def _artifact_snapshot(fields: dict[str, Any], prefix: str) -> bytes:
    path = fields[f"{prefix}_path"]
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(path, flags)
    try:
        stat = os.fstat(descriptor)
        expected = (
            fields[f"{prefix}_device_id"],
            fields[f"{prefix}_inode"],
            fields[f"{prefix}_size"],
        )
        if (stat.st_dev, stat.st_ino, stat.st_size) != expected:
            raise ValueError(f"{prefix} artifact identity changed")
        with os.fdopen(descriptor, "rb", closefd=False) as stream:
            data = stream.read()
    finally:
        os.close(descriptor)
    if hashlib.sha256(data).hexdigest() != fields[f"{prefix}_host"]:
        raise ValueError(f"{prefix} artifact SHA-256 changed")
    binary, digest = validated_mcuboot_binary(data, Path(path).suffix)
    if digest != fields[f"{prefix}_device"]:
        raise ValueError(f"{prefix} MCUboot digest changed")
    return binary


class BleSmpFleetTransport:
    name = BLE_SMP_TRANSPORT
    mutates_hardware = True

    def __init__(self, client: SmpClient):
        if not isinstance(client.evidence_class, str) or not client.evidence_class:
            raise TypeError("SMP client evidence_class must be a non-empty string")
        _exact_bool(client.hardware_io, "SMP client hardware_io")
        self._client = client
        self.evidence_class = client.evidence_class
        self._hardware_io = client.hardware_io
        self.hardware_io_executed = False

    def _result_observation(self, result: SmpResult) -> ActionObservation:
        return ActionObservation(
            success=result.success,
            mutation_started=result.mutation_started,
            hardware_mutated=result.hardware_mutated and self._hardware_io,
            evidence_class=result.evidence_class,
            detail=result.detail,
        )

    def _connect_state(
        self,
        node: dict[str, Any],
        *,
        expected_digest: str | None,
        confirmed: bool | None,
    ) -> tuple[SmpStatus, SmpImage]:
        self.hardware_io_executed |= self._hardware_io
        connected = self._client.connect(node)
        if not connected.success:
            raise ValueError(connected.detail)
        status = self._client.status(node)
        if not status.authenticated or status.hardware_uid != node["hardware_uid"]:
            raise ValueError("authenticated BLE SMP hardware UID mismatch")
        images = self._client.image_list(node)
        if not isinstance(images, tuple) or any(not isinstance(image, SmpImage) for image in images):
            raise TypeError("SMP image_list must return a tuple of SmpImage")
        active = [image for image in images if image.active]
        if len(active) != 1 or active[0].slot != 0:
            raise ValueError("BLE SMP must report exactly one active slot-zero image")
        image = active[0]
        if status.active_mcuboot_image_sha256 != image.mcuboot_image_sha256:
            raise ValueError("SMP status/image-list active digest mismatch")
        if expected_digest is not None and image.mcuboot_image_sha256 != expected_digest:
            raise ValueError("SMP active image digest mismatch")
        if confirmed is not None and image.confirmed is not confirmed:
            raise ValueError("SMP active image confirmation mismatch")
        return status, image

    def _preflight(self, node: dict[str, Any]) -> tuple[dict[str, Any], SmpStatus, SmpImage]:
        fields = _require_ble_contract(node)
        _artifact_snapshot(fields, "target")
        _artifact_snapshot(fields, "rollback")
        status, image = self._connect_state(
            node, expected_digest=fields["current_device"], confirmed=True
        )
        return fields, status, image

    def attest(self, node: dict[str, Any]) -> DeviceAttestation:
        fields, status, image = self._preflight(node)
        return DeviceAttestation(
            node_id=node["node_id"], hardware_uid=status.hardware_uid, probe_serial=None,
            current_image_sha256=None,
            available_transports=(BLE_SMP_TRANSPORT,),
            test_boot_available=status.test_boot_available,
            self_test_available=status.self_test_available,
            rollback_path_available=status.rollback_path_available,
            rollback_artifact_sha256=None,
            current_mcuboot_image_sha256=image.mcuboot_image_sha256,
            active_slot=image.slot, confirmed=image.confirmed, boot_epoch=status.boot_epoch,
        )

    def _image_observation(
        self,
        image: SmpImage,
        expected: str,
        confirmed: bool,
        *,
        mutation_started: bool | None = None,
        hardware_mutated: bool = False,
        evidence_class: str | None = None,
    ) -> ActionObservation:
        success = image.mcuboot_image_sha256 == expected and image.confirmed is confirmed
        return ActionObservation(
            success=success,
            observed_mcuboot_image_sha256=image.mcuboot_image_sha256,
            active_slot=image.slot,
            confirmed=image.confirmed,
            mutation_started=mutation_started,
            hardware_mutated=hardware_mutated,
            evidence_class=evidence_class or self.evidence_class,
            detail="" if success else "MCUboot active-image state mismatch",
        )

    def _validate_receipt(
        self, receipt: SmpUploadReceipt, *, resume: int, total: int, digest: str
    ) -> None:
        if receipt.resume_from != resume or receipt.total_bytes != total:
            raise ValueError("upload receipt resume/total mismatch")
        if receipt.offsets[0] != resume or receipt.offsets[-1] != total:
            raise ValueError("upload receipt does not cover resume through total")
        if any(left >= right for left, right in zip(receipt.offsets, receipt.offsets[1:])):
            raise ValueError("upload receipt offsets are not strictly monotonic")
        if receipt.final_mcuboot_image_sha256 != digest:
            raise ValueError("upload receipt final digest mismatch")

    def run_action(self, action: str, node: dict[str, Any]) -> ActionObservation:
        fields = _require_ble_contract(node)
        target_data = _artifact_snapshot(fields, "target")
        _artifact_snapshot(fields, "rollback")
        try:
            if action in {"transfer_and_verify_hash", "test_boot_unconfirmed_image"}:
                status, image = self._connect_state(
                    node, expected_digest=fields["current_device"], confirmed=True
                )
            elif action == "restore_or_reboot_previous_confirmed_image":
                status, image = self._connect_state(node, expected_digest=None, confirmed=None)
                if image.mcuboot_image_sha256 not in {
                    fields["current_device"], fields["target_device"]
                } or (image.mcuboot_image_sha256 == fields["target_device"] and image.confirmed):
                    raise ValueError("rollback pre-state is unsafe")
            else:
                status, image = self._connect_state(
                    node, expected_digest=fields["target_device"],
                    confirmed=(action == "verify_confirmed_target_hash"),
                )
        except (TypeError, ValueError) as exc:
            return ActionObservation(False, detail=str(exc), evidence_class=self.evidence_class)

        if action == "transfer_and_verify_hash":
            resume = self._client.upload_offset(node, fields["target_device"])
            _integer(resume, "upload resume offset")
            if resume > len(target_data):
                return ActionObservation(False, detail="upload resume exceeds artifact", evidence_class=self.evidence_class)
            artifact_stream = BytesIO(target_data)
            artifact_stream.seek(resume)
            receipt = self._client.upload(
                node, artifact_stream, resume_from=resume, total_bytes=len(target_data),
                host_artifact_sha256=fields["target_host"],
                mcuboot_image_sha256=fields["target_device"],
            )
            if not isinstance(receipt, SmpUploadReceipt):
                return ActionObservation(False, detail="invalid upload receipt type", evidence_class=self.evidence_class)
            if not receipt.success:
                return ActionObservation(
                    False, mutation_started=receipt.mutation_started,
                    hardware_mutated=receipt.hardware_mutated and self._hardware_io,
                    evidence_class=receipt.evidence_class, detail=receipt.detail,
                )
            try:
                self._validate_receipt(
                    receipt, resume=resume, total=len(target_data), digest=fields["target_device"]
                )
                _, _ = self._connect_state(
                    node, expected_digest=fields["current_device"], confirmed=True
                )
                staged = [
                    item for item in self._client.image_list(node)
                    if item.mcuboot_image_sha256 == fields["target_device"]
                ]
                if len(staged) != 1 or staged[0].slot != 1 or staged[0].active or staged[0].confirmed:
                    raise ValueError("secondary image must be inactive, unconfirmed slot one")
            except (TypeError, ValueError) as exc:
                return ActionObservation(
                    False, mutation_started=True,
                    hardware_mutated=receipt.hardware_mutated and self._hardware_io,
                    evidence_class=receipt.evidence_class, detail=str(exc),
                )
            return ActionObservation(
                True, mutation_started=True,
                hardware_mutated=receipt.hardware_mutated and self._hardware_io,
                evidence_class=receipt.evidence_class,
            )

        if action == "test_boot_unconfirmed_image":
            if not status.test_boot_available:
                return ActionObservation(
                    False, detail="test boot capability disappeared",
                    evidence_class=self.evidence_class,
                )
            result = self._client.request_test_boot(
                node, hardware_uid=status.hardware_uid,
                digest=fields["target_device"], boot_epoch=status.boot_epoch,
            )
            if not result.success:
                return self._result_observation(result)
            reset = self._client.reset(node)
            if not reset.success:
                return self._result_observation(reset)
            try:
                next_status, next_image = self._connect_state(
                    node, expected_digest=fields["target_device"], confirmed=False
                )
                if next_status.boot_epoch <= status.boot_epoch:
                    raise ValueError("test boot did not advance boot epoch")
            except (TypeError, ValueError) as exc:
                return ActionObservation(False, mutation_started=True, detail=str(exc), evidence_class=self.evidence_class)
            return self._image_observation(
                next_image, fields["target_device"], False,
                mutation_started=True,
                hardware_mutated=(
                    (result.hardware_mutated or reset.hardware_mutated)
                    and self._hardware_io
                ),
                evidence_class=reset.evidence_class,
            )

        if action == "run_target_self_test":
            passed = (
                status.self_test_available and status.self_test_passed
                and status.self_test_mcuboot_image_sha256 == image.mcuboot_image_sha256
                and status.self_test_boot_epoch == status.boot_epoch
            )
            return ActionObservation(
                passed, evidence_class=self.evidence_class,
                detail="" if passed else "self-test is not bound to UID, image digest, and boot epoch",
            )
        if action == "verify_unconfirmed_target_hash":
            return self._image_observation(image, fields["target_device"], False)
        if action == "request_confirmation_after_batch_barrier":
            result = self._client.confirm(
                node, hardware_uid=status.hardware_uid,
                digest=image.mcuboot_image_sha256, boot_epoch=status.boot_epoch,
            )
            return self._result_observation(result)
        if action == "verify_confirmed_target_hash":
            reset = self._client.reset(node)
            if not reset.success:
                return self._result_observation(reset)
            try:
                next_status, next_image = self._connect_state(
                    node, expected_digest=fields["target_device"], confirmed=True
                )
                if next_status.boot_epoch <= status.boot_epoch:
                    raise ValueError("confirmed reboot did not advance boot epoch")
            except (TypeError, ValueError) as exc:
                return ActionObservation(False, mutation_started=True, detail=str(exc), evidence_class=self.evidence_class)
            return self._image_observation(
                next_image, fields["target_device"], True,
                mutation_started=True,
                hardware_mutated=reset.hardware_mutated and self._hardware_io,
                evidence_class=reset.evidence_class,
            )
        if action == "restore_or_reboot_previous_confirmed_image":
            reset = self._client.reset(node)
            if not reset.success:
                return self._result_observation(reset)
            try:
                next_status, next_image = self._connect_state(
                    node, expected_digest=fields["current_device"], confirmed=True
                )
                if next_status.boot_epoch <= status.boot_epoch:
                    raise ValueError("rollback reboot did not advance boot epoch")
            except (TypeError, ValueError) as exc:
                return ActionObservation(False, mutation_started=True, detail=str(exc), evidence_class=self.evidence_class)
            return self._image_observation(
                next_image, fields["current_device"], True,
                mutation_started=True,
                hardware_mutated=reset.hardware_mutated and self._hardware_io,
                evidence_class=reset.evidence_class,
            )
        return ActionObservation(False, detail=f"unsupported BLE SMP action: {action}", evidence_class=self.evidence_class)


__all__ = [
    "BLE_SMP_TRANSPORT", "BleSmpFleetTransport", "SmpClient", "SmpImage",
    "SmpResult", "SmpStatus", "SmpUploadReceipt",
]
