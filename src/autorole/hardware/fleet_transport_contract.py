"""Strict observations and authorization shared by fleet transports."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(frozen=True)
class DeviceAttestation:
    node_id: str
    hardware_uid: str
    probe_serial: str | None
    current_image_sha256: str | None
    available_transports: tuple[str, ...]
    test_boot_available: bool
    rollback_path_available: bool
    rollback_artifact_sha256: str | None
    current_mcuboot_image_sha256: str | None = None
    active_slot: int | None = None
    confirmed: bool | None = None
    self_test_available: bool | None = None
    boot_epoch: int | None = None

    def __post_init__(self) -> None:
        for field in ("node_id", "hardware_uid"):
            if not isinstance(getattr(self, field), str) or not getattr(self, field):
                raise TypeError(f"{field} must be a non-empty string")
        for field in (
            "probe_serial", "current_image_sha256", "rollback_artifact_sha256",
            "current_mcuboot_image_sha256",
        ):
            value = getattr(self, field)
            if value is not None and not isinstance(value, str):
                raise TypeError(f"{field} must be a string or None")
        if not isinstance(self.available_transports, tuple) or any(
            not isinstance(value, str) for value in self.available_transports
        ):
            raise TypeError("available_transports must be a tuple of strings")
        for field in ("test_boot_available", "rollback_path_available"):
            if type(getattr(self, field)) is not bool:
                raise TypeError(f"{field} must be bool")
        for field in ("confirmed", "self_test_available"):
            value = getattr(self, field)
            if value is not None and type(value) is not bool:
                raise TypeError(f"{field} must be bool or None")
        for field in ("active_slot", "boot_epoch"):
            value = getattr(self, field)
            if value is not None and (type(value) is not int or value < 0):
                raise TypeError(f"{field} must be a non-negative int or None")


@dataclass(frozen=True)
class ActionObservation:
    success: bool
    observed_image_sha256: str | None = None
    confirmed: bool | None = None
    mutation_started: bool | None = None
    detail: str = ""
    observed_mcuboot_image_sha256: str | None = None
    active_slot: int | None = None
    hardware_mutated: bool = False
    evidence_class: str = "transport_observation_unclassified"

    def __post_init__(self) -> None:
        if type(self.success) is not bool or type(self.hardware_mutated) is not bool:
            raise TypeError("success and hardware_mutated must be bool")
        for field in ("confirmed", "mutation_started"):
            value = getattr(self, field)
            if value is not None and type(value) is not bool:
                raise TypeError(f"{field} must be bool or None")
        if self.hardware_mutated and self.mutation_started is False:
            raise ValueError("hardware_mutated cannot be true when mutation_started is false")
        if self.active_slot is not None and type(self.active_slot) is not int:
            raise TypeError("active_slot must be int or None")
        for field in ("observed_image_sha256", "observed_mcuboot_image_sha256"):
            value = getattr(self, field)
            if value is not None and not isinstance(value, str):
                raise TypeError(f"{field} must be a string or None")
        if not isinstance(self.detail, str) or not isinstance(self.evidence_class, str):
            raise TypeError("detail and evidence_class must be strings")
        if not self.evidence_class:
            raise ValueError("evidence_class must be non-empty")
        if self.success and self.detail:
            raise ValueError("successful action observation cannot contain failure detail")
        if not self.success and not self.detail:
            raise ValueError("failed action observation requires detail")


@dataclass(frozen=True)
class HardwareExecutionAuthorization:
    """Explicit, hash-bound authority required by a mutating transport."""

    fleet_manifest_sha256: str
    update_manifest_sha256: str
    plan_sha256: str
    transport: str

    def __post_init__(self) -> None:
        if not all(
            isinstance(value, str) and bool(value)
            for value in (
                self.fleet_manifest_sha256, self.update_manifest_sha256,
                self.plan_sha256, self.transport,
            )
        ):
            raise TypeError("hardware execution authorization fields must be strings")


class FleetTransport(Protocol):
    name: str
    evidence_class: str
    mutates_hardware: bool

    def attest(self, node: dict[str, Any]) -> DeviceAttestation: ...
    def run_action(self, action: str, node: dict[str, Any]) -> ActionObservation: ...


__all__ = [
    "ActionObservation", "DeviceAttestation", "FleetTransport",
    "HardwareExecutionAuthorization",
]
