"""Pure five-node wired-service orchestration with injected hardware actions.

The public CLI may only render the plan.  Tests and a future explicitly authorized
adapter can inject actions; this module deliberately owns no serial, PPK2, OpenOCD,
power, network, or device-discovery interface.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from autorole.hardware.exact_power_session import ExactPowerSession
from autorole.hardware.inventory import BoardRecord
from autorole.hardware.mailbox_phase_profile import parse_boot_contract


SCHEMA = "autorole.five-node-wired-service"
MEASUREMENT_NODE_ID = 3
EXPECTED_NODE_IDS = tuple(range(5))


def _sha256(value: object, field: str) -> str:
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError(f"{field} must be a SHA-256 hex string")
    try:
        int(value, 16)
    except ValueError as exc:
        raise ValueError(f"{field} must be a SHA-256 hex string") from exc
    return value.lower()


@dataclass(frozen=True)
class WiredServiceNode:
    """Hash and BOOT identity required for one explicitly selected probe."""

    node_id: int
    probe_serial: str
    hex_sha256: str
    expected_boot: str

    def __post_init__(self) -> None:
        if self.node_id not in EXPECTED_NODE_IDS:
            raise ValueError("node_id must be one of 0..4")
        if not isinstance(self.probe_serial, str) or not self.probe_serial:
            raise ValueError("probe_serial must be non-empty")
        object.__setattr__(self, "hex_sha256", _sha256(self.hex_sha256, "hex_sha256"))
        boot = parse_boot_contract(self.expected_boot)
        if boot["node"] != self.node_id:
            raise ValueError("expected BOOT node does not match node_id")

    @property
    def boot_contract(self) -> dict[str, int | str]:
        return parse_boot_contract(self.expected_boot)

    @classmethod
    def from_board_farm_record(
        cls, record: BoardRecord, *, hex_sha256: str, expected_boot: str
    ) -> "WiredServiceNode":
        """Reuse the stable node/probe mapping consumed by ``board_farm.py``."""
        return cls(
            node_id=record.node_id,
            probe_serial=record.probe_serial,
            hex_sha256=hex_sha256,
            expected_boot=expected_boot,
        )

    def as_dict(self) -> dict[str, object]:
        return {
            "node_id": self.node_id,
            "probe_serial": self.probe_serial,
            "hex_sha256": self.hex_sha256,
            "expected_boot": self.expected_boot,
        }


@dataclass(frozen=True)
class ExactServiceBinding:
    """The exact-session subset used to prevent relabelling node-3 service work."""

    node_id: int
    probe_serial: str
    hex_sha256: str
    ppk2_serial: str

    def __post_init__(self) -> None:
        if self.node_id != MEASUREMENT_NODE_ID:
            raise ValueError("the exact PPK2 service node must be node 3")
        for field in ("probe_serial", "ppk2_serial"):
            if not isinstance(getattr(self, field), str) or not getattr(self, field):
                raise ValueError(f"{field} must be non-empty")
        object.__setattr__(self, "hex_sha256", _sha256(self.hex_sha256, "hex_sha256"))

    @classmethod
    def from_exact_power_session(cls, session: ExactPowerSession) -> "ExactServiceBinding":
        return cls(
            node_id=session.node_id,
            probe_serial=session.probe_serial,
            hex_sha256=session.hex_sha256,
            ppk2_serial=session.ppk2_serial,
        )

    def as_dict(self) -> dict[str, object]:
        return {
            "node_id": self.node_id,
            "probe_serial": self.probe_serial,
            "hex_sha256": self.hex_sha256,
            "ppk2_serial": self.ppk2_serial,
        }


@dataclass(frozen=True)
class WiredServicePlan:
    nodes: tuple[WiredServiceNode, ...]
    exact_service: ExactServiceBinding

    def __post_init__(self) -> None:
        by_id = {node.node_id: node for node in self.nodes}
        if len(by_id) != len(self.nodes) or tuple(sorted(by_id)) != EXPECTED_NODE_IDS:
            raise ValueError("plan must contain exactly one node for every ID 0..4")
        dut = by_id[MEASUREMENT_NODE_ID]
        exact = self.exact_service
        if (dut.probe_serial, dut.hex_sha256) != (exact.probe_serial, exact.hex_sha256):
            raise ValueError("node-3 exact service must match its probe and HEX identity")

    @property
    def ordered_nodes(self) -> tuple[WiredServiceNode, ...]:
        return tuple(sorted(self.nodes, key=lambda node: node.node_id))

    def as_dict(self) -> dict[str, object]:
        return {
            "schema": SCHEMA,
            "schema_version": 1,
            "nodes": [node.as_dict() for node in self.ordered_nodes],
            "exact_service": self.exact_service.as_dict(),
        }


@dataclass(frozen=True)
class ServiceObservation:
    success: bool
    node_id: int
    probe_serial: str
    hex_sha256: str
    detail: str = ""

    def __post_init__(self) -> None:
        if type(self.success) is not bool:
            raise TypeError("success must be bool")
        object.__setattr__(self, "hex_sha256", _sha256(self.hex_sha256, "hex_sha256"))
        if self.success and self.detail:
            raise ValueError("successful service observation cannot contain detail")
        if not self.success and not self.detail:
            raise ValueError("failed service observation requires detail")


class WiredServiceExecutor(Protocol):
    """Hardware adapter protocol; production binding is intentionally absent."""

    def program_verify(self, node: WiredServiceNode) -> ServiceObservation: ...

    def run_exact_session(self, exact: ExactServiceBinding) -> ServiceObservation: ...

    def await_boot(self, node: WiredServiceNode) -> str: ...

    def force_node3_off(self, exact: ExactServiceBinding) -> None: ...


def wired_service_dry_plan(plan: WiredServicePlan) -> dict[str, object]:
    """Return a device-free plan; this function owns no hardware dependencies."""
    operations = []
    for node in plan.ordered_nodes:
        operations.append(
            {
                "node_id": node.node_id,
                "probe_serial": node.probe_serial,
                "hex_sha256": node.hex_sha256,
                "action": "exact_ppk_service" if node.node_id == MEASUREMENT_NODE_ID else "program_verify",
            }
        )
    return {
        **plan.as_dict(),
        "dry_run": True,
        "hardware_mutated": False,
        "not_physical_acceptance": True,
        "calibrated": False,
        "one_ppk_one_dut": True,
        "measurement_node_id": MEASUREMENT_NODE_ID,
        "execution_available": False,
        "operations": operations,
        "post_service_requirement": "fresh matching BOOT identity for every node",
    }


def _validate_observation(
    expected: WiredServiceNode | ExactServiceBinding,
    observed: ServiceObservation,
    action: str,
) -> str | None:
    if not isinstance(observed, ServiceObservation):
        return f"{action} returned an invalid observation"
    if (
        observed.node_id != expected.node_id
        or observed.probe_serial != expected.probe_serial
        or observed.hex_sha256 != expected.hex_sha256
    ):
        return f"{action} identity mismatch"
    if not observed.success:
        return f"{action} failed: {observed.detail}"
    return None


def execute_wired_service(
    plan: WiredServicePlan, executor: WiredServiceExecutor
) -> dict[str, object]:
    """Exercise an injected adapter; no concrete hardware adapter is shipped here."""
    events: list[dict[str, object]] = []
    error: str | None = None
    try:
        for node in plan.ordered_nodes:
            if node.node_id == MEASUREMENT_NODE_ID:
                action = "exact_ppk_service"
                expected: WiredServiceNode | ExactServiceBinding = plan.exact_service
                run_action = executor.run_exact_session
            else:
                action = "program_verify"
                expected = node
                run_action = executor.program_verify
            try:
                observed = run_action(expected)
                failure = _validate_observation(expected, observed, action)
            except Exception as exc:
                failure = f"{action} raised {type(exc).__name__}: {exc}"
            events.append({"node_id": node.node_id, "action": action, "success": failure is None})
            if failure is not None:
                error = failure
                break
        if error is None:
            for node in plan.ordered_nodes:
                try:
                    boot = parse_boot_contract(executor.await_boot(node))
                except (TypeError, ValueError) as exc:
                    error = f"BOOT validation failed for node {node.node_id}: {exc}"
                    events.append({"node_id": node.node_id, "action": "boot", "success": False})
                    break
                if boot != node.boot_contract:
                    error = f"BOOT identity mismatch for node {node.node_id}"
                    events.append({"node_id": node.node_id, "action": "boot", "success": False})
                    break
                events.append({"node_id": node.node_id, "action": "boot", "success": True})
    finally:
        try:
            executor.force_node3_off(plan.exact_service)
        except Exception as exc:
            if error is None:
                error = f"force_node3_off raised {type(exc).__name__}: {exc}"
            events.append({"node_id": MEASUREMENT_NODE_ID, "action": "force_node3_off", "success": False})
        else:
            events.append({"node_id": MEASUREMENT_NODE_ID, "action": "force_node3_off", "success": True})
    return {
        **wired_service_dry_plan(plan),
        "dry_run": False,
        "execution_available": False,
        "status": "complete" if error is None else "failed",
        "error": error,
        "events": events,
        "hardware_mutated": None,
        "observed_hardware_mutation": None,
        "hardware_mutation_attestation": "not_attested",
        "claim_scope": "injected_adapter_exercise_not_physical_acceptance",
    }


__all__ = [
    "ExactServiceBinding",
    "EXPECTED_NODE_IDS",
    "MEASUREMENT_NODE_ID",
    "SCHEMA",
    "ServiceObservation",
    "WiredServiceExecutor",
    "WiredServiceNode",
    "WiredServicePlan",
    "execute_wired_service",
    "wired_service_dry_plan",
]
