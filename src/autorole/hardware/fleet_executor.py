"""Fail-closed transport boundary for fleet rollout execution.

The state machine is transport agnostic.  A transport must attest every target before
the first update action, and hardware-mutating transports require explicit authority.
No concrete USB, SWD, BLE, or Mesh adapter is enabled in this module.
"""

from __future__ import annotations

from dataclasses import asdict, replace
from typing import Any

from autorole.hardware.fleet_manifest import (
    FleetManifest,
    UpdateManifest,
    canonical_sha256,
    node_sort_key,
)
from autorole.hardware.fleet_update import build_rollout_plan
from autorole.hardware.fleet_transport_contract import (
    ActionObservation,
    DeviceAttestation,
    FleetTransport,
    HardwareExecutionAuthorization,
)


EXECUTION_SCHEMA = "autorole.fleet-rollout-execution.v1"
_ROLLBACK_STATES = {
    "image_staged",
    "test_boot_passed",
    "self_test_passed",
    "target_hash_verified",
    "rollback_required",
}


def _attest_node(node: dict[str, Any], observed: DeviceAttestation, transport: str) -> None:
    expected: dict[str, Any] = {
        "node_id": node["node_id"],
        "hardware_uid": node["hardware_uid"],
        "probe_serial": node["probe_serial"],
    }
    if node.get("current_mcuboot_image_sha256") is None:
        expected["current_image_sha256"] = node["current_image_sha256"]
        expected["rollback_artifact_sha256"] = node["rollback"]["artifact_sha256"]
    actual = asdict(observed)
    mismatches = [name for name, value in expected.items() if actual[name] != value]
    if mismatches:
        raise ValueError(
            f"runtime attestation mismatch for node {node['node_id']}: {mismatches}"
        )
    if transport not in observed.available_transports:
        raise ValueError(
            f"runtime transport {transport!r} is unavailable for node {node['node_id']}"
        )
    if not observed.test_boot_available:
        raise ValueError(f"test boot is unavailable for node {node['node_id']}")
    if observed.self_test_available is False:
        raise ValueError(f"self test is unavailable for node {node['node_id']}")
    if not observed.rollback_path_available:
        raise ValueError(f"rollback path is unavailable for node {node['node_id']}")
    current_mcuboot = node.get("current_mcuboot_image_sha256")
    if current_mcuboot is None:
        return
    if observed.current_mcuboot_image_sha256 != current_mcuboot:
        raise ValueError(
            f"runtime MCUboot image mismatch for node {node['node_id']}"
        )
    if observed.active_slot != 0 or observed.confirmed is not True:
        raise ValueError(
            f"runtime MCUboot slot/confirmation state is invalid for node {node['node_id']}"
        )


def _validated_observation(
    action: str,
    node: dict[str, Any],
    observation: ActionObservation,
) -> ActionObservation:
    if not isinstance(observation, ActionObservation):
        return ActionObservation(False, detail="transport returned an invalid observation")
    if not observation.success:
        return observation
    expected_hash = None
    expected_mcuboot_hash = None
    expected_confirmed = None
    if action == "verify_unconfirmed_target_hash":
        expected_hash = node["target_image_sha256"]
        expected_mcuboot_hash = node.get("target_mcuboot_image_sha256")
        expected_confirmed = False if expected_mcuboot_hash is not None else None
    elif action == "verify_confirmed_target_hash":
        expected_hash = node["target_image_sha256"]
        expected_mcuboot_hash = node.get("target_mcuboot_image_sha256")
        expected_confirmed = True
    elif action == "restore_or_reboot_previous_confirmed_image":
        expected_hash = node["current_image_sha256"]
        expected_mcuboot_hash = node.get("current_mcuboot_image_sha256")
        expected_confirmed = True if expected_mcuboot_hash is not None else None
    if expected_mcuboot_hash is not None:
        expected_hash = None
    if expected_hash is not None and observation.observed_image_sha256 != expected_hash:
        return replace(
            observation,
            success=False,
            detail=f"observed image SHA does not match {expected_hash}",
        )
    if expected_confirmed is not None and observation.confirmed is not expected_confirmed:
        return replace(
            observation,
            success=False,
            detail="transport did not attest the confirmed state",
        )
    if (
        expected_mcuboot_hash is not None
        and observation.observed_mcuboot_image_sha256 != expected_mcuboot_hash
    ):
        return replace(
            observation,
            success=False,
            detail=f"observed MCUboot image SHA does not match {expected_mcuboot_hash}",
        )
    if expected_mcuboot_hash is not None and observation.active_slot != 0:
        return replace(
            observation,
            success=False,
            detail="transport did not attest active MCUboot slot zero",
        )
    return observation


def execute_fleet_rollout(
    fleet: FleetManifest,
    update: UpdateManifest,
    transport: FleetTransport,
    *,
    authorization: HardwareExecutionAuthorization | None = None,
) -> dict[str, Any]:
    """Execute a validated plan through one explicitly supplied transport.

    Fake or replay transports can run without authority.  Any adapter declaring that it
    mutates hardware requires an authorization bound to the exact manifests, plan, and
    transport before attestation begins.
    """

    transport_name = str(getattr(transport, "name", ""))
    evidence_class = str(getattr(transport, "evidence_class", ""))
    mutates_hardware = getattr(transport, "mutates_hardware", None)
    if not transport_name or not evidence_class or not isinstance(mutates_hardware, bool):
        raise ValueError("transport metadata is incomplete")
    plan = build_rollout_plan(fleet, update)
    if mutates_hardware:
        expected_authorization = HardwareExecutionAuthorization(
            fleet_manifest_sha256=fleet.manifest_sha256,
            update_manifest_sha256=update.manifest_sha256,
            plan_sha256=plan["plan_sha256"],
            transport=transport_name,
        )
        if authorization != expected_authorization:
            fields = (
                "fleet_manifest_sha256",
                "update_manifest_sha256",
                "plan_sha256",
                "transport",
            )
            mismatches = [
                name
                for name in fields
                if authorization is None
                or getattr(authorization, name) != getattr(expected_authorization, name)
            ]
            raise ValueError(
                f"hardware execution authorization mismatch: {mismatches}"
            )
    planned = [node for batch in plan["batches"] for node in batch["nodes"]]
    already_attested = [
        node
        for node in plan["already_at_target"]
        if node.get("runtime_attestation_required") is True
    ]
    attested_nodes = planned + already_attested
    selected = {node["selected_transport"] for node in attested_nodes}
    if selected and selected != {transport_name}:
        raise ValueError(
            f"executor transport {transport_name!r} does not cover selected transports {selected}"
        )

    attestations: list[dict[str, Any]] = []

    def attest(node: dict[str, Any], phase: str, batch_id: int | None) -> None:
        try:
            observed = transport.attest(node)
        except Exception as exc:
            raise ValueError(
                f"runtime attestation failed for node {node['node_id']}: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        _attest_node(node, observed, transport_name)
        attestations.append(
            {
                "phase": phase,
                "batch_id": batch_id,
                "observation": asdict(observed),
            }
        )

    for node in attested_nodes:
        attest(node, "pre_rollout_inventory", None)

    states = {node["node_id"]: "planned" for node in planned}
    states.update(
        {row["node_id"]: "already_at_target" for row in plan["already_at_target"]}
    )
    journal: list[dict[str, Any]] = []
    sequence = 0
    halted_batch: int | None = None

    def record(
        batch_id: int,
        node_id: str | None,
        action: str,
        before: str | None,
        after: str | None,
        outcome: str,
        detail: str = "",
    ) -> None:
        nonlocal sequence
        journal.append(
            {
                "sequence": sequence,
                "batch_id": batch_id,
                "node_id": node_id,
                "action": action,
                "from_state": before,
                "to_state": after,
                "outcome": outcome,
                "detail": detail,
            }
        )
        sequence += 1

    observed_hardware_mutation = False
    observation_evidence: set[str] = set()

    def observe(action: str, node: dict[str, Any]) -> ActionObservation:
        nonlocal observed_hardware_mutation
        try:
            raw = transport.run_action(action, node)
        except Exception as exc:  # transport faults become explicit failed observations
            raw = ActionObservation(False, detail=f"{type(exc).__name__}: {exc}")
        validated = _validated_observation(action, node, raw)
        observed_hardware_mutation |= validated.hardware_mutated
        observation_evidence.add(validated.evidence_class)
        return validated

    def step(batch_id: int, node: dict[str, Any], action: str) -> bool:
        spec = next(item for item in node["success_path"] if item["action"] == action)
        node_id = node["node_id"]
        before = states[node_id]
        if before != spec["requires_state"]:
            raise ValueError(
                f"executor state mismatch for node {node_id}: "
                f"{before} != {spec['requires_state']}"
            )
        result = observe(action, node)
        after = spec["success_state"] if result.success else spec["failure_state"]
        if (
            not result.success and result.hardware_mutated
            and after not in {"rollback_required", "manual_recovery_required"}
        ):
            after = "rollback_required"
        elif (
            action == "transfer_and_verify_hash" and not result.success
            and result.mutation_started is not False
        ):
            after = "rollback_required"
        states[node_id] = after
        record(
            batch_id,
            node_id,
            action,
            before,
            after,
            "transport_success" if result.success else "transport_failure",
            result.detail,
        )
        return result.success

    def rollback(batch_id: int, node: dict[str, Any], reason: str) -> None:
        node_id = node["node_id"]
        before = states[node_id]
        if before not in _ROLLBACK_STATES:
            return
        if before != "rollback_required":
            states[node_id] = "rollback_required"
            record(
                batch_id,
                node_id,
                "mark_rollback_required",
                before,
                "rollback_required",
                reason,
            )
        result = observe("restore_or_reboot_previous_confirmed_image", node)
        after = "rolled_back" if result.success else "manual_recovery_required"
        states[node_id] = after
        record(
            batch_id,
            node_id,
            "restore_or_reboot_previous_confirmed_image",
            "rollback_required",
            after,
            "transport_success" if result.success else "transport_failure",
            result.detail,
        )

    def block_unstarted(batch_id: int, node: dict[str, Any], reason: str) -> None:
        node_id = node["node_id"]
        if states[node_id] != "planned":
            return
        states[node_id] = "blocked"
        record(
            batch_id,
            node_id,
            "halt_unstarted_node",
            "planned",
            "blocked",
            reason,
        )

    def halt_future(after_batch: int, reason: str) -> None:
        for future in plan["batches"]:
            if future["batch_id"] <= after_batch:
                continue
            for node in future["nodes"]:
                block_unstarted(future["batch_id"], node, reason)

    preconfirm = (
        "transfer_and_verify_hash",
        "test_boot_unconfirmed_image",
        "run_target_self_test",
        "verify_unconfirmed_target_hash",
    )
    for batch in plan["batches"]:
        batch_id = int(batch["batch_id"])
        nodes = batch["nodes"]
        try:
            for node in nodes:
                attest(node, "pre_batch_reverification", batch_id)
        except ValueError as exc:
            halted_batch = batch_id
            record(
                batch_id,
                None,
                "batch_runtime_reattestation",
                "planned",
                "blocked",
                "runtime_attestation_failure",
                str(exc),
            )
            for node in nodes:
                block_unstarted(batch_id, node, "batch_runtime_attestation_failed")
            halt_future(batch_id, "previous_batch_runtime_attestation_failed")
            break
        failed = False
        for action in preconfirm:
            for node in nodes:
                if not step(batch_id, node, action):
                    failed = True
                    break
            if failed:
                break
        if failed:
            halted_batch = batch_id
            for node in nodes:
                rollback(batch_id, node, "pre_confirmation_failure")
                block_unstarted(batch_id, node, "batch_halted_before_confirmation")
            halt_future(batch_id, "previous_batch_failed")
            break

        record(
            batch_id,
            None,
            "release_batch_confirmation",
            "target_hash_verified",
            "target_hash_verified",
            "all_batch_nodes_reached_barrier",
        )
        for node in nodes:
            if not step(batch_id, node, "request_confirmation_after_batch_barrier"):
                failed = True
                break
        if failed:
            halted_batch = batch_id
            for node in nodes:
                node_id = node["node_id"]
                if states[node_id] == "confirmation_requested":
                    states[node_id] = "manual_recovery_required"
                    record(
                        batch_id,
                        node_id,
                        "quarantine_after_partial_confirmation",
                        "confirmation_requested",
                        "manual_recovery_required",
                        "confirmation_may_have_persisted",
                    )
                else:
                    rollback(batch_id, node, "confirmation_request_failure")
            halt_future(batch_id, "previous_batch_confirmation_failed")
            break

        for node in nodes:
            if not step(batch_id, node, "verify_confirmed_target_hash"):
                failed = True
                break
        if failed:
            halted_batch = batch_id
            for node in nodes:
                node_id = node["node_id"]
                if states[node_id] in {
                    "confirmation_requested",
                    "confirmed",
                    "manual_recovery_required",
                }:
                    before = states[node_id]
                    states[node_id] = "manual_recovery_required"
                    if before != "manual_recovery_required":
                        record(
                            batch_id,
                            node_id,
                            "quarantine_after_confirmation_verify_failure",
                            before,
                            "manual_recovery_required",
                            "confirmed_state_requires_physical_reconciliation",
                        )
            halt_future(batch_id, "previous_batch_confirmation_failed")
            break

    state_counts: dict[str, int] = {}
    for state in states.values():
        state_counts[state] = state_counts.get(state, 0) + 1
    succeeded = all(
        state in {"confirmed", "already_at_target"} for state in states.values()
    )
    hardware_io_executed = getattr(transport, "hardware_io_executed", False)
    if type(hardware_io_executed) is not bool:
        raise TypeError("transport hardware_io_executed must be bool")
    if observed_hardware_mutation:
        claim_scope = "hardware_mutation_observed"
    elif hardware_io_executed:
        claim_scope = "hardware_io_transport_execution"
    else:
        claim_scope = "non_hardware_transport_execution"
    report: dict[str, Any] = {
        "schema": EXECUTION_SCHEMA,
        "claim_scope": claim_scope,
        "transport": transport_name,
        "transport_evidence_class": evidence_class,
        "hardware_mutated": observed_hardware_mutation,
        "hardware_io_executed": hardware_io_executed,
        "hardware_mutation_observed": observed_hardware_mutation,
        "hardware_mutation_capable": mutates_hardware,
        "hardware_authorized": authorization is not None,
        "fleet_manifest_sha256": fleet.manifest_sha256,
        "update_manifest_sha256": update.manifest_sha256,
        "plan_sha256": plan["plan_sha256"],
        "attestations": attestations,
        "halted_batch": halted_batch,
        "succeeded": succeeded,
        "state_counts": dict(sorted(state_counts.items())),
        "final_states": dict(sorted(states.items(), key=lambda item: node_sort_key(item[0]))),
        "journal": journal,
        "observation_evidence_classes": sorted(observation_evidence),
    }
    return {**report, "report_sha256": canonical_sha256(report)}


__all__ = [
    "ActionObservation",
    "DeviceAttestation",
    "EXECUTION_SCHEMA",
    "FleetTransport",
    "HardwareExecutionAuthorization",
    "execute_fleet_rollout",
]
