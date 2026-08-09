"""Deterministic fault simulation for the fail-closed fleet rollout state machine.

This module never opens a transport or mutates a device.  It exercises canary, batch
barrier, rollback, interruption, and partial-confirmation policy before a real executor is
allowed to reuse the same state contract.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from autorole.hardware.fleet_manifest import (
    FleetManifest,
    UpdateManifest,
    canonical_sha256,
    node_sort_key,
)
from autorole.hardware.fleet_update import build_rollout_plan


SIMULATION_SCHEMA = "autorole.fleet-rollout-simulation.v1"
PRE_CONFIRM_ACTIONS = (
    "transfer_and_verify_hash",
    "test_boot_unconfirmed_image",
    "run_target_self_test",
    "verify_unconfirmed_target_hash",
)
CONFIRM_ACTIONS = (
    "request_confirmation_after_batch_barrier",
    "verify_confirmed_target_hash",
)
SIMULATED_ACTIONS = PRE_CONFIRM_ACTIONS + CONFIRM_ACTIONS
_ROLLBACK_STATES = {
    "image_staged",
    "test_boot_passed",
    "self_test_passed",
    "target_hash_verified",
    "rollback_required",
}


@dataclass(frozen=True)
class FailureInjection:
    """Inject one deterministic action failure for a planned node."""

    node_id: str
    action: str


def _validate_failure(failure: FailureInjection | None, planned: dict[str, dict]) -> None:
    if failure is None:
        return
    if not isinstance(failure.node_id, str) or not failure.node_id:
        raise ValueError("failure node_id must be a non-empty string")
    if failure.node_id not in planned:
        raise ValueError("failure node_id must name a node that requires an update")
    if failure.action not in SIMULATED_ACTIONS:
        raise ValueError(f"unsupported simulated failure action: {failure.action!r}")


def simulate_fleet_rollout(
    fleet: FleetManifest,
    update: UpdateManifest,
    *,
    failure: FailureInjection | None = None,
) -> dict[str, Any]:
    """Run the rollout policy in memory and return a hash-bound event journal."""

    plan = build_rollout_plan(fleet, update)
    planned = {
        node["node_id"]: node
        for batch in plan["batches"]
        for node in batch["nodes"]
    }
    if any(node["rollback"].get("ready") is not True for node in planned.values()):
        raise ValueError("simulation requires a bound rollback artifact for every node")
    _validate_failure(failure, planned)

    states = {
        node_id: "planned" for node_id in planned
    }
    states.update(
        {
            row["node_id"]: "already_at_target"
            for row in plan["already_at_target"]
        }
    )
    journal: list[dict[str, Any]] = []
    sequence = 0
    failure_consumed = False
    halted_batch: int | None = None

    def record(
        *,
        batch_id: int,
        node_id: str | None,
        action: str,
        from_state: str | None,
        to_state: str | None,
        outcome: str,
    ) -> None:
        nonlocal sequence
        journal.append(
            {
                "sequence": sequence,
                "batch_id": batch_id,
                "node_id": node_id,
                "action": action,
                "from_state": from_state,
                "to_state": to_state,
                "outcome": outcome,
            }
        )
        sequence += 1

    def execute_step(batch_id: int, node: dict, action: str) -> bool:
        nonlocal failure_consumed
        node_id = node["node_id"]
        spec = next(step for step in node["success_path"] if step["action"] == action)
        current = states[node_id]
        if current != spec["requires_state"]:
            raise ValueError(
                f"simulation state mismatch for node {node_id}: "
                f"{current} != {spec['requires_state']}"
            )
        injected = (
            failure is not None
            and not failure_consumed
            and failure.node_id == node_id
            and failure.action == action
        )
        target = spec["failure_state"] if injected else spec["success_state"]
        states[node_id] = target
        record(
            batch_id=batch_id,
            node_id=node_id,
            action=action,
            from_state=current,
            to_state=target,
            outcome="injected_failure" if injected else "simulated_success",
        )
        if injected:
            failure_consumed = True
            return False
        return True

    def roll_back(batch_id: int, node: dict, reason: str) -> None:
        node_id = node["node_id"]
        current = states[node_id]
        if current not in _ROLLBACK_STATES:
            return
        if current != "rollback_required":
            states[node_id] = "rollback_required"
            record(
                batch_id=batch_id,
                node_id=node_id,
                action="mark_rollback_required",
                from_state=current,
                to_state="rollback_required",
                outcome=reason,
            )
        rollback = node["rollback"]
        if (
            rollback.get("ready") is not True
            or rollback.get("artifact_sha256") != node["current_image_sha256"]
        ):
            states[node_id] = "manual_recovery_required"
            record(
                batch_id=batch_id,
                node_id=node_id,
                action="restore_or_reboot_previous_confirmed_image",
                from_state="rollback_required",
                to_state="manual_recovery_required",
                outcome="rollback_artifact_contract_failure",
            )
            return
        states[node_id] = "rolled_back"
        record(
            batch_id=batch_id,
            node_id=node_id,
            action="restore_or_reboot_previous_confirmed_image",
            from_state="rollback_required",
            to_state="rolled_back",
            outcome="simulated_rollback_success",
        )

    def block_unstarted(batch_id: int, node: dict, reason: str) -> None:
        node_id = node["node_id"]
        if states[node_id] != "planned":
            return
        states[node_id] = "blocked"
        record(
            batch_id=batch_id,
            node_id=node_id,
            action="halt_unstarted_node",
            from_state="planned",
            to_state="blocked",
            outcome=reason,
        )

    def halt_future_batches(after_batch: int, reason: str) -> None:
        for future in plan["batches"]:
            if future["batch_id"] <= after_batch:
                continue
            for node in future["nodes"]:
                block_unstarted(future["batch_id"], node, reason)

    for batch in plan["batches"]:
        batch_id = int(batch["batch_id"])
        nodes = batch["nodes"]
        failed = False
        for action in PRE_CONFIRM_ACTIONS:
            for node in nodes:
                if not execute_step(batch_id, node, action):
                    failed = True
                    break
            if failed:
                break
        if failed:
            halted_batch = batch_id
            for node in nodes:
                roll_back(batch_id, node, "pre_confirmation_failure")
                block_unstarted(batch_id, node, "batch_halted_before_confirmation")
            halt_future_batches(batch_id, "previous_batch_failed")
            break

        record(
            batch_id=batch_id,
            node_id=None,
            action="release_batch_confirmation",
            from_state="target_hash_verified",
            to_state="target_hash_verified",
            outcome="all_batch_nodes_reached_barrier",
        )
        for node in nodes:
            if not execute_step(batch_id, node, CONFIRM_ACTIONS[0]):
                failed = True
                break
        if failed:
            halted_batch = batch_id
            for node in nodes:
                node_id = node["node_id"]
                if states[node_id] == "confirmation_requested":
                    previous = states[node_id]
                    states[node_id] = "manual_recovery_required"
                    record(
                        batch_id=batch_id,
                        node_id=node_id,
                        action="quarantine_after_partial_confirmation",
                        from_state=previous,
                        to_state="manual_recovery_required",
                        outcome="confirmation_may_have_persisted",
                    )
                else:
                    roll_back(batch_id, node, "confirmation_request_failure")
            halt_future_batches(batch_id, "previous_batch_confirmation_failed")
            break

        for node in nodes:
            if not execute_step(batch_id, node, CONFIRM_ACTIONS[1]):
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
                    previous = states[node_id]
                    states[node_id] = "manual_recovery_required"
                    if previous != "manual_recovery_required":
                        record(
                            batch_id=batch_id,
                            node_id=node_id,
                            action="quarantine_after_confirmation_verify_failure",
                            from_state=previous,
                            to_state="manual_recovery_required",
                            outcome="confirmed_state_requires_physical_reconciliation",
                        )
            halt_future_batches(batch_id, "previous_batch_confirmation_failed")
            break

    if failure is not None and not failure_consumed:
        raise ValueError("requested failure injection was not reached")

    state_counts: dict[str, int] = {}
    for state in states.values():
        state_counts[state] = state_counts.get(state, 0) + 1
    succeeded = all(
        state in {"confirmed", "already_at_target"} for state in states.values()
    )
    report: dict[str, Any] = {
        "schema": SIMULATION_SCHEMA,
        "claim_scope": "host_state_machine_simulation_no_device_or_transport_mutation",
        "hardware_mutated": False,
        "ready_to_execute_real_update": False,
        "real_update_blocker": plan["execution_blocker"],
        "fleet_manifest_sha256": fleet.manifest_sha256,
        "update_manifest_sha256": update.manifest_sha256,
        "plan_sha256": plan["plan_sha256"],
        "failure_injection": (
            None
            if failure is None
            else {"node_id": failure.node_id, "action": failure.action}
        ),
        "failure_injection_consumed": failure_consumed,
        "halted_batch": halted_batch,
        "succeeded": succeeded,
        "state_counts": dict(sorted(state_counts.items())),
        "final_states": dict(sorted(states.items(), key=lambda item: node_sort_key(item[0]))),
        "journal": journal,
    }
    return {**report, "report_sha256": canonical_sha256(report)}


__all__ = [
    "CONFIRM_ACTIONS",
    "FailureInjection",
    "PRE_CONFIRM_ACTIONS",
    "SIMULATED_ACTIONS",
    "SIMULATION_SCHEMA",
    "simulate_fleet_rollout",
]
