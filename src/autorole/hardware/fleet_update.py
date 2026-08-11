"""Deterministic, host-only rollout plans for future fleet update executors.

No function in this module transfers firmware or invokes DFU/OTA transports.
"""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any

from autorole.hardware.fleet_manifest import (
    FLEET_SCHEMA,
    MAX_BATCH_SIZE,
    TRANSPORT_CAPABILITIES,
    UPDATE_SCHEMA,
    FleetManifest,
    FleetNode,
    ImageArtifact,
    RolloutPolicy,
    TargetAssignment,
    UpdateManifest,
    canonical_sha256,
    load_fleet_manifest,
    load_update_manifest,
    node_sort_key,
    verify_update_artifacts,
)


PLAN_SCHEMA = "autorole.fleet-rollout-plan.v1"
ROLLOUT_STATES = (
    "planned",
    "image_staged",
    "test_boot_passed",
    "self_test_passed",
    "target_hash_verified",
    "confirmation_requested",
    "confirmed",
    "blocked",
    "rollback_required",
    "rolled_back",
    "manual_recovery_required",
    "already_at_target",
)
_SHA256 = re.compile(r"[0-9a-f]{64}")


def _nonempty_text(value: Any, field: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")


def _positive_integer(value: Any, field: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{field} must be a positive integer")


def _digest(value: Any, field: str) -> None:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ValueError(f"{field} must be a normalized SHA-256 digest")


def _optional_digest(value: Any, field: str) -> None:
    if value is not None:
        _digest(value, field)


def _unique(values: list[str], field: str) -> None:
    if len(values) != len(set(values)):
        raise ValueError(f"rollout input contains duplicate {field}")


def _transport_set(values: Any, field: str) -> None:
    if not isinstance(values, tuple) or not values:
        raise ValueError(f"{field} must be a non-empty validated tuple")
    if len(values) != len(set(values)):
        raise ValueError(f"{field} contains duplicate transports")
    unknown = set(values).difference(TRANSPORT_CAPABILITIES)
    if unknown:
        raise ValueError(f"{field} contains unsupported transports: {sorted(unknown)}")


def _validate_plan_inputs(fleet: FleetManifest, update: UpdateManifest) -> None:
    """Defend against callers bypassing the strict YAML loaders."""

    _nonempty_text(fleet.fleet_id, "fleet_id")
    _positive_integer(fleet.revision, "fleet revision")
    if not isinstance(fleet.nodes, tuple) or not fleet.nodes:
        raise ValueError("fleet nodes must be a non-empty validated tuple")
    for node in fleet.nodes:
        _nonempty_text(node.node_id, "node_id")
        _nonempty_text(node.hardware_uid, "hardware_uid")
        _digest(node.current_image_sha256, "current_image_sha256")
        _optional_digest(
            node.current_mcuboot_image_sha256,
            "current_mcuboot_image_sha256",
        )
        _transport_set(node.transport_capabilities, "transport_capabilities")
        if node.probe_serial is not None:
            _nonempty_text(node.probe_serial, "probe_serial")
    _unique([node.node_id for node in fleet.nodes], "node_id")
    _unique([node.hardware_uid for node in fleet.nodes], "hardware_uid")
    _unique(
        [node.probe_serial for node in fleet.nodes if node.probe_serial is not None],
        "probe_serial",
    )

    _nonempty_text(update.update_id, "update_id")
    _positive_integer(update.revision, "update revision")
    _nonempty_text(update.fleet_id, "update fleet_id")
    _positive_integer(update.fleet_revision, "update fleet revision")
    if not isinstance(update.images, tuple) or not update.images:
        raise ValueError("update images must be a non-empty validated tuple")
    for image in update.images:
        _nonempty_text(image.image_id, "image_id")
        _nonempty_text(image.version, "image version")
        _nonempty_text(image.artifact_path, "artifact_path")
        _digest(image.sha256, "target image sha256")
        _optional_digest(image.mcuboot_image_sha256, "target MCUboot image sha256")
        _positive_integer(image.size_bytes, "target image size")
        if not isinstance(image.resolved_path, Path):
            raise ValueError("resolved artifact path must be a Path")
    _unique([image.image_id for image in update.images], "image_id")

    if not isinstance(update.targets, tuple) or not update.targets:
        raise ValueError("update targets must be a non-empty validated tuple")
    known_images = {image.image_id for image in update.images}
    for target in update.targets:
        _nonempty_text(target.node_id, "target node_id")
        _nonempty_text(target.hardware_uid, "target hardware_uid")
        _digest(target.expected_current_image_sha256, "expected current image sha256")
        _optional_digest(
            target.expected_current_mcuboot_image_sha256,
            "expected current MCUboot image sha256",
        )
        _nonempty_text(target.image_id, "target image_id")
        _nonempty_text(target.rollback_image_id, "target rollback_image_id")
        if target.image_id not in known_images:
            raise ValueError(f"update target references unknown image: {target.image_id!r}")
        if target.rollback_image_id not in known_images:
            raise ValueError(
                "update target references unknown rollback image: "
                f"{target.rollback_image_id!r}"
            )
    _unique([target.node_id for target in update.targets], "target node_id")
    _positive_integer(update.rollout.batch_size, "rollout batch_size")
    if update.rollout.batch_size > MAX_BATCH_SIZE:
        raise ValueError(f"rollout.batch_size exceeds fail-closed cap {MAX_BATCH_SIZE}")
    _transport_set(update.rollout.transport_preference, "transport_preference")


def _node_plan(
    node: FleetNode,
    image: ImageArtifact,
    rollback_image: ImageArtifact,
    transport: str,
) -> dict[str, Any]:
    artifact_stat = image.resolved_path.stat()
    rollback_stat = rollback_image.resolved_path.stat()
    success_path = [
        {
            "action": "transfer_and_verify_hash",
            "requires_state": "planned",
            "success_state": "image_staged",
            "failure_state": "blocked",
        },
        {
            "action": "test_boot_unconfirmed_image",
            "requires_state": "image_staged",
            "success_state": "test_boot_passed",
            "failure_state": "rollback_required",
        },
        {
            "action": "run_target_self_test",
            "requires_state": "test_boot_passed",
            "success_state": "self_test_passed",
            "failure_state": "rollback_required",
        },
        {
            "action": "verify_unconfirmed_target_hash",
            "requires_state": "self_test_passed",
            "expected_image_sha256": image.sha256,
            "success_state": "target_hash_verified",
            "failure_state": "rollback_required",
        },
        {
            "action": "request_confirmation_after_batch_barrier",
            "requires_state": "target_hash_verified",
            "success_state": "confirmation_requested",
            "failure_state": "rollback_required",
        },
        {
            "action": "verify_confirmed_target_hash",
            "requires_state": "confirmation_requested",
            "expected_image_sha256": image.sha256,
            "success_state": "confirmed",
            "failure_state": "manual_recovery_required",
        },
    ]
    result = {
        "node_id": node.node_id,
        "hardware_uid": node.hardware_uid,
        "probe_serial": node.probe_serial,
        "current_image_sha256": node.current_image_sha256,
        "target_image_id": image.image_id,
        "target_image_version": image.version,
        "target_image_sha256": image.sha256,
        "target_image_size_bytes": image.size_bytes,
        "artifact_path": image.artifact_path,
        "artifact_resolved_path": str(image.resolved_path),
        "artifact_stat_device": artifact_stat.st_dev,
        "artifact_stat_inode": artifact_stat.st_ino,
        "selected_transport": transport,
        "transport_evidence": "fleet_manifest_declaration_requires_runtime_reverification",
        "initial_state": "planned",
        "success_path": success_path,
        "rollback": {
            "ready": True,
            "image_id": rollback_image.image_id,
            "artifact_path": rollback_image.artifact_path,
            "artifact_sha256": rollback_image.sha256,
            "artifact_size_bytes": rollback_image.size_bytes,
            "artifact_resolved_path": str(rollback_image.resolved_path),
            "artifact_stat_device": rollback_stat.st_dev,
            "artifact_stat_inode": rollback_stat.st_ino,
            "requires_state": "rollback_required",
            "action": "restore_or_reboot_previous_confirmed_image",
            "expected_image_sha256": node.current_image_sha256,
            "success_state": "rolled_back",
            "failure_state": "manual_recovery_required",
        },
    }
    if image.mcuboot_image_sha256 is not None:
        result["target_mcuboot_image_sha256"] = image.mcuboot_image_sha256
        for step in (success_path[3], success_path[5]):
            step["expected_mcuboot_image_sha256"] = image.mcuboot_image_sha256
    if node.current_mcuboot_image_sha256 is not None:
        result["current_mcuboot_image_sha256"] = node.current_mcuboot_image_sha256
        result["rollback"]["expected_mcuboot_image_sha256"] = (
            node.current_mcuboot_image_sha256
        )
    if rollback_image.mcuboot_image_sha256 is not None:
        result["rollback"]["mcuboot_image_sha256"] = (
            rollback_image.mcuboot_image_sha256
        )
    return result


def build_rollout_plan(fleet: FleetManifest, update: UpdateManifest) -> dict[str, Any]:
    """Build a deterministic plan; raise rather than produce a partial rollout."""

    _validate_plan_inputs(fleet, update)
    verify_update_artifacts(update)
    if (update.fleet_id, update.fleet_revision) != (fleet.fleet_id, fleet.revision):
        raise ValueError(
            "update manifest fleet_id/revision does not match the fleet manifest"
        )
    nodes = {node.node_id: node for node in fleet.nodes}
    images = {image.image_id: image for image in update.images}
    unknown_nodes = sorted(
        {target.node_id for target in update.targets}.difference(nodes),
        key=node_sort_key,
    )
    if unknown_nodes:
        raise ValueError(f"update targets unknown fleet nodes: {unknown_nodes}")
    identity_mismatches = [
        target.node_id
        for target in update.targets
        if nodes[target.node_id].hardware_uid != target.hardware_uid
    ]
    if identity_mismatches:
        raise ValueError(f"rollout blocked: hardware identity mismatch for {identity_mismatches}")
    current_hash_mismatches = [
        target.node_id
        for target in update.targets
        if nodes[target.node_id].current_image_sha256
        != target.expected_current_image_sha256
    ]
    if current_hash_mismatches:
        raise ValueError(
            f"rollout blocked: current image hash mismatch for {current_hash_mismatches}"
        )
    current_mcuboot_hash_mismatches = [
        target.node_id
        for target in update.targets
        if target.expected_current_mcuboot_image_sha256 is not None
        and nodes[target.node_id].current_mcuboot_image_sha256
        != target.expected_current_mcuboot_image_sha256
    ]
    if current_mcuboot_hash_mismatches:
        raise ValueError(
            "rollout blocked: current MCUboot image hash mismatch for "
            f"{current_mcuboot_hash_mismatches}"
        )
    rollback_hash_mismatches = [
        target.node_id
        for target in update.targets
        if images[target.rollback_image_id].sha256
        != target.expected_current_image_sha256
    ]
    if rollback_hash_mismatches:
        raise ValueError(
            "rollout blocked: rollback artifact hash mismatch for "
            f"{rollback_hash_mismatches}"
        )
    rollback_mcuboot_hash_mismatches = [
        target.node_id
        for target in update.targets
        if target.expected_current_mcuboot_image_sha256 is not None
        and images[target.rollback_image_id].mcuboot_image_sha256
        != target.expected_current_mcuboot_image_sha256
    ]
    if rollback_mcuboot_hash_mismatches:
        raise ValueError(
            "rollout blocked: rollback MCUboot image hash mismatch for "
            f"{rollback_mcuboot_hash_mismatches}"
        )
    incomplete_mcuboot_bindings = []
    for target in update.targets:
        values = (
            nodes[target.node_id].current_mcuboot_image_sha256,
            target.expected_current_mcuboot_image_sha256,
            images[target.rollback_image_id].mcuboot_image_sha256,
        )
        if any(value is not None for value in values) and (
            any(value is None for value in values) or len(set(values)) != 1
        ):
            incomplete_mcuboot_bindings.append(target.node_id)
    if incomplete_mcuboot_bindings:
        raise ValueError(
            "rollout blocked: fleet current, assignment expected, and rollback "
            f"MCUboot image hashes must agree for {incomplete_mcuboot_bindings}"
        )

    planned = []
    already_current = []
    blocked = []
    for target in update.targets:
        node = nodes[target.node_id]
        image = images[target.image_id]
        transport = next(
            (
                candidate
                for candidate in update.rollout.transport_preference
                if candidate in node.transport_capabilities
            ),
            None,
        )
        if transport is None:
            blocked.append(node.node_id)
            continue
        if node.current_image_sha256 == image.sha256:
            if (
                transport == "ble_smp"
                and any(
                    value is not None
                    for value in (
                        node.current_mcuboot_image_sha256,
                        image.mcuboot_image_sha256,
                    )
                )
                and node.current_mcuboot_image_sha256 != image.mcuboot_image_sha256
            ):
                raise ValueError(
                    "rollout blocked: already-at-target host SHA has a different or "
                    f"missing MCUboot image SHA for node {node.node_id}"
                )
            if node.current_mcuboot_image_sha256 is None:
                row = {
                    "node_id": node.node_id,
                    "hardware_uid": node.hardware_uid,
                    "current_image_sha256": node.current_image_sha256,
                    "target_image_sha256": image.sha256,
                    "state": "already_at_target",
                }
                if transport == "ble_smp":
                    row["selected_transport"] = transport
                    row["probe_serial"] = node.probe_serial
                    row["runtime_attestation_required"] = True
                    row["rollback"] = {
                        "artifact_sha256": images[target.rollback_image_id].sha256
                    }
            else:
                row = _node_plan(
                    node, image, images[target.rollback_image_id], transport
                )
                row["state"] = "already_at_target"
                row["runtime_attestation_required"] = True
            already_current.append(row)
            continue
        planned.append(
            _node_plan(node, image, images[target.rollback_image_id], transport)
        )
    if blocked:
        raise ValueError(f"rollout blocked: no allowed transport for nodes {blocked}")

    batches = []
    remaining = planned
    if remaining:
        chunks = [remaining[:1]]
        remaining = remaining[1:]
        chunks.extend(
            remaining[index : index + update.rollout.batch_size]
            for index in range(0, len(remaining), update.rollout.batch_size)
        )
        for index, chunk in enumerate(chunks):
            batches.append(
                {
                    "batch_id": index,
                    "kind": "canary" if index == 0 else "staged",
                    "nodes": chunk,
                    "start_condition": (
                        "manual_release_after_manifest_review"
                        if index == 0
                        else "previous_batch_all_confirmed"
                    ),
                    "success_condition": "all_nodes_confirmed",
                    "pre_confirmation_barrier": {
                        "requires_all_nodes_state": "target_hash_verified",
                        "action": "release_batch_confirmation",
                        "failure_policy": "rollback_all_unconfirmed_nodes_before_any_confirmation",
                    },
                    "partial_confirmation_failure_policy": (
                        "halt_rollout_rollback_unconfirmed_nodes_and_require_manual_recovery_"
                        "for_already_confirmed_nodes"
                    ),
                    "failure_policy": "halt_rollout_and_resolve_every_batch_member",
                }
            )

    plan: dict[str, Any] = {
        "schema": PLAN_SCHEMA,
        "claim_scope": "host_plan_only_no_dfu_or_ota_transport_execution",
        "execution_mode": "dry_run_read_only",
        "ready_to_execute": False,
        "execution_blocker": "real_transport_and_device_attestation_not_implemented",
        "rollback_artifacts_bound": True,
        "fleet_id": fleet.fleet_id,
        "fleet_revision": fleet.revision,
        "fleet_manifest_sha256": fleet.manifest_sha256,
        "update_id": update.update_id,
        "update_revision": update.revision,
        "update_manifest_sha256": update.manifest_sha256,
        "rollout_policy": update.rollout.as_dict(),
        "state_vocabulary": list(ROLLOUT_STATES),
        "targeted_node_count": len(update.targets),
        "planned_update_count": len(planned),
        "already_at_target": already_current,
        "batches": batches,
        "runtime_reverification_required": [
            "hardware_uid",
            "current_image_sha256",
            "current_mcuboot_image_sha256_when_transport_requires_it",
            "artifact_sha256",
            "mcuboot_image_sha256_when_transport_requires_it",
            "selected_transport_availability",
            "test_boot_capability",
            "rollback_path_availability",
            "rollback_artifact_sha256",
            "test_boot_result",
            "self_test_result",
            "confirmed_image_sha256",
        ],
    }
    return {**plan, "plan_sha256": canonical_sha256(plan)}


__all__ = [
    "FLEET_SCHEMA",
    "MAX_BATCH_SIZE",
    "PLAN_SCHEMA",
    "ROLLOUT_STATES",
    "TRANSPORT_CAPABILITIES",
    "UPDATE_SCHEMA",
    "FleetManifest",
    "FleetNode",
    "ImageArtifact",
    "RolloutPolicy",
    "TargetAssignment",
    "UpdateManifest",
    "build_rollout_plan",
    "load_fleet_manifest",
    "load_update_manifest",
]
