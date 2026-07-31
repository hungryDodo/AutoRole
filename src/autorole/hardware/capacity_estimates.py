from __future__ import annotations

from typing import Protocol


class ShapeLike(Protocol):
    hidden_dim: int
    sensor_embed_dim: int
    msg_embed_dim: int
    message_dim: int
    state_depth: int


def _cmsis_rhs_traversals(rows: int, batch: int) -> int:
    """Count Cortex-M DSP RHS passes; the CMSIS-NN kernel pairs two LHS rows."""

    traversals = 0
    for offset in range(0, rows, batch):
        chunk_rows = min(batch, rows - offset)
        traversals += (chunk_rows + 1) // 2
    return traversals


def estimate_candidate(
    cfg: dict,
    shape: ShapeLike,
    *,
    cmsis_output_tile: int,
    cmsis_message_batch: int,
    use_cmsis_nn: bool,
    inference_stride: int,
    communication_rounds: int,
) -> dict:
    """Estimate compute and local tensors without claiming runtime high-water."""

    model = cfg["model"]
    sensor = int(model["sensor_dim"])
    task = int(model["task_dim"])
    meta = int(model.get("meta_dim", 4))
    roles = int(model["role_count"])
    neighbors = int(cfg.get("hardware", {}).get("max_mailbox_neighbors", 6))
    h, se, me, message = (
        shape.hidden_dim,
        shape.sensor_embed_dim,
        shape.msg_embed_dim,
        shape.message_dim,
    )
    state_input = h + se + 2 * me + 2
    sensor_macs = se * (2 * sensor) + se * se
    message_macs = me * (message + meta) + me * me
    state_macs = (2 * h) * state_input + h * (2 * h)
    state_macs += (shape.state_depth - 2) * (2 * h) * (2 * h)
    head_macs = roles * h + message * (h + roles) + task * h
    no_neighbor_macs = sensor_macs + state_macs + head_macs
    full_mailbox_macs = no_neighbor_macs + neighbors * message_macs
    reuse_rows = cmsis_message_batch if use_cmsis_nn else 1
    message_batches = (neighbors + reuse_rows - 1) // reuse_rows
    rhs_traversals = (
        _cmsis_rhs_traversals(neighbors, cmsis_message_batch)
        if use_cmsis_nn
        else neighbors
    )
    weight_traversal_proxy = no_neighbor_macs + rhs_traversals * message_macs

    align4 = lambda value: (value + 3) // 4 * 4
    primary_arena = align4(max(state_input, h, roles, h + roles))
    sensor_arena = 2 * sensor + se
    mailbox_arena = (
        5 * me
        + cmsis_message_batch * max(message + meta, me)
        + cmsis_message_batch * me
    )
    state_arena = 2 * h * (2 if shape.state_depth > 2 else 1)
    activation_workspace = primary_arena + align4(
        max(sensor_arena, mailbox_arena, state_arena)
    )
    kernel_scratch = (
        4 * cmsis_output_tile * cmsis_message_batch if use_cmsis_nn else 0
    )
    mailbox_slot_bytes = ((message + 6 + 1) // 2) * 2
    return {
        "macs_no_neighbors": no_neighbor_macs,
        "macs_per_inference": full_mailbox_macs,
        "macs_per_decision": full_mailbox_macs * communication_rounds,
        "macs_per_base_tick_upper": full_mailbox_macs / inference_stride,
        "message_encoder_weight_bytes": message_macs,
        "message_batches_full_mailbox": message_batches,
        "message_encoder_calls_full_mailbox": 2 * message_batches,
        "message_rhs_traversals_full_mailbox": rhs_traversals,
        "weight_bytes_traversed_full_mailbox_proxy": weight_traversal_proxy,
        "message_bytes_per_decision": message * communication_rounds,
        "tensor_scratch_bytes": activation_workspace,
        "activation_workspace_bytes_estimate": activation_workspace,
        "cmsis_accumulator_scratch_bytes": kernel_scratch,
        "cmsis_message_batch": cmsis_message_batch,
        "inference_scratch_bytes_estimate": activation_workspace + kernel_scratch,
        "mailbox_storage_bytes": mailbox_slot_bytes * neighbors,
        "estimate_scope": (
            "worst-case full mailbox; weight traversal uses CMSIS row batching when enabled, "
            "counts one int8 matrix read per CMSIS two-row inner-kernel pass and ignores cache; "
            "odd batch sizes can add a pass at chunk boundaries; workspace follows the "
            "align4 C++ union layout; "
            "compiler stack and runtime high-water are separate evidence"
        ),
    }


def classify_build_failure(output: str) -> str:
    lowered = output.lower()
    if "overflowed by" in lowered and ("rom" in lowered or "flash" in lowered):
        return "flash_link_overflow"
    if "overflowed by" in lowered and "ram" in lowered:
        return "ram_link_overflow"
    if "timed out" in lowered:
        return "build_timeout"
    return "compile_or_link_failure"


def resource_frontier(candidates: list[dict]) -> list[str]:
    """Return build-only non-dominated IDs; task quality is intentionally absent."""

    built = [row for row in candidates if row.get("build_passed") and row.get("resources")]
    frontier = []
    for row in built:
        objectives = _objectives(row)
        dominated = any(
            all(a <= b for a, b in zip(_objectives(other), objectives))
            and any(a < b for a, b in zip(_objectives(other), objectives))
            for other in built
            if other is not row
        )
        if not dominated:
            frontier.append(row["candidate_id"])
    return frontier


def _objectives(row: dict) -> tuple[int, int, int, int]:
    return (
        -int(row["parameters"]),
        int(row["resources"]["flash"]["used_bytes"]),
        int(row["resources"]["ram"]["static_used_bytes"]),
        int(row["estimates"]["tensor_scratch_bytes"]),
    )


__all__ = ["classify_build_failure", "estimate_candidate", "resource_frontier"]
