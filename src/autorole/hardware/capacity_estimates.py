from __future__ import annotations

import hashlib
import json
from typing import Protocol

from autorole.export.deploy_graph import lower_autorole_cell
from autorole.hardware.memory_planner import plan_memory
from autorole.models.conditional_execution import ConditionalHeadExecution
from autorole.models.message_routing import (
    AFFINE_ROLE_CONDITIONED_V1,
    HARD_DUAL_EXPERT_V1,
    ROLE_GATED_RESIDUAL_V1,
    message_head_mode_from_config,
)
from autorole.models.quant import (
    Q7_SCALE,
    q7_quantization_contract_from_config,
    task_output_scale_log2_from_config,
)
from autorole.models.sensor_quantization import sensor_input_contract_from_config


MAILBOX_SCHEMA_VERSION = 1
MAILBOX_SLOT_ORDER = "sender_id_ascending_compact_v1"
MAILBOX_LINK_MODE = "firmware_constant_q7_127"


class ShapeLike(Protocol):
    hidden_dim: int
    sensor_embed_dim: int
    msg_embed_dim: int
    message_dim: int
    state_depth: int


def canonical_sha256(value: object) -> str:
    """Hash a JSON-compatible value using the repository's canonical encoding."""

    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), default=str
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def quantization_contract(cfg: dict) -> str:
    return q7_quantization_contract_from_config(cfg)


def deployment_quantization_contract(cfg: dict) -> dict[str, object]:
    """Describe the fixed-point rules that affect exported inference.

    ``model.quantization.mode`` controls the training graph; it does not change
    the current export kernel, which is fixed Q0.7 for both PTQ and QAT.  Keeping
    those concepts separate lets a QAT quality run join a capacity-only build
    without pretending that their training configurations were identical.
    """

    task_scale_log2 = task_output_scale_log2_from_config(cfg)
    task_semantic_multiplier = 1 << task_scale_log2
    return {
        "contract_id": quantization_contract(cfg),
        "weight_dtype": "int8_q0.7",
        "activation_dtype": "int8_q0.7",
        "bias_dtype": "int8_q0.7",
        "accumulator_dtype": "int32",
        "fraction_bits": 7,
        "requant_shift": 7,
        "rounding": "half_away_from_zero",
        "saturation": "signed_int8",
        "state_activation": "saturating_residual",
        "message_activation": "saturating_linear",
        "task_output_storage_dtype": "int8",
        "task_output_scale_log2": task_scale_log2,
        "task_output_storage_scale": Q7_SCALE * task_semantic_multiplier,
        "task_output_representable_range": [
            -float(task_semantic_multiplier),
            (127.0 / 128.0) * task_semantic_multiplier,
        ],
        "sensor_input": sensor_input_contract_from_config(cfg),
    }


def deployment_role_contract(cfg: dict) -> dict[str, object]:
    """Return the complete role configuration that reaches export/runtime."""

    roles = dict(cfg.get("roles", {}))
    # Initialization is checkpoint-training provenance, not deployed behavior.
    # The full source-config hash still binds it; seed-specific initialization
    # must not split otherwise identical firmware deployment contracts.
    roles.pop("heterogeneous_role_head_init", None)
    contract = {
        "model_role_count": int(cfg["model"]["role_count"]),
        "model_role_latent_dim": int(
            cfg["model"].get("role_latent_dim", cfg["model"]["role_count"])
        ),
        "roles": roles,
        "action_decoder_contract": (
            "continuous_q7_role_decoder_v1"
            if cfg.get("roles", {}).get("mode") == "continuous"
            else "legacy_q8_role_table_v1"
        ),
    }
    conditional = ConditionalHeadExecution.from_config(cfg)
    if conditional.enabled:
        contract["conditional_head_execution"] = conditional.as_dict()
    return contract


def deployment_io_contract(cfg: dict) -> dict[str, int | str]:
    """Return every tensor dimension at the firmware I/O boundary."""

    model = cfg["model"]
    hardware = cfg.get("hardware", {})
    graph = cfg.get("graph", {})
    declared_link_mode = hardware.get(
        "mailbox_link_quality_mode", graph.get("mailbox_link_quality_mode", MAILBOX_LINK_MODE)
    )
    if declared_link_mode != MAILBOX_LINK_MODE:
        raise ValueError(
            "deployment/export mailbox link quality must be firmware_constant_q7_127; "
            "edge_weight is simulation-only"
        )
    return {
        "sensor_dim": int(model["sensor_dim"]),
        "sensor_mask_dim": int(model["sensor_dim"]),
        "hidden_state_dim": int(model["hidden_dim"]),
        "message_dim": int(model["message_dim"]),
        "task_dim": int(model["task_dim"]),
        "meta_dim": int(model.get("meta_dim", 4)),
        "role_count": int(model["role_count"]),
        "role_latent_dim": int(model.get("role_latent_dim", model["role_count"])),
        "max_mailbox_neighbors": int(hardware.get("max_mailbox_neighbors", 6)),
        "role_mode": str(cfg.get("roles", {}).get("mode", "legacy_discrete")),
        "mailbox_schema_version": MAILBOX_SCHEMA_VERSION,
        "mailbox_slot_order": MAILBOX_SLOT_ORDER,
        "mailbox_link_mode": MAILBOX_LINK_MODE,
    }


def deployment_config_projection(cfg: dict) -> dict[str, object]:
    """Project a training config onto fields that change deployed semantics.

    Seeds, optimizer settings and dataset paths intentionally do not participate.
    Model dimensions, the complete role definition, deployed Q7 rules and mailbox
    capacity do, so independently trained seeds share one deployment hash while
    incompatible firmware contracts cannot be joined by shape alone.  Host-only
    float/QAT mode is deliberately covered by the separate full-config SHA.
    """

    model = cfg["model"]
    role_count = int(model["role_count"])
    projected_model = {
        "sensor_dim": int(model["sensor_dim"]),
        "hidden_dim": int(model["hidden_dim"]),
        "message_dim": int(model["message_dim"]),
        "task_dim": int(model["task_dim"]),
        "meta_dim": int(model.get("meta_dim", 4)),
        "sensor_embed_dim": int(model.get("sensor_embed_dim", 16)),
        "msg_embed_dim": int(model.get("msg_embed_dim", 16)),
        "state_depth": int(model.get("state_depth", 2)),
        "role_count": role_count,
        "role_latent_dim": int(model.get("role_latent_dim", role_count)),
    }
    message_head_mode = message_head_mode_from_config(cfg)
    if message_head_mode != AFFINE_ROLE_CONDITIONED_V1:
        projected_model["message_head_mode"] = message_head_mode
    return {
        "model": projected_model,
        "role_contract": deployment_role_contract(cfg),
        "quantization_contract": deployment_quantization_contract(cfg),
        "hardware": {
            "max_mailbox_neighbors": int(
                cfg.get("hardware", {}).get("max_mailbox_neighbors", 6)
            ),
            "mailbox_link_quality_mode": deployment_io_contract(cfg)["mailbox_link_mode"],
        },
    }


def deployment_config_sha256(cfg: dict) -> str:
    return canonical_sha256(deployment_config_projection(cfg))


def task_scale_comparison_deployment_sha256(cfg: dict) -> str:
    """Hash deployed semantics after removing only task-output scale fields."""

    projection = deployment_config_projection(cfg)
    quantization = dict(projection["quantization_contract"])
    contract_id = quantization.pop("contract_id")
    if contract_id in {"continuous_q7_v2", "continuous_q7_task_scale_v3"}:
        quantization["contract_family"] = "continuous_q7_task_scale_comparison_v1"
    else:
        quantization["contract_family"] = contract_id
    for name in (
        "task_output_scale_log2",
        "task_output_storage_scale",
        "task_output_representable_range",
    ):
        quantization.pop(name, None)
    projection["quantization_contract"] = quantization
    return canonical_sha256(projection)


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
    use_direct_dsp: bool = False,
    inference_stride: int,
    communication_rounds: int,
) -> dict:
    """Estimate compute and local tensors without claiming runtime high-water."""

    if use_cmsis_nn and use_direct_dsp:
        raise ValueError("CMSIS-NN and direct DSP kernels are mutually exclusive")
    if not use_cmsis_nn and cmsis_message_batch != 1:
        raise ValueError("message batching is supported only by the CMSIS-NN search path")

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
    role_head_macs = roles * h
    message_head_mode = message_head_mode_from_config(cfg)
    hard_dual_expert = message_head_mode == HARD_DUAL_EXPERT_V1
    role_gated_residual = message_head_mode == ROLE_GATED_RESIDUAL_V1
    message_head_macs = (
        2 * roles + message * h
        if hard_dual_expert
        else 2 * message * h
        if role_gated_residual
        else message * (h + roles)
    )
    task_head_macs = task * h
    head_macs = role_head_macs + message_head_macs + task_head_macs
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

    graph = lower_autorole_cell(
        cfg,
        shape,
        cmsis_output_tile=cmsis_output_tile,
        cmsis_message_batch=cmsis_message_batch,
        use_cmsis_nn=use_cmsis_nn,
        use_direct_dsp=use_direct_dsp,
    )
    memory_plan = plan_memory(graph)
    activation_workspace = memory_plan.activation_arena_bytes
    kernel_scratch = memory_plan.kernel_reserved_bytes
    legacy_workspace = _legacy_activation_workspace(
        sensor=sensor,
        hidden=h,
        message=message,
        meta=meta,
        sensor_embed=se,
        msg_embed=me,
        roles=roles,
        state_depth=shape.state_depth,
        message_batch=cmsis_message_batch,
        message_head_mode=message_head_mode,
    )
    if activation_workspace != legacy_workspace:
        raise AssertionError(
            "deployment graph diverged from the current C++ activation unions: "
            f"planner={activation_workspace}, legacy={legacy_workspace}"
        )
    mailbox_slot_bytes = ((message + 6 + 1) // 2) * 2
    estimates = {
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
        "deploy_graph_hash": memory_plan.graph_hash,
        "activation_bank_bytes": memory_plan.bank_bytes,
        "activation_peak_live_bytes": memory_plan.peak_live_bytes,
        "activation_peak_op": memory_plan.peak_op,
        "activation_peak_live_tensors": list(memory_plan.peak_live_tensors),
        "memory_plan_policy": memory_plan.policy,
        "mailbox_storage_bytes": mailbox_slot_bytes * neighbors,
        "estimate_scope": (
            "worst-case full mailbox; weight traversal uses CMSIS row batching when enabled, "
            "counts one int8 matrix read per CMSIS two-row inner-kernel pass and ignores cache; "
            "odd batch sizes can add a pass at chunk boundaries; workspace is lowered into a "
            "bank-aware static graph and checked against the current align4 C++ union layout; "
            "compiler stack and runtime high-water are separate evidence"
        ),
    }
    if message_head_mode != AFFINE_ROLE_CONDITIONED_V1:
        estimates["message_head_mode"] = message_head_mode
    if role_gated_residual:
        estimates["message_gate_scalar_mul_adds"] = 2 * message
    conditional = ConditionalHeadExecution.from_config(cfg)
    if conditional.enabled:
        estimates["conditional_head_execution"] = conditional.as_dict()
        estimates["conditional_message_head_macs"] = message_head_macs
        estimates["conditional_task_head_macs"] = task_head_macs
        estimates["macs_per_inference_both_heads_skipped"] = (
            full_mailbox_macs - message_head_macs - task_head_macs
        )
        estimates["conditional_head_macs_saved_both_skipped"] = (
            message_head_macs + task_head_macs
        )
    return estimates


def _legacy_activation_workspace(
    *,
    sensor: int,
    hidden: int,
    message: int,
    meta: int,
    sensor_embed: int,
    msg_embed: int,
    roles: int,
    state_depth: int,
    message_batch: int,
    message_head_mode: str,
) -> int:
    """Temporary oracle for the hand-written arenas in ``int8_nn.cpp``."""

    align4 = lambda value: (value + 3) // 4 * 4
    state_input = hidden + sensor_embed + 2 * msg_embed + 2
    message_temporary = (
        message
        if message_head_mode in {HARD_DUAL_EXPERT_V1, ROLE_GATED_RESIDUAL_V1}
        else hidden + roles
    )
    primary = align4(max(state_input, hidden, roles, message_temporary))
    sensor_phase = 2 * sensor + sensor_embed
    mailbox_phase = (
        5 * msg_embed
        + message_batch * max(message + meta, msg_embed)
        + message_batch * msg_embed
    )
    state_phase = 2 * hidden * (2 if state_depth > 2 else 1)
    return primary + align4(max(sensor_phase, mailbox_phase, state_phase))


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
        int(row["estimates"]["inference_scratch_bytes_estimate"]),
    )


__all__ = [
    "canonical_sha256",
    "classify_build_failure",
    "deployment_config_projection",
    "deployment_config_sha256",
    "deployment_io_contract",
    "deployment_quantization_contract",
    "deployment_role_contract",
    "estimate_candidate",
    "quantization_contract",
    "resource_frontier",
    "task_scale_comparison_deployment_sha256",
]
