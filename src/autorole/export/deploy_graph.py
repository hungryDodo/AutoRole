"""Lower the export-compatible AutoRole cell into a static deployment graph."""

from __future__ import annotations

from typing import Protocol

from autorole.hardware.compute_graph import DeployGraph, OpSpec, ScratchSpec, TensorSpec
from autorole.models.conditional_execution import ConditionalHeadExecution
from autorole.models.message_routing import (
    HARD_DUAL_EXPERT_V1,
    ROLE_GATED_RESIDUAL_V1,
    message_head_mode_from_config,
)
from autorole.models.quant import (
    q7_quantization_contract_from_config,
    task_output_scale_log2_from_config,
)


class ShapeLike(Protocol):
    hidden_dim: int
    sensor_embed_dim: int
    msg_embed_dim: int
    message_dim: int
    state_depth: int


def lower_autorole_cell(
    cfg: dict,
    shape: ShapeLike,
    *,
    cmsis_output_tile: int,
    cmsis_message_batch: int,
    use_cmsis_nn: bool,
    use_direct_dsp: bool = False,
) -> DeployGraph:
    """Describe the exact activation banks used by ``int8_nn.cpp``.

    This v1 lowerer intentionally supports only the dense export-compatible
    cell. Persistent ``AutoRoleState`` and mailbox storage remain outside the
    activation graph and are reported separately by the capacity estimator.
    """

    model = cfg["model"]
    sensor = int(model["sensor_dim"])
    task = int(model["task_dim"])
    meta = int(model.get("meta_dim", 4))
    roles = int(model["role_count"])
    hidden = int(shape.hidden_dim)
    sensor_embed = int(shape.sensor_embed_dim)
    msg_embed = int(shape.msg_embed_dim)
    message = int(shape.message_dim)
    depth = int(shape.state_depth)
    if not 2 <= depth <= 4:
        raise ValueError("the firmware-compatible state depth must be between 2 and 4")
    if cmsis_message_batch <= 0 or cmsis_output_tile <= 0:
        raise ValueError("CMSIS message batch and output tile must be positive")
    if use_cmsis_nn and use_direct_dsp:
        raise ValueError("CMSIS-NN and direct DSP kernels are mutually exclusive")
    if not use_cmsis_nn and cmsis_message_batch != 1:
        raise ValueError("message batching is supported only by the CMSIS-NN graph")

    dense_kernel_id = (
        "direct_smlad_q7"
        if use_direct_dsp
        else "cmsis_nn_s8_tiled" if use_cmsis_nn else "scalar_q7"
    )
    role_mode = str(cfg.get("roles", {}).get("mode", "legacy_discrete"))
    conditional = ConditionalHeadExecution.from_config(cfg)
    role_message_condition = (
        "continuous_q7" if role_mode == "continuous" else "argmax_one_hot_q7"
    )
    contract = q7_quantization_contract_from_config(cfg)
    task_output_scale_log2 = task_output_scale_log2_from_config(cfg)
    message_head_mode = message_head_mode_from_config(cfg)
    hard_dual_expert = message_head_mode == HARD_DUAL_EXPERT_V1
    role_gated_residual = message_head_mode == ROLE_GATED_RESIDUAL_V1
    if hard_dual_expert:
        role_message_condition = "hard_role_router_dual_expert_q7"
    elif role_gated_residual:
        role_message_condition = "continuous_role_q7_gated_residual_q8"

    state_input_dim = hidden + sensor_embed + 2 * msg_embed + 2
    state_hidden_dim = 2 * hidden
    message_io_dim = max(message + meta, msg_embed)
    dense_scratch = (
        ScratchSpec(
            name="dense_accumulator",
            size_bytes=4 * cmsis_message_batch * cmsis_output_tile,
        ),
    ) if use_cmsis_nn else ()

    tensors = [
        TensorSpec(
            "state_hidden", (hidden,), storage="external", mutable=True
        ),
        TensorSpec("role_latent", (roles,), storage="external"),
        TensorSpec(
            "outgoing",
            (message,),
            storage="external",
            mutable=hard_dual_expert or role_gated_residual,
        ),
        TensorSpec("task_logits", (task,), storage="external"),
        TensorSpec("state_input", (state_input_dim,), bank="primary", mutable=True),
        TensorSpec("delta", (hidden,), bank="primary"),
        TensorSpec("role_logits", (roles,), bank="primary"),
        TensorSpec(
            (
                "message_route_logits"
                if hard_dual_expert
                else "message_residual"
                if role_gated_residual
                else "message_input"
            ),
            (
                2
                if hard_dual_expert
                else message
                if role_gated_residual
                else hidden + roles
            ,),
            bank="primary",
        ),
        TensorSpec("sensor_input", (2 * sensor,), bank="secondary"),
        TensorSpec("sensor_hidden", (sensor_embed,), bank="secondary"),
        TensorSpec(
            "mailbox_sum",
            (msg_embed,),
            dtype="int32",
            alignment=4,
            bank="secondary",
            mutable=True,
        ),
        TensorSpec("mailbox_max", (msg_embed,), bank="secondary", mutable=True),
        TensorSpec(
            "mailbox_io",
            (cmsis_message_batch, message_io_dim),
            bank="secondary",
            mutable=True,
        ),
        TensorSpec(
            "mailbox_hidden",
            (cmsis_message_batch, msg_embed),
            bank="secondary",
        ),
        TensorSpec("state_hidden_a", (state_hidden_dim,), bank="secondary", mutable=True),
    ]
    if depth > 2:
        tensors.append(TensorSpec("state_hidden_b", (state_hidden_dim,), bank="secondary"))

    def dense(
        name: str,
        input_name: str,
        output_name: str,
        *,
        relu: bool,
        predicate: str = "always",
        attrs: dict[str, int | str | bool] | None = None,
        extra_inputs: tuple[str, ...] = (),
    ) -> OpSpec:
        op_attrs: dict[str, int | str | bool] = {"relu": relu}
        if attrs:
            op_attrs.update(attrs)
        return OpSpec(
            name=name,
            kind="dense_q7",
            inputs=(input_name, *extra_inputs),
            outputs=(output_name,),
            kernel_id=dense_kernel_id,
            scratch=dense_scratch,
            predicate=predicate,
            attrs=op_attrs,
        )

    message_predicate = (
        "message_credit_q8+message_gate_q8>=255"
        if conditional.enabled
        else "always"
    )
    task_predicate = (
        "task_credit_q8+task_gate_q8>=255"
        if conditional.enabled
        else "always"
    )

    ops = [
        OpSpec("state_input_begin", "pack", inputs=("state_hidden",), outputs=("state_input",)),
        OpSpec(
            "sensor_pack",
            "masked_sensor_pack",
            inputs=("sensor", "sensor_mask"),
            outputs=("sensor_input",),
        ),
        dense("sensor_fc0", "sensor_input", "sensor_hidden", relu=True),
        dense("sensor_fc1", "sensor_hidden", "state_input", relu=True),
        OpSpec(
            "mailbox_init",
            "stream_reduce_init",
            outputs=("mailbox_sum", "mailbox_max", "mailbox_io"),
        ),
        OpSpec(
            "mailbox_pack",
            "message_pack",
            inputs=("mailbox",),
            outputs=("mailbox_io",),
        ),
        dense("message_fc0", "mailbox_io", "mailbox_hidden", relu=True),
        dense("message_fc1", "mailbox_hidden", "mailbox_io", relu=True),
        OpSpec(
            "mailbox_accumulate",
            "stream_mean_max",
            inputs=("mailbox_io", "mailbox_sum", "mailbox_max"),
            outputs=("mailbox_sum", "mailbox_max"),
        ),
        OpSpec(
            "mailbox_commit",
            "stream_reduce_commit",
            inputs=("mailbox_sum", "mailbox_max"),
            outputs=("state_input",),
        ),
        dense("state_fc0", "state_input", "state_hidden_a", relu=True),
    ]
    previous = "state_hidden_a"
    for layer in range(1, depth - 1):
        output = "state_hidden_b" if layer % 2 else "state_hidden_a"
        ops.append(dense(f"state_fc{layer}", previous, output, relu=True))
        previous = output
    ops.extend(
        [
            dense(f"state_fc{depth - 1}", previous, "delta", relu=False),
            OpSpec(
                "state_residual",
                "saturating_add",
                inputs=("state_hidden", "delta"),
                outputs=("state_hidden",),
            ),
            dense("role_head", "state_hidden", "role_logits", relu=False),
            OpSpec(
                "role_commit",
                "role_decode",
                inputs=("role_logits",),
                outputs=("role_latent",),
            ),
        ]
    )
    if hard_dual_expert:
        route0_predicate = f"({message_predicate})&&message_route_index==0"
        route1_predicate = f"({message_predicate})&&message_route_index==1"
        ops.extend(
            [
                dense(
                    "message_router",
                    "role_latent",
                    "message_route_logits",
                    relu=False,
                    predicate=message_predicate,
                    attrs={"argmax_tie": "first"},
                ),
                dense(
                    "message_expert0",
                    "state_hidden",
                    "outgoing",
                    relu=False,
                    predicate=route0_predicate,
                    extra_inputs=("message_route_logits",),
                    attrs={"route_index": 0},
                ),
                dense(
                    "message_expert1",
                    "state_hidden",
                    "outgoing",
                    relu=False,
                    predicate=route1_predicate,
                    extra_inputs=("message_route_logits",),
                    attrs={"route_index": 1},
                ),
            ]
        )
    elif role_gated_residual:
        ops.extend(
            [
                dense(
                    "message_base",
                    "state_hidden",
                    "outgoing",
                    relu=False,
                    predicate=message_predicate,
                ),
                dense(
                    "message_residual",
                    "state_hidden",
                    "message_residual",
                    relu=False,
                    predicate=message_predicate,
                ),
                OpSpec(
                    "message_role_gate",
                    "q7_q8_gated_saturating_add",
                    inputs=("outgoing", "message_residual", "role_latent"),
                    outputs=("outgoing",),
                    predicate=message_predicate,
                    attrs={
                        "gate_action_index": 3,
                        "gate_denominator": 255,
                        "rounding": "magnitude_plus_127",
                    },
                ),
            ]
        )
    else:
        ops.extend(
            [
                OpSpec(
                    "message_head_pack",
                    "role_condition_pack",
                    inputs=("state_hidden", "role_latent"),
                    outputs=("message_input",),
                    predicate=message_predicate,
                    attrs={
                        "role_message_condition": role_message_condition,
                        **(
                            {"off_output": "retain_previous"}
                            if conditional.enabled
                            else {}
                        ),
                    },
                ),
                dense(
                    "message_head",
                    "message_input",
                    "outgoing",
                    relu=False,
                    predicate=message_predicate,
                    attrs={"off_output": "retain_previous"}
                    if conditional.enabled
                    else None,
                ),
            ]
        )
    ops.append(
        dense(
            "task_head",
            "state_hidden",
            "task_logits",
            relu=False,
            predicate=task_predicate,
            attrs={
                "task_output_scale_log2": task_output_scale_log2,
                **(
                    {"off_output": "retain_previous"}
                    if conditional.enabled
                    else {}
                ),
            },
        )
    )
    metadata = {
        "lowerer": "autorole_dense_cell_v1",
        "scope": "activation_workspace_and_dense_kernel_scratch",
        "state_depth": depth,
        "cmsis_message_batch": cmsis_message_batch,
        "cmsis_output_tile": cmsis_output_tile if use_cmsis_nn else None,
        "dense_kernel_id": dense_kernel_id,
        "quantization_contract": contract,
        "task_output_scale_log2": task_output_scale_log2,
        "role_mode": role_mode,
        "role_message_condition": role_message_condition,
        "message_head_mode": message_head_mode,
    }
    if conditional.enabled:
        metadata["conditional_head_execution"] = conditional.as_dict()
    return DeployGraph(
        tensors=tuple(tensors),
        ops=tuple(ops),
        graph_inputs=("sensor", "sensor_mask", "mailbox", "state_hidden"),
        graph_outputs=("state_hidden", "role_latent", "outgoing", "task_logits"),
        bank_alignments={"primary": 4, "secondary": 4},
        metadata=metadata,
    )


__all__ = ["ShapeLike", "lower_autorole_cell"]
