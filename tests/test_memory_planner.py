from __future__ import annotations

from dataclasses import dataclass

import pytest

from autorole.export.deploy_graph import lower_autorole_cell
from autorole.hardware.compute_graph import DeployGraph, OpSpec, ScratchSpec, TensorSpec
from autorole.hardware.memory_planner import plan_memory
from autorole.utils.config import load_config


@dataclass(frozen=True)
class Shape:
    hidden_dim: int = 16
    sensor_embed_dim: int = 16
    msg_embed_dim: int = 16
    message_dim: int = 8
    state_depth: int = 2


@pytest.mark.parametrize(
    ("batch", "tile", "expected_activation", "expected_kernel", "expected_total"),
    [(1, 64, 180, 256, 436), (2, 16, 212, 128, 340)],
)
def test_current_cell_matches_firmware_workspace(
    batch, tile, expected_activation, expected_kernel, expected_total
):
    graph = lower_autorole_cell(
        load_config("configs/default.yaml"),
        Shape(),
        cmsis_output_tile=tile,
        cmsis_message_batch=batch,
        use_cmsis_nn=True,
    )
    plan = plan_memory(graph)
    assert plan.bank_bytes == {
        "primary": 68,
        "secondary": expected_activation - 68,
    }
    assert plan.activation_arena_bytes == expected_activation
    assert plan.kernel_reserved_bytes == expected_kernel
    assert plan.planned_neural_sram_bytes == expected_total
    assert plan.peak_live_bytes <= plan.activation_arena_bytes
    assert plan.peak_op in {"message_fc0", "message_fc1"}
    assert not any(decision.applied for decision in plan.alias_decisions)


@pytest.mark.parametrize("depth", [2, 3, 4])
def test_depth_uses_two_firmware_state_buffers_at_most(depth):
    graph = lower_autorole_cell(
        load_config("configs/default.yaml"),
        Shape(hidden_dim=64, state_depth=depth),
        cmsis_output_tile=64,
        cmsis_message_batch=1,
        use_cmsis_nn=False,
    )
    plan = plan_memory(graph)
    expected_secondary = 128 if depth == 2 else 256
    assert plan.bank_bytes["secondary"] == expected_secondary
    state_allocations = {
        item.tensor: (item.offset, item.size_bytes)
        for item in plan.allocations
        if item.tensor.startswith("state_hidden_")
    }
    assert state_allocations["state_hidden_a"][1] == 128
    if depth > 2:
        assert state_allocations["state_hidden_b"][1] == 128
        assert state_allocations["state_hidden_a"][0] != state_allocations["state_hidden_b"][0]


def test_linear_chain_reuses_storage_after_last_consumer():
    graph = DeployGraph(
        tensors=(
            TensorSpec("a", (16,)),
            TensorSpec("b", (8,)),
            TensorSpec("c", (16,)),
        ),
        ops=(
            OpSpec("make_a", "source", outputs=("a",)),
            OpSpec("a_to_b", "dense", inputs=("a",), outputs=("b",)),
            OpSpec("b_to_c", "dense", inputs=("b",), outputs=("c",)),
            OpSpec("consume_c", "sink", inputs=("c",)),
        ),
    )
    plan = plan_memory(graph)
    offsets = {item.tensor: item.offset for item in plan.allocations}
    assert offsets["a"] == offsets["c"]
    assert plan.activation_arena_bytes == 24


def test_fork_keeps_source_live_and_prevents_overlap():
    graph = DeployGraph(
        tensors=(
            TensorSpec("source", (16,)),
            TensorSpec("left", (16,)),
            TensorSpec("right", (16,)),
        ),
        ops=(
            OpSpec("make", "source", outputs=("source",)),
            OpSpec("left", "dense", inputs=("source",), outputs=("left",)),
            OpSpec("right", "dense", inputs=("source",), outputs=("right",)),
            OpSpec("join", "add", inputs=("left", "right")),
        ),
    )
    plan = plan_memory(graph)
    allocations = {item.tensor: item for item in plan.allocations}
    source = allocations["source"]
    for name in ("left", "right"):
        branch = allocations[name]
        assert source.offset + source.size_bytes <= branch.offset or (
            branch.offset + branch.size_bytes <= source.offset
        )
    assert plan.activation_arena_bytes == 48


def test_graph_hash_and_plan_are_deterministic():
    cfg = load_config("configs/default.yaml")
    kwargs = {
        "cmsis_output_tile": 16,
        "cmsis_message_batch": 2,
        "use_cmsis_nn": True,
    }
    first = lower_autorole_cell(cfg, Shape(), **kwargs)
    second = lower_autorole_cell(cfg, Shape(), **kwargs)
    assert first.graph_hash == second.graph_hash
    assert plan_memory(first).as_dict() == plan_memory(second).as_dict()


def test_graph_hash_tracks_semantics_and_ignores_scalar_tile():
    legacy = load_config("configs/default.yaml")
    continuous = load_config("configs/continuous_role_smoke.yaml")

    def lower(cfg, tile, *, direct=False):
        return lower_autorole_cell(
            cfg,
            Shape(),
            cmsis_output_tile=tile,
            cmsis_message_batch=1,
            use_cmsis_nn=False,
            use_direct_dsp=direct,
        )

    scalar_16 = lower(legacy, 16)
    scalar_64 = lower(legacy, 64)
    assert scalar_16.graph_hash == scalar_64.graph_hash
    assert lower(continuous, 16).graph_hash != scalar_16.graph_hash
    assert lower(legacy, 16, direct=True).graph_hash != scalar_16.graph_hash


def test_graph_hash_ignores_descriptive_metadata_only():
    tensors = (TensorSpec("value", (1,)),)
    ops = (OpSpec("make", "source", outputs=("value",)),)
    first = DeployGraph(tensors=tensors, ops=ops, metadata={"note": "first"})
    second = DeployGraph(tensors=tensors, ops=ops, metadata={"note": "second"})
    semantic = DeployGraph(
        tensors=tensors,
        ops=ops,
        metadata={"quantization_contract": "continuous_q7_v2"},
    )
    assert first.graph_hash == second.graph_hash
    assert first.graph_hash != semantic.graph_hash


def test_graph_validator_rejects_ghost_output():
    graph = DeployGraph(
        tensors=(
            TensorSpec("made", (1,)),
            TensorSpec("ghost", (1,), storage="external"),
        ),
        ops=(OpSpec("make", "source", outputs=("made",)),),
        graph_outputs=("ghost",),
    )

    with pytest.raises(ValueError, match="ghost has no producer"):
        graph.validate()


def test_graph_validator_allows_explicit_input_passthrough():
    graph = DeployGraph(
        tensors=(TensorSpec("made", (1,)),),
        ops=(OpSpec("make", "source", outputs=("made",)),),
        graph_inputs=("passthrough",),
        graph_outputs=("passthrough",),
    )

    graph.validate()


def test_graph_validator_rejects_non_power_of_two_scratch_alignment():
    graph = DeployGraph(
        tensors=(TensorSpec("value", (1,)),),
        ops=(
            OpSpec(
                "make",
                "source",
                outputs=("value",),
                scratch=(ScratchSpec("workspace", 12, alignment=3),),
            ),
        ),
    )

    with pytest.raises(ValueError, match="invalid scratch"):
        graph.validate()


def test_non_cmsis_graph_rejects_message_batching():
    with pytest.raises(ValueError, match="only by the CMSIS-NN graph"):
        lower_autorole_cell(
            load_config("configs/default.yaml"),
            Shape(),
            cmsis_output_tile=16,
            cmsis_message_batch=2,
            use_cmsis_nn=False,
        )


def _pointwise_alias_graph(
    kernel_id: str, *, later_input_use: bool = False, attrs: dict | None = None
) -> DeployGraph:
    ops = [
        OpSpec("make_input", "source", outputs=("input",)),
        OpSpec(
            "pointwise",
            "saturating_add",
            inputs=("input",),
            outputs=("output",),
            kernel_id=kernel_id,
            attrs=attrs or {},
        ),
    ]
    if later_input_use:
        ops.append(OpSpec("consume_old_input", "sink", inputs=("input",)))
    return DeployGraph(
        tensors=(TensorSpec("input", (16,)), TensorSpec("output", (16,))),
        ops=tuple(ops),
        graph_outputs=("output",),
    )


def test_safe_kernel_alias_is_applied_with_explicit_provenance():
    plan = plan_memory(_pointwise_alias_graph("saturating_add_q7"))
    allocations = {item.tensor: item for item in plan.allocations}

    assert plan.activation_arena_bytes == 16
    assert allocations["input"].offset == allocations["output"].offset
    assert plan.peak_live_bytes == 16
    assert len(plan.alias_decisions) == 1
    decision = plan.alias_decisions[0]
    assert decision.allowed is True
    assert decision.applied is True
    assert decision.contract_known is True
    assert decision.policy == "pointwise_last_use"
    assert decision.provenance == "kernel_contracts_v1"
    assert plan.as_dict()["alias_decisions"][0]["applied"] is True


def test_safe_capability_is_not_applied_before_the_last_consumer():
    plan = plan_memory(
        _pointwise_alias_graph("saturating_add_q7", later_input_use=True)
    )

    assert plan.activation_arena_bytes == 32
    assert len(plan.alias_decisions) == 1
    decision = plan.alias_decisions[0]
    assert decision.allowed is False
    assert decision.applied is False
    assert "last consumer" in decision.reason


def test_unknown_kernel_inplace_claim_fails_closed_in_the_planner():
    plan = plan_memory(
        _pointwise_alias_graph("nas_magic", attrs={"inplace": True})
    )

    assert plan.activation_arena_bytes == 32
    assert len(plan.alias_decisions) == 1
    decision = plan.alias_decisions[0]
    assert decision.contract_known is False
    assert decision.allowed is False
    assert decision.applied is False
    assert "unknown kernel" in decision.reason
