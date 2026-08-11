from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace

import pytest

from autorole.export.deploy_graph import lower_autorole_cell
from autorole.hardware.compute_graph import (
    DeployGraph,
    OpSpec,
    ScratchSpec,
    TensorSpec,
)
from autorole.hardware.memory_planner import plan_memory
from autorole.hardware.schedule_profile import (
    build_conditional_schedule_profile,
    profile_conditional_path,
)
from autorole.utils.config import load_config


@dataclass(frozen=True)
class Shape:
    hidden_dim: int = 16
    sensor_embed_dim: int = 16
    msg_embed_dim: int = 16
    message_dim: int = 8
    state_depth: int = 2


def _graph() -> DeployGraph:
    cfg = deepcopy(load_config("configs/qat_q7_smoke.yaml"))
    cfg["model"]["conditional_head_execution"] = {
        "mode": "scheduled_duty_cycle",
        "credit_denominator_q8": 255,
        "message_off_output": "retain_previous",
        "task_off_output": "retain_previous",
    }
    return lower_autorole_cell(
        cfg,
        Shape(),
        cmsis_output_tile=16,
        cmsis_message_batch=1,
        use_cmsis_nn=False,
    )


def _profile():
    return build_conditional_schedule_profile(
        _graph(), retained_outputs={"outgoing", "task_logits"}
    )


def _path(profile, *, message: bool, task: bool):
    expected = {
        "message_head_active": message,
        "task_head_active": task,
    }
    return next(
        path
        for path in profile.paths
        if {row.name: row.active for row in path.predicate_trace} == expected
    )


def _validity(path) -> dict[str, str]:
    return {row.tensor: row.source for row in path.output_validity}


def test_full_active_path_equals_the_existing_static_plan() -> None:
    graph = _graph()
    static = plan_memory(graph)
    profile = build_conditional_schedule_profile(
        graph, retained_outputs={"outgoing", "task_logits"}
    )
    path = _path(profile, message=True, task=True)

    assert path.active_ops == tuple(op.name for op in graph.ops)
    assert path.skipped_ops == ()
    assert path.activation_arena_bytes == static.activation_arena_bytes
    assert path.activation_bank_bytes == static.bank_bytes
    assert path.kernel_scratch_bytes == static.kernel_reserved_bytes
    assert path.persistent_bytes == static.persistent_bytes
    assert path.unknown_combined_peak is True
    assert _validity(path)["outgoing"] == "produced_current"
    assert _validity(path)["task_logits"] == "produced_current"


def test_message_head_only_skip_has_a_path_and_retains_output() -> None:
    path = _path(_profile(), message=False, task=True)

    assert "message_head_pack" not in path.active_ops
    assert "message_head" not in path.active_ops
    assert "message_head_pack" in path.skipped_ops
    assert "message_head" in path.skipped_ops
    assert "task_head" in path.active_ops
    assert _validity(path)["outgoing"] == "retained_previous"
    assert _validity(path)["task_logits"] == "produced_current"


def test_task_head_only_skip_has_a_path_and_retains_output() -> None:
    path = _path(_profile(), message=True, task=False)

    assert "message_head" in path.active_ops
    assert "task_head" not in path.active_ops
    assert "task_head" in path.skipped_ops
    assert _validity(path)["outgoing"] == "produced_current"
    assert _validity(path)["task_logits"] == "retained_previous"


def test_both_heads_skipped_have_a_canonical_trace() -> None:
    path = _path(_profile(), message=False, task=False)

    assert [(row.name, row.active) for row in path.predicate_trace] == [
        ("message_head_active", False),
        ("task_head_active", False),
    ]
    assert {"message_head_pack", "message_head", "task_head"}.issubset(
        path.skipped_ops
    )
    assert _validity(path)["outgoing"] == "retained_previous"
    assert _validity(path)["task_logits"] == "retained_previous"


def test_union_allocation_dominates_every_path_without_fabricating_a_total() -> None:
    profile = _profile()

    assert profile.unknown_combined_peak is True
    assert profile.excluded_resource_categories == (
        "linked_static_sram",
        "measured_stack_high_water",
        "os_and_radio_buffers",
    )
    for path in profile.paths:
        assert profile.union_activation_arena_bytes >= path.activation_arena_bytes
        assert profile.union_kernel_scratch_bytes >= path.kernel_scratch_bytes
        assert profile.persistent_bytes == path.persistent_bytes
        for bank, size in path.activation_bank_bytes.items():
            assert profile.union_activation_bank_bytes[bank] >= size


def test_memory_categories_stay_separate_when_all_are_nonzero() -> None:
    graph = DeployGraph(
        tensors=(
            TensorSpec("activation", (8,)),
            TensorSpec("state", (12,), storage="persistent"),
        ),
        ops=(
            OpSpec(
                "make",
                "source",
                outputs=("activation",),
                scratch=(ScratchSpec("kernel", 16),),
            ),
        ),
        graph_outputs=("activation",),
    )

    profile = build_conditional_schedule_profile(graph)
    path = profile.paths[0]

    assert path.activation_arena_bytes == 8
    assert path.kernel_scratch_bytes == 16
    assert path.persistent_bytes == 12
    assert profile.union_activation_arena_bytes == 8
    assert profile.union_kernel_scratch_bytes == 16
    assert profile.persistent_bytes == 12
    assert "planned_neural_sram_bytes" not in path.as_dict()
    assert "combined_peak_bytes" not in profile.as_dict()


def test_stale_retained_graph_output_is_rejected() -> None:
    with pytest.raises(ValueError, match="stale retained output 'outgoing'"):
        profile_conditional_path(
            _graph(),
            {"message_head_active": False, "task_head_active": True},
            retained_outputs={"task_logits"},
        )


def test_trace_and_hash_are_deterministic_across_mapping_order() -> None:
    graph = _graph()
    first = profile_conditional_path(
        graph,
        {"message_head_active": False, "task_head_active": True},
        retained_outputs={"task_logits", "outgoing"},
    )
    second = profile_conditional_path(
        graph,
        {"task_head_active": True, "message_head_active": False},
        retained_outputs={"outgoing", "task_logits"},
    )

    assert first.predicate_trace == second.predicate_trace
    assert first.path_hash == second.path_hash
    assert _profile().profile_hash == _profile().profile_hash


def test_generator_retained_outputs_apply_to_every_predicate_path() -> None:
    profile = build_conditional_schedule_profile(
        _graph(),
        retained_outputs=(name for name in ("outgoing", "task_logits")),
    )

    both_skipped = _path(profile, message=False, task=False)
    assert _validity(both_skipped) == {
        "state_hidden": "produced_current",
        "role_latent": "produced_current",
        "outgoing": "retained_previous",
        "task_logits": "retained_previous",
    }


def test_head_macs_can_drop_even_when_the_activation_arena_does_not() -> None:
    profile = _profile()
    full = _path(profile, message=True, task=True)
    skipped = _path(profile, message=False, task=False)

    assert full.conditional_head_macs == 200
    assert skipped.conditional_head_macs == 0
    assert skipped.conditional_head_macs < full.conditional_head_macs
    assert skipped.unknown_total_macs is True
    assert skipped.activation_arena_bytes == full.activation_arena_bytes
    assert full.mac_scope == (
        "conditional_external_dense_heads_plus_declaration_only_attrs"
    )
    assert any("message_head_pack" in reason for reason in full.unknown_mac_reasons)
    assert _profile().mac_scope == full.mac_scope


def test_declared_macs_are_explicitly_declaration_only() -> None:
    graph = _graph()
    ops = tuple(
        replace(
            op,
            attrs={**dict(op.attrs), "macs": 123},
        )
        if op.name == "message_head"
        else op
        for op in graph.ops
    )
    path = profile_conditional_path(
        replace(graph, ops=ops),
        {"message_head_active": True, "task_head_active": False},
        retained_outputs={"task_logits", "outgoing"},
    )

    assert path.conditional_head_macs == 123
    assert path.unknown_total_macs is True
    assert path.unknown_mac_reasons == (
        "message_head_pack: conditional kind 'role_condition_pack' has no MAC contract",
        "message_head: attrs['macs'] is declaration-only in the current IR",
    )


def test_unknown_predicate_and_binding_fail_closed() -> None:
    graph = _graph()
    bad_ops = tuple(
        replace(op, predicate="temperature>0") if op.name == "task_head" else op
        for op in graph.ops
    )
    with pytest.raises(ValueError, match="unknown predicate"):
        build_conditional_schedule_profile(
            replace(graph, ops=bad_ops),
            retained_outputs={"outgoing", "task_logits"},
        )
    with pytest.raises(ValueError, match="unknown predicate binding"):
        profile_conditional_path(
            graph,
            {
                "message_head_active": True,
                "task_head_active": True,
                "extra": False,
            },
            retained_outputs={"outgoing", "task_logits"},
        )

    with pytest.raises(ValueError, match="binding keys must be strings"):
        profile_conditional_path(
            graph,
            {
                "message_head_active": True,
                "task_head_active": True,
                1: False,
            },
            retained_outputs={"outgoing", "task_logits"},
        )

    malformed = tuple(
        replace(op, predicate=[])
        if op.name == "task_head"
        else op
        for op in graph.ops
    )
    with pytest.raises(ValueError, match="predicate expression.*string"):
        build_conditional_schedule_profile(
            replace(graph, ops=malformed),
            retained_outputs={"outgoing", "task_logits"},
        )


def test_graph_without_always_on_trunk_fails_with_stable_contract_error() -> None:
    graph = DeployGraph(
        tensors=(TensorSpec("output", (8,), storage="external"),),
        ops=(
            OpSpec(
                "conditional_output",
                "source",
                outputs=("output",),
                predicate="message_credit_q8+message_gate_q8>=255",
                attrs={"off_output": "retain_previous"},
            ),
        ),
        graph_outputs=("output",),
    )

    with pytest.raises(ValueError, match="always-on operator"):
        build_conditional_schedule_profile(graph, retained_outputs={"output"})


@pytest.mark.parametrize("storage", ["stack", "radio", "mystery"])
def test_unknown_tensor_storage_fails_closed(storage: str) -> None:
    graph = DeployGraph(
        tensors=(
            TensorSpec("hidden", (100,), storage=storage),
            TensorSpec("output", (1,), storage="external"),
        ),
        ops=(
            OpSpec("make", "source", outputs=("hidden",)),
            OpSpec("emit", "copy", inputs=("hidden",), outputs=("output",)),
        ),
        graph_outputs=("output",),
    )

    with pytest.raises(ValueError, match="unsupported storage"):
        build_conditional_schedule_profile(graph)


def test_internal_conditional_output_reports_unknown_mac_scope() -> None:
    graph = DeployGraph(
        tensors=(
            TensorSpec("source", (8,)),
            TensorSpec("hidden", (8,)),
        ),
        ops=(
            OpSpec("make", "source", outputs=("source",)),
            OpSpec(
                "conditional_hidden",
                "dense_q7",
                inputs=("source",),
                outputs=("hidden",),
                predicate="message_credit_q8+message_gate_q8>=255",
                attrs={"off_output": "retain_previous"},
            ),
        ),
        graph_outputs=("hidden",),
    )

    path = profile_conditional_path(graph, {"message_head_active": True})
    assert path.conditional_head_macs == 0
    assert path.mac_scope == (
        "conditional_external_dense_heads_plus_declaration_only_attrs"
    )
    assert path.unknown_total_macs is True
    assert path.unknown_mac_reasons == (
        "conditional_hidden: conditional dense output is not an external head",
    )


def test_unknown_alias_claim_fails_closed() -> None:
    graph = DeployGraph(
        tensors=(TensorSpec("a", (8,)), TensorSpec("b", (8,))),
        ops=(
            OpSpec("make", "source", outputs=("a",)),
            OpSpec(
                "mystery",
                "pointwise",
                inputs=("a",),
                outputs=("b",),
                kernel_id="unknown_kernel",
                attrs={"inplace": True},
            ),
        ),
        graph_outputs=("b",),
    )

    with pytest.raises(ValueError, match="unknown alias contract"):
        build_conditional_schedule_profile(graph)


def test_skipped_activation_producer_cannot_escape_its_lifetime() -> None:
    graph = DeployGraph(
        tensors=(TensorSpec("temporary", (8,)), TensorSpec("result", (8,))),
        ops=(
            OpSpec(
                "conditional_make",
                "source",
                outputs=("temporary",),
                predicate="message_credit_q8+message_gate_q8>=255",
                attrs={"off_output": "retain_previous"},
            ),
            OpSpec(
                "always_consume",
                "copy",
                inputs=("temporary",),
                outputs=("result",),
            ),
        ),
        graph_outputs=("result",),
    )

    with pytest.raises(ValueError, match="activation lifetime"):
        profile_conditional_path(
            graph,
            {"message_head_active": False},
            retained_outputs={"temporary"},
        )
