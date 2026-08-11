"""Predicate-aware execution and memory profiles for deployment graphs."""
from __future__ import annotations
from dataclasses import asdict, dataclass, replace
import hashlib
import itertools
import json
from typing import Iterable, Mapping
from autorole.hardware.compute_graph import DeployGraph, OpSpec, TensorSpec
from autorole.hardware.kernel_contracts import (
    evaluate_output_alias,
    kernel_alias_contract,
)
from autorole.hardware.memory_planner import MemoryPlan, plan_memory
_PREDICATES = {
    "message_credit_q8+message_gate_q8>=255": "message_head_active",
    "task_credit_q8+task_gate_q8>=255": "task_head_active",
}
_SUPPORTED_STORAGE = frozenset({"activation", "persistent", "external"})
_MAC_SCOPE = "conditional_external_dense_heads_plus_declaration_only_attrs"
_ALIAS_ATTRIBUTE_NAMES = frozenset({"alias_of", "inplace", "output_alias"})
_EXCLUDED_RESOURCES = (
    "linked_static_sram",
    "measured_stack_high_water",
    "os_and_radio_buffers",
)
@dataclass(frozen=True)
class PredicateDecision:
    name: str
    expression: str
    active: bool
@dataclass(frozen=True)
class OutputValidity:
    tensor: str
    source: str
    is_valid: bool = True
@dataclass(frozen=True)
class SchedulePathProfile:
    graph_hash: str
    predicate_trace: tuple[PredicateDecision, ...]
    active_ops: tuple[str, ...]
    skipped_ops: tuple[str, ...]
    conditional_head_macs: int
    unknown_total_macs: bool
    activation_bank_bytes: dict[str, int]
    activation_arena_bytes: int
    kernel_scratch_bytes: int
    persistent_bytes: int
    unknown_combined_peak: bool
    required_retained_outputs: tuple[str, ...]
    output_validity: tuple[OutputValidity, ...]
    mac_scope: str
    unknown_mac_reasons: tuple[str, ...]
    path_hash: str
    def as_dict(self) -> dict:
        return {
            **asdict(self),
            "predicate_trace": [asdict(row) for row in self.predicate_trace],
            "output_validity": [asdict(row) for row in self.output_validity],
        }
@dataclass(frozen=True)
class ConditionalScheduleProfile:
    graph_hash: str
    predicate_names: tuple[str, ...]
    paths: tuple[SchedulePathProfile, ...]
    union_activation_bank_bytes: dict[str, int]
    union_activation_arena_bytes: int
    union_kernel_scratch_bytes: int
    persistent_bytes: int
    unknown_combined_peak: bool
    excluded_resource_categories: tuple[str, ...]
    mac_scope: str
    unknown_mac_reasons: tuple[str, ...]
    profile_hash: str
    def as_dict(self) -> dict:
        return {
            **asdict(self),
            "paths": [path.as_dict() for path in self.paths],
        }
def _sha256(payload: object) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()
def _predicate_contract(graph: DeployGraph) -> tuple[tuple[str, str], ...]:
    found: dict[str, str] = {}
    for op in graph.ops:
        expression = op.predicate
        if not isinstance(expression, str):
            raise ValueError(
                f"predicate expression on operator {op.name!r} must be a string"
            )
        if expression == "always":
            continue
        name = _PREDICATES.get(expression)
        if name is None:
            raise ValueError(
                f"unknown predicate {expression!r} on operator {op.name!r}; "
                "conditional scheduling fails closed"
            )
        previous = found.setdefault(name, expression)
        if previous != expression:
            raise ValueError(f"predicate name {name!r} has conflicting expressions")
    return tuple((name, found[name]) for name in sorted(found))
def _validate_profile_graph(graph: DeployGraph) -> tuple[tuple[str, str], ...]:
    graph.validate()
    for tensor in graph.tensors:
        if not isinstance(tensor.storage, str) or tensor.storage not in _SUPPORTED_STORAGE:
            raise ValueError(
                f"tensor {tensor.name!r} has unsupported storage {tensor.storage!r}"
            )
    contract = _predicate_contract(graph)
    if not any(op.predicate == "always" for op in graph.ops):
        raise ValueError(
            "conditional scheduling requires at least one always-on operator"
        )
    return contract
def _canonical_trace(
    contract: tuple[tuple[str, str], ...], bindings: Mapping[str, bool]
) -> tuple[PredicateDecision, ...]:
    expected = {name for name, _ in contract}
    try:
        keys = tuple(bindings.keys())
    except AttributeError:
        raise ValueError("predicate bindings must be a mapping") from None
    if any(not isinstance(key, str) for key in keys):
        raise ValueError("predicate binding keys must be strings")
    supplied = set(keys)
    unknown = supplied - expected
    missing = expected - supplied
    if unknown:
        raise ValueError(
            "unknown predicate binding(s): " + ", ".join(sorted(unknown))
        )
    if missing:
        raise ValueError(
            "missing predicate binding(s): " + ", ".join(sorted(missing))
        )
    rows = []
    for name, expression in contract:
        active = bindings[name]
        if not isinstance(active, bool):
            raise ValueError(f"predicate binding {name!r} must be bool")
        rows.append(PredicateDecision(name, expression, active))
    return tuple(rows)
def _op_is_active(op: OpSpec, decisions: Mapping[str, bool]) -> bool:
    if op.predicate == "always":
        return True
    name = _PREDICATES.get(op.predicate)
    if name is None:
        raise ValueError(f"unknown predicate {op.predicate!r}")
    return decisions[name]
def _validate_alias_claims(graph: DeployGraph) -> None:
    for index, op in enumerate(graph.ops):
        claimed = any(
            name in op.attrs and op.attrs[name] not in (False, None, "")
            for name in _ALIAS_ATTRIBUTE_NAMES
        )
        if not claimed:
            continue
        contract = kernel_alias_contract(op.kernel_id)
        if not contract.known:
            raise ValueError(
                f"unknown alias contract for kernel {op.kernel_id!r} on {op.name!r}"
            )
        if len(op.inputs) != 1 or len(op.outputs) != 1:
            raise ValueError(
                f"alias claim on {op.name!r} requires one input and one output"
            )
        decision = evaluate_output_alias(
            graph, index, op.inputs[0], op.outputs[0]
        )
        if not decision.allowed:
            raise ValueError(
                f"unsafe alias claim on {op.name!r}: {decision.reason}"
            )
def _tensor_map(graph: DeployGraph) -> dict[str, TensorSpec]:
    return {tensor.name: tensor for tensor in graph.tensors}
def _validate_active_lifetimes(
    graph: DeployGraph,
    active_indices: tuple[int, ...],
    retained: frozenset[str],
) -> tuple[str, ...]:
    tensors = _tensor_map(graph)
    active = set(active_indices)
    available = set(graph.graph_inputs) | {
        tensor.name for tensor in graph.tensors if tensor.storage == "persistent"
    }
    required: set[str] = set()
    for index, op in enumerate(graph.ops):
        if index not in active:
            continue
        for name in op.inputs:
            if name in available:
                continue
            tensor = tensors.get(name)
            skipped_producers = [
                producer
                for producer_index, producer in enumerate(graph.ops[:index])
                if producer_index not in active and name in producer.outputs
            ]
            retained_by_contract = bool(skipped_producers) and all(
                producer.attrs.get("off_output") == "retain_previous"
                for producer in skipped_producers
            )
            if tensor is not None and tensor.storage == "activation":
                raise ValueError(
                    f"activation lifetime for {name!r} crosses a skipped producer"
                )
            if retained_by_contract and name in retained:
                available.add(name)
                required.add(name)
                continue
            raise ValueError(
                f"operator {op.name!r} consumes unavailable tensor {name!r}"
            )
        available.update(op.outputs)
    return tuple(sorted(required))
def _output_validity(
    graph: DeployGraph,
    active_indices: tuple[int, ...],
    retained: frozenset[str],
) -> tuple[tuple[OutputValidity, ...], tuple[str, ...]]:
    active = set(active_indices)
    current = {
        name
        for index, op in enumerate(graph.ops)
        if index in active
        for name in op.outputs
    }
    tensors = _tensor_map(graph)
    rows: list[OutputValidity] = []
    required: list[str] = []
    for name in graph.graph_outputs:
        if name in current:
            rows.append(OutputValidity(name, "produced_current"))
            continue
        if name in graph.graph_inputs:
            rows.append(OutputValidity(name, "input_passthrough"))
            continue
        skipped = [
            op
            for index, op in enumerate(graph.ops)
            if index not in active and name in op.outputs
        ]
        if not skipped or not all(
            op.attrs.get("off_output") == "retain_previous" for op in skipped
        ):
            raise ValueError(f"graph output {name!r} has no active producer")
        tensor = tensors.get(name)
        if tensor is None or tensor.storage not in {"external", "persistent"}:
            raise ValueError(
                f"retained graph output {name!r} has unsafe storage lifetime"
            )
        required.append(name)
        if name not in retained:
            raise ValueError(
                f"stale retained output {name!r}; no valid previous value was declared"
            )
        rows.append(OutputValidity(name, "retained_previous"))
    return tuple(rows), tuple(sorted(required))
def _project_graph(
    graph: DeployGraph,
    active_indices: tuple[int, ...],
    required_retained: tuple[str, ...],
) -> DeployGraph:
    active_ops = tuple(graph.ops[index] for index in active_indices)
    referenced = {
        name for op in active_ops for name in (*op.inputs, *op.outputs)
    }
    tensors = tuple(
        tensor
        for tensor in graph.tensors
        if tensor.storage != "activation" or tensor.name in referenced
    )
    graph_inputs = tuple(
        dict.fromkeys((*graph.graph_inputs, *required_retained))
    )
    return replace(
        graph,
        tensors=tensors,
        ops=active_ops,
        graph_inputs=graph_inputs,
    )
def _conditional_head_macs(
    graph: DeployGraph, active_indices: tuple[int, ...]
) -> tuple[int, tuple[str, ...]]:
    tensors = _tensor_map(graph)
    total = 0
    unknown: list[str] = []
    for index in active_indices:
        op = graph.ops[index]
        if op.predicate == "always":
            continue
        if "macs" in op.attrs:
            macs = op.attrs["macs"]
            if isinstance(macs, bool) or not isinstance(macs, int) or macs < 0:
                raise ValueError(f"operator {op.name!r} has invalid MAC count")
            total += macs
            unknown.append(
                f"{op.name}: attrs['macs'] is declaration-only in the current IR"
            )
            continue
        if op.kind != "dense_q7":
            unknown.append(
                f"{op.name}: conditional kind {op.kind!r} has no MAC contract"
            )
            continue
        if len(op.inputs) != 1 or len(op.outputs) != 1:
            raise ValueError(f"dense operator {op.name!r} has unresolved arity")
        input_tensor = tensors.get(op.inputs[0])
        output_tensor = tensors.get(op.outputs[0])
        if input_tensor is None or output_tensor is None:
            raise ValueError(f"dense operator {op.name!r} has unresolved tensors")
        if output_tensor.storage != "external":
            unknown.append(
                f"{op.name}: conditional dense output is not an external head"
            )
            continue
        output_elements = 1
        for extent in output_tensor.shape:
            output_elements *= extent
        total += input_tensor.shape[-1] * output_elements
    return total, tuple(unknown)
def _path_payload(
    graph: DeployGraph,
    trace: tuple[PredicateDecision, ...],
    active_indices: tuple[int, ...],
    plan: MemoryPlan,
    validity: tuple[OutputValidity, ...],
    required: tuple[str, ...],
) -> dict:
    conditional_macs, unknown_mac_reasons = _conditional_head_macs(
        graph, active_indices
    )
    active = set(active_indices)
    return {
        "schema": "conditional_schedule_path_v1",
        "graph_hash": graph.graph_hash,
        "predicate_trace": [asdict(row) for row in trace],
        "active_ops": [graph.ops[index].name for index in active_indices],
        "skipped_ops": [
            op.name
            for index, op in enumerate(graph.ops)
            if index not in active
        ],
        "conditional_head_macs": conditional_macs,
        "mac_scope": _MAC_SCOPE,
        "unknown_mac_reasons": unknown_mac_reasons,
        "unknown_total_macs": True,
        "activation_bank_bytes": plan.bank_bytes,
        "activation_arena_bytes": plan.activation_arena_bytes,
        "kernel_scratch_bytes": plan.kernel_reserved_bytes,
        "persistent_bytes": plan.persistent_bytes,
        "unknown_combined_peak": True,
        "required_retained_outputs": list(required),
        "output_validity": [asdict(row) for row in validity],
    }
def profile_conditional_path(
    graph: DeployGraph,
    predicate_bindings: Mapping[str, bool],
    *,
    retained_outputs: Iterable[str] = (),
) -> SchedulePathProfile:
    """Profile one exact predicate path with explicit retained-state validity."""
    contract = _validate_profile_graph(graph)
    _validate_alias_claims(graph)
    trace = _canonical_trace(contract, predicate_bindings)
    decisions = {row.name: row.active for row in trace}
    retained = frozenset(str(name) for name in retained_outputs)
    known = set(graph.graph_inputs) | {tensor.name for tensor in graph.tensors}
    unknown_retained = retained - known
    if unknown_retained:
        raise ValueError(
            "unknown retained output(s): " + ", ".join(sorted(unknown_retained))
        )
    active_indices = tuple(
        index
        for index, op in enumerate(graph.ops)
        if _op_is_active(op, decisions)
    )
    lifetime_required = _validate_active_lifetimes(
        graph, active_indices, retained
    )
    validity, output_required = _output_validity(
        graph, active_indices, retained
    )
    required = tuple(sorted(set(lifetime_required) | set(output_required)))
    projected = _project_graph(graph, active_indices, required)
    plan = plan_memory(projected)
    if plan.unsupported_reasons:
        raise ValueError(
            "path memory planning is unsupported: "
            + "; ".join(plan.unsupported_reasons)
        )
    payload = _path_payload(
        graph, trace, active_indices, plan, validity, required
    )
    return SchedulePathProfile(
        graph_hash=graph.graph_hash,
        predicate_trace=trace,
        active_ops=tuple(payload["active_ops"]),
        skipped_ops=tuple(payload["skipped_ops"]),
        conditional_head_macs=payload["conditional_head_macs"],
        unknown_total_macs=True,
        activation_bank_bytes=plan.bank_bytes,
        activation_arena_bytes=plan.activation_arena_bytes,
        kernel_scratch_bytes=plan.kernel_reserved_bytes,
        persistent_bytes=plan.persistent_bytes,
        unknown_combined_peak=True,
        required_retained_outputs=required,
        output_validity=validity,
        mac_scope=payload["mac_scope"],
        unknown_mac_reasons=tuple(payload["unknown_mac_reasons"]),
        path_hash=_sha256(payload),
    )
def build_conditional_schedule_profile(
    graph: DeployGraph,
    *,
    retained_outputs: Iterable[str] = (),
) -> ConditionalScheduleProfile:
    """Enumerate predicate paths and retain the full graph as union allocation."""
    contract = _validate_profile_graph(graph)
    _validate_alias_claims(graph)
    retained = tuple(retained_outputs)  # Freeze a possible one-shot iterable.
    paths = tuple(
        profile_conditional_path(
            graph,
            dict(zip((name for name, _ in contract), values, strict=True)),
            retained_outputs=retained,
        )
        for values in itertools.product((False, True), repeat=len(contract))
    )
    union = plan_memory(graph)
    if union.unsupported_reasons:
        raise ValueError(
            "union memory planning is unsupported: "
            + "; ".join(union.unsupported_reasons)
        )
    for path in paths:
        if path.activation_arena_bytes > union.activation_arena_bytes:
            raise ValueError("union activation arena does not dominate every path")
        if path.kernel_scratch_bytes > union.kernel_reserved_bytes:
            raise ValueError("union kernel scratch does not dominate every path")
        if path.persistent_bytes != union.persistent_bytes:
            raise ValueError("persistent allocation differs across predicate paths")
        for bank, size in path.activation_bank_bytes.items():
            if size > union.bank_bytes.get(bank, 0):
                raise ValueError(
                    f"union allocation does not dominate path bank {bank!r}"
                )
    payload = {
        "schema": "conditional_schedule_profile_v1",
        "graph_hash": graph.graph_hash,
        "predicate_names": [name for name, _ in contract],
        "path_hashes": [path.path_hash for path in paths],
        "union_activation_bank_bytes": union.bank_bytes,
        "union_activation_arena_bytes": union.activation_arena_bytes,
        "union_kernel_scratch_bytes": union.kernel_reserved_bytes,
        "persistent_bytes": union.persistent_bytes,
        "unknown_combined_peak": True,
        "excluded_resource_categories": list(_EXCLUDED_RESOURCES),
        "mac_scope": _MAC_SCOPE,
        "unknown_mac_reasons": sorted(
            {
                reason
                for path in paths
                for reason in path.unknown_mac_reasons
            }
        ),
    }
    return ConditionalScheduleProfile(
        graph_hash=graph.graph_hash,
        predicate_names=tuple(payload["predicate_names"]),
        paths=paths,
        union_activation_bank_bytes=union.bank_bytes,
        union_activation_arena_bytes=union.activation_arena_bytes,
        union_kernel_scratch_bytes=union.kernel_reserved_bytes,
        persistent_bytes=union.persistent_bytes,
        unknown_combined_peak=True,
        excluded_resource_categories=_EXCLUDED_RESOURCES,
        mac_scope=_MAC_SCOPE,
        unknown_mac_reasons=tuple(
            sorted(
                {
                    reason
                    for path in paths
                    for reason in path.unknown_mac_reasons
                }
            )
        ),
        profile_hash=_sha256(payload),
    )
__all__ = [
    "ConditionalScheduleProfile",
    "OutputValidity",
    "PredicateDecision",
    "SchedulePathProfile",
    "build_conditional_schedule_profile",
    "profile_conditional_path",
]
