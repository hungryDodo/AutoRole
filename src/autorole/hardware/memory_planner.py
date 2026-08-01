"""Deterministic bank-aware FirstFit planner for static deployment graphs."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from autorole.hardware.compute_graph import DeployGraph, TensorSpec
from autorole.hardware.kernel_contracts import (
    evaluate_output_alias,
    kernel_alias_contract,
)


def _align(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


@dataclass(frozen=True)
class TensorAllocation:
    tensor: str
    bank: str
    offset: int
    size_bytes: int
    live_begin: int
    live_end: int


@dataclass(frozen=True)
class AliasPlanDecision:
    op: str
    op_index: int
    input_tensor: str
    output_tensor: str
    kernel_id: str
    contract_known: bool
    policy: str
    allowed: bool
    applied: bool
    reason: str
    provenance: str = "kernel_contracts_v1"


@dataclass(frozen=True)
class MemoryPlan:
    graph_hash: str
    policy: str
    bank_bytes: dict[str, int]
    activation_arena_bytes: int
    kernel_reserved_bytes: int
    persistent_bytes: int
    planned_neural_sram_bytes: int
    peak_live_bytes: int
    peak_op: str
    peak_live_tensors: tuple[str, ...]
    allocations: tuple[TensorAllocation, ...]
    alias_decisions: tuple[AliasPlanDecision, ...]
    unsupported_reasons: tuple[str, ...]

    def as_dict(self) -> dict:
        return {
            **asdict(self),
            "allocations": [asdict(item) for item in self.allocations],
            "alias_decisions": [asdict(item) for item in self.alias_decisions],
        }


def _lifetimes(graph: DeployGraph) -> dict[str, tuple[int, int]]:
    mentions: dict[str, list[int]] = {tensor.name: [] for tensor in graph.tensors}
    produced: dict[str, list[int]] = {tensor.name: [] for tensor in graph.tensors}
    for index, op in enumerate(graph.ops):
        for name in (*op.inputs, *op.outputs):
            if name in mentions:
                mentions[name].append(index)
        for name in op.outputs:
            if name in produced:
                produced[name].append(index)
    result = {}
    for tensor in graph.tensors:
        if tensor.storage != "activation":
            continue
        if not produced[tensor.name]:
            raise ValueError(f"activation tensor {tensor.name} has no producer")
        first = min(produced[tensor.name])
        if any(index < first for index in mentions[tensor.name]):
            raise ValueError(f"tensor {tensor.name} is consumed before production")
        result[tensor.name] = (first, max(mentions[tensor.name]))
    return result


def _overlap(left: tuple[int, int], right: tuple[int, int]) -> bool:
    return not (left[1] < right[0] or right[1] < left[0])


def _allocate_bank(
    tensors: list[TensorSpec],
    lifetimes: dict[str, tuple[int, int]],
    alias_roots: dict[str, str],
) -> tuple[list[TensorAllocation], int]:
    groups: dict[str, list[TensorSpec]] = {}
    for tensor in tensors:
        groups.setdefault(alias_roots[tensor.name], []).append(tensor)

    allocations: list[TensorAllocation] = []
    physical: list[tuple[int, int, int, int, tuple[str, ...]]] = []
    ordered = sorted(
        groups.values(),
        key=lambda members: (
            min(lifetimes[tensor.name][0] for tensor in members),
            -max(_align(tensor.size_bytes, tensor.alignment) for tensor in members),
            min(tensor.name for tensor in members),
        ),
    )
    for members in ordered:
        names = tuple(sorted(tensor.name for tensor in members))
        lifetime = (
            min(lifetimes[name][0] for name in names),
            max(lifetimes[name][1] for name in names),
        )
        size_bytes = max(tensor.size_bytes for tensor in members)
        alignment = max(tensor.alignment for tensor in members)
        conflicts = sorted(
            (
                item
                for item in physical
                if _overlap(lifetime, (item[2], item[3]))
            ),
            key=lambda item: item[0],
        )
        offset = 0
        while True:
            offset = _align(offset, alignment)
            collision = next(
                (
                    item
                    for item in conflicts
                    if offset < item[0] + item[1]
                    and item[0] < offset + size_bytes
                ),
                None,
            )
            if collision is None:
                break
            offset = collision[0] + collision[1]
        physical.append((offset, size_bytes, lifetime[0], lifetime[1], names))
        for tensor in members:
            tensor_lifetime = lifetimes[tensor.name]
            allocations.append(
                TensorAllocation(
                    tensor=tensor.name,
                    bank=tensor.bank,
                    offset=offset,
                    size_bytes=tensor.size_bytes,
                    live_begin=tensor_lifetime[0],
                    live_end=tensor_lifetime[1],
                )
            )
    used = max((offset + size for offset, size, *_ in physical), default=0)
    return allocations, used


def _alias_plan(
    graph: DeployGraph,
) -> tuple[tuple[AliasPlanDecision, ...], dict[str, str]]:
    activation_names = {
        tensor.name for tensor in graph.tensors if tensor.storage == "activation"
    }
    parents = {name: name for name in activation_names}

    def find(name: str) -> str:
        while parents[name] != name:
            parents[name] = parents[parents[name]]
            name = parents[name]
        return name

    def merge(input_name: str, output_name: str) -> None:
        input_root = find(input_name)
        output_root = find(output_name)
        if input_root != output_root:
            parents[output_root] = input_root

    rows: list[AliasPlanDecision] = []
    for op_index, op in enumerate(graph.ops):
        claimed_inputs: set[str] = set()
        claimed_outputs: set[str] = set()
        for output_name in op.outputs:
            if output_name not in activation_names:
                continue
            for input_name in op.inputs:
                if input_name not in activation_names:
                    continue
                decision = evaluate_output_alias(
                    graph, op_index, input_name, output_name
                )
                contract = kernel_alias_contract(op.kernel_id)
                applied = (
                    decision.allowed
                    and input_name not in claimed_inputs
                    and output_name not in claimed_outputs
                )
                reason = decision.reason
                if decision.allowed and not applied:
                    reason = (
                        f"{reason}; not applied because this operator already uses the "
                        "input or output in another physical alias"
                    )
                if applied:
                    merge(input_name, output_name)
                    claimed_inputs.add(input_name)
                    claimed_outputs.add(output_name)
                rows.append(
                    AliasPlanDecision(
                        op=op.name,
                        op_index=op_index,
                        input_tensor=input_name,
                        output_tensor=output_name,
                        kernel_id=op.kernel_id,
                        contract_known=contract.known,
                        policy=decision.policy.value,
                        allowed=decision.allowed,
                        applied=applied,
                        reason=reason,
                    )
                )
    roots = {name: find(name) for name in sorted(activation_names)}
    return tuple(rows), roots


def plan_memory(graph: DeployGraph, *, policy: str = "firmware_compatible") -> MemoryPlan:
    graph.validate()
    if policy != "firmware_compatible":
        raise ValueError("v1 supports only the firmware_compatible memory policy")
    lifetimes = _lifetimes(graph)
    alias_decisions, alias_roots = _alias_plan(graph)
    activation = [tensor for tensor in graph.tensors if tensor.storage == "activation"]
    banks = sorted({tensor.bank for tensor in activation})
    allocations: list[TensorAllocation] = []
    bank_bytes: dict[str, int] = {}
    for bank in banks:
        planned, used = _allocate_bank(
            [tensor for tensor in activation if tensor.bank == bank],
            lifetimes,
            alias_roots,
        )
        alignment = int(graph.bank_alignments.get(bank, 1))
        allocations.extend(planned)
        bank_bytes[bank] = _align(used, alignment)

    scratch_banks: dict[str, int] = {}
    for op in graph.ops:
        by_bank: dict[str, int] = {}
        for scratch in op.scratch:
            by_bank[scratch.bank] = by_bank.get(scratch.bank, 0) + _align(
                scratch.size_bytes, scratch.alignment
            )
        for bank, size in by_bank.items():
            scratch_banks[bank] = max(scratch_banks.get(bank, 0), size)
    kernel_reserved = sum(scratch_banks.values())
    persistent = sum(
        tensor.size_bytes for tensor in graph.tensors if tensor.storage == "persistent"
    )
    peak_live_bytes = -1
    peak_index = 0
    peak_names: tuple[str, ...] = ()
    for index in range(len(graph.ops)):
        live = sorted(
            name for name, lifetime in lifetimes.items() if lifetime[0] <= index <= lifetime[1]
        )
        live_roots = {alias_roots[name] for name in live}
        size = sum(
            max(
                tensor.size_bytes
                for tensor in activation
                if alias_roots[tensor.name] == root
            )
            for root in live_roots
        )
        if size > peak_live_bytes:
            peak_live_bytes, peak_index, peak_names = size, index, tuple(live)
    arena = sum(bank_bytes.values())
    return MemoryPlan(
        graph_hash=graph.graph_hash,
        policy=policy,
        bank_bytes=bank_bytes,
        activation_arena_bytes=arena,
        kernel_reserved_bytes=kernel_reserved,
        persistent_bytes=persistent,
        planned_neural_sram_bytes=arena + kernel_reserved + persistent,
        peak_live_bytes=max(peak_live_bytes, 0),
        peak_op=graph.ops[peak_index].name,
        peak_live_tensors=peak_names,
        allocations=tuple(sorted(allocations, key=lambda item: (item.bank, item.offset, item.tensor))),
        alias_decisions=alias_decisions,
        unsupported_reasons=tuple(graph.metadata.get("unsupported_reasons", ())),
    )


__all__ = ["AliasPlanDecision", "MemoryPlan", "TensorAllocation", "plan_memory"]
