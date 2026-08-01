"""Code-owned kernel alias capabilities for deployment memory planning.

Alias safety is a property of an implemented kernel and verified liveness, not
architecture-search metadata.  In particular, operator ``attrs`` are never
consulted here: an unknown kernel or an unsupported alias pattern fails closed.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Iterable

from autorole.hardware.compute_graph import DeployGraph, TensorSpec


class AliasPolicy(str, Enum):
    """Supported input/output storage relationships for one kernel."""

    NEVER = "never"
    POINTWISE_LAST_USE = "pointwise_last_use"


@dataclass(frozen=True)
class KernelAliasContract:
    kernel_id: str
    policy: AliasPolicy
    known: bool = True


@dataclass(frozen=True)
class AliasDecision:
    allowed: bool
    kernel_id: str
    policy: AliasPolicy
    reason: str


def _contract(kernel_id: str, policy: AliasPolicy) -> KernelAliasContract:
    return KernelAliasContract(kernel_id=kernel_id, policy=policy)


# This immutable table is deliberately independent from NAS registries.  A new
# optimized kernel must add its capability here together with targeted tests.
_CONTRACTS = MappingProxyType(
    {
        "dense_q7": _contract("dense_q7", AliasPolicy.NEVER),
        "scalar_q7": _contract("scalar_q7", AliasPolicy.NEVER),
        "direct_smlad_q7": _contract("direct_smlad_q7", AliasPolicy.NEVER),
        "cmsis_nn_s8_tiled": _contract("cmsis_nn_s8_tiled", AliasPolicy.NEVER),
        "conv1d_q7": _contract("conv1d_q7", AliasPolicy.NEVER),
        "depthwise_conv1d_q7": _contract(
            "depthwise_conv1d_q7", AliasPolicy.NEVER
        ),
        "recurrent_q7": _contract("recurrent_q7", AliasPolicy.NEVER),
        "saturating_add_q7": _contract(
            "saturating_add_q7", AliasPolicy.POINTWISE_LAST_USE
        ),
    }
)


def kernel_alias_contract(kernel_id: str) -> KernelAliasContract:
    """Return a contract; unknown identifiers receive an immutable deny policy."""

    identifier = str(kernel_id)
    return _CONTRACTS.get(
        identifier,
        KernelAliasContract(identifier, AliasPolicy.NEVER, known=False),
    )


def known_kernel_alias_contracts() -> tuple[KernelAliasContract, ...]:
    """Expose a deterministic read-only snapshot for reports and tests."""

    return tuple(_CONTRACTS[name] for name in sorted(_CONTRACTS))


def _tensor(graph: DeployGraph, name: str) -> TensorSpec:
    matches = [tensor for tensor in graph.tensors if tensor.name == name]
    if len(matches) != 1:
        raise ValueError(f"alias analysis requires exactly one tensor named {name!r}")
    return matches[0]


def _deny(contract: KernelAliasContract, reason: str) -> AliasDecision:
    return AliasDecision(False, contract.kernel_id, contract.policy, reason)


def evaluate_output_alias(
    graph: DeployGraph,
    op_index: int,
    input_name: str,
    output_name: str,
    *,
    live_input_views: Iterable[str] = (),
) -> AliasDecision:
    """Evaluate one proposed physical input/output alias.

    The graph supplies shape, dtype, operator identity, and consumer order.  A
    caller that models sliced/view tensors separately must pass every view of
    ``input_name`` that is still live at this operator.  The current v1 graph IR
    has no implicit alias attribute, so NAS-provided operator attributes cannot
    grant capability.
    """

    graph.validate()
    if op_index < 0 or op_index >= len(graph.ops):
        raise IndexError(f"operator index {op_index} is outside the deployment graph")
    op = graph.ops[op_index]
    if input_name not in op.inputs:
        raise ValueError(f"operator {op.name} does not consume {input_name!r}")
    if output_name not in op.outputs:
        raise ValueError(f"operator {op.name} does not produce {output_name!r}")

    contract = kernel_alias_contract(op.kernel_id)
    if not contract.known:
        return _deny(contract, f"unknown kernel {op.kernel_id!r}; aliasing fails closed")
    if contract.policy is AliasPolicy.NEVER:
        return _deny(contract, f"kernel {op.kernel_id!r} forbids input-output alias")

    input_tensor = _tensor(graph, input_name)
    output_tensor = _tensor(graph, output_name)
    if input_name == output_name:
        return _deny(contract, "v1 alias analysis requires distinct SSA tensor values")
    if input_tensor.shape != output_tensor.shape:
        return _deny(contract, "input and output shape must match for pointwise alias")
    if input_tensor.dtype != output_tensor.dtype:
        return _deny(contract, "input and output dtype must match for pointwise alias")
    if input_tensor.storage != output_tensor.storage or input_tensor.bank != output_tensor.bank:
        return _deny(contract, "input and output storage bank must match for pointwise alias")

    views = tuple(sorted(set(str(name) for name in live_input_views)))
    if views:
        return _deny(contract, f"input has a live view: {', '.join(views)}")

    consumers = [
        index for index, candidate in enumerate(graph.ops) if input_name in candidate.inputs
    ]
    if not consumers or consumers[-1] != op_index:
        return _deny(contract, "operator is not the input tensor's last consumer")
    if input_name in graph.graph_outputs:
        return _deny(contract, "input tensor remains observable as a graph output")

    return AliasDecision(
        True,
        contract.kernel_id,
        contract.policy,
        "kernel permits pointwise alias and liveness constraints are satisfied",
    )


__all__ = [
    "AliasDecision",
    "AliasPolicy",
    "KernelAliasContract",
    "evaluate_output_alias",
    "kernel_alias_contract",
    "known_kernel_alias_contracts",
]
