"""Small static deployment graph IR for MCU memory planning."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from typing import Mapping


DTYPE_BYTES = {"int8": 1, "uint8": 1, "int32": 4}
SEMANTIC_METADATA_FIELDS = (
    "conditional_head_execution",
    "quantization_contract",
    "role_message_condition",
)


@dataclass(frozen=True)
class TensorSpec:
    name: str
    shape: tuple[int, ...]
    dtype: str = "int8"
    storage: str = "activation"
    alignment: int = 1
    bank: str = "activation"
    mutable: bool = False

    @property
    def size_bytes(self) -> int:
        elements = 1
        for extent in self.shape:
            elements *= int(extent)
        return elements * DTYPE_BYTES[self.dtype]


@dataclass(frozen=True)
class ScratchSpec:
    name: str
    size_bytes: int
    alignment: int = 4
    bank: str = "kernel_static"


@dataclass(frozen=True)
class OpSpec:
    name: str
    kind: str
    inputs: tuple[str, ...] = ()
    outputs: tuple[str, ...] = ()
    kernel_id: str = "none"
    scratch: tuple[ScratchSpec, ...] = ()
    predicate: str = "always"
    attrs: Mapping[str, int | str | bool] = field(default_factory=dict)


@dataclass(frozen=True)
class DeployGraph:
    tensors: tuple[TensorSpec, ...]
    ops: tuple[OpSpec, ...]
    graph_inputs: tuple[str, ...] = ()
    graph_outputs: tuple[str, ...] = ()
    bank_alignments: Mapping[str, int] = field(default_factory=dict)
    metadata: Mapping[str, object] = field(default_factory=dict)

    def validate(self) -> None:
        if not self.ops:
            raise ValueError("deploy graph must contain at least one operator")
        names = [tensor.name for tensor in self.tensors]
        if len(names) != len(set(names)):
            raise ValueError("deploy graph tensor names must be unique")
        if len(self.graph_inputs) != len(set(self.graph_inputs)):
            raise ValueError("deploy graph inputs must be unique")
        if len(self.graph_outputs) != len(set(self.graph_outputs)):
            raise ValueError("deploy graph outputs must be unique")
        known_inputs = set(names) | set(self.graph_inputs)
        producers: dict[str, int] = {name: 0 for name in names}
        by_name = {tensor.name: tensor for tensor in self.tensors}
        for tensor in self.tensors:
            if tensor.dtype not in DTYPE_BYTES:
                raise ValueError(f"unsupported tensor dtype: {tensor.dtype}")
            if not tensor.shape or min(tensor.shape) <= 0:
                raise ValueError(f"tensor {tensor.name} has an unresolved shape")
            if tensor.alignment <= 0 or tensor.alignment & (tensor.alignment - 1):
                raise ValueError(f"tensor {tensor.name} alignment must be a power of two")
        for op in self.ops:
            for name in op.inputs:
                if name not in known_inputs:
                    raise ValueError(f"operator {op.name} consumes unknown tensor {name}")
            for name in op.outputs:
                if name not in by_name:
                    raise ValueError(
                        f"operator {op.name} produces undeclared tensor {name}"
                    )
                producers[name] += 1
            for scratch in op.scratch:
                if (
                    scratch.size_bytes < 0
                    or scratch.alignment <= 0
                    or scratch.alignment & (scratch.alignment - 1)
                ):
                    raise ValueError(f"operator {op.name} has invalid scratch")
        for tensor in self.tensors:
            count = producers[tensor.name]
            if tensor.storage == "activation" and count == 0:
                raise ValueError(f"activation tensor {tensor.name} has no producer")
            if count > 1 and not tensor.mutable:
                raise ValueError(f"tensor {tensor.name} has multiple producers but is not mutable")
        for name in self.graph_outputs:
            if name in self.graph_inputs:
                continue
            if name not in by_name:
                raise ValueError(f"graph output {name} has no declared tensor")
            if producers[name] == 0:
                raise ValueError(f"graph output {name} has no producer")
        for bank, alignment in self.bank_alignments.items():
            if alignment <= 0 or alignment & (alignment - 1):
                raise ValueError(f"bank {bank} alignment must be a power of two")

    def as_dict(self) -> dict:
        return {
            "tensors": [asdict(tensor) for tensor in self.tensors],
            "ops": [asdict(op) for op in self.ops],
            "graph_inputs": list(self.graph_inputs),
            "graph_outputs": list(self.graph_outputs),
            "bank_alignments": dict(self.bank_alignments),
            "metadata": dict(self.metadata),
        }

    def semantic_dict(self) -> dict:
        """Return only graph fields that can change execution or allocation."""

        payload = self.as_dict()
        payload["metadata"] = {
            name: self.metadata[name]
            for name in SEMANTIC_METADATA_FIELDS
            if name in self.metadata
        }
        return payload

    @property
    def graph_hash(self) -> str:
        payload = json.dumps(
            self.semantic_dict(), sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


__all__ = [
    "DTYPE_BYTES",
    "DeployGraph",
    "OpSpec",
    "SEMANTIC_METADATA_FIELDS",
    "ScratchSpec",
    "TensorSpec",
]
