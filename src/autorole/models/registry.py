from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable

import torch
from torch import nn


@dataclass(frozen=True)
class BlockSpec:
    kind: str
    input_dim: int
    output_dim: int
    hidden_dim: int | None = None
    depth: int = 1
    kernel_size: int = 3
    heads: int = 1
    residual: bool = False


@dataclass(frozen=True)
class ArchitectureSpec:
    blocks: tuple[BlockSpec, ...]
    buffer_reuse: bool = True
    execution: str = "layerwise"
    communication_rounds: int = 1
    metadata: Dict[str, object] = field(default_factory=dict)


class ResidualBlock(nn.Module):
    def __init__(self, block: nn.Module, input_dim: int, output_dim: int):
        super().__init__()
        self.block = block
        self.projection = nn.Identity() if input_dim == output_dim else nn.Linear(input_dim, output_dim)

    def forward(self, x):
        return self.block(x) + self.projection(x)


class DepthwiseSeparableConv1d(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, kernel_size: int):
        super().__init__()
        padding = kernel_size // 2
        self.net = nn.Sequential(
            nn.Conv1d(input_dim, input_dim, kernel_size, padding=padding, groups=input_dim),
            nn.ReLU(),
            nn.Conv1d(input_dim, output_dim, 1),
        )

    def forward(self, x):
        return self.net(x)


class RecurrentStateUpdate(nn.Module):
    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.cell = nn.GRUCell(input_dim, output_dim)

    def forward(self, x, state):
        return self.cell(x, state)


class AggregationBlock(nn.Module):
    def __init__(self, mode: str = "mean_max"):
        super().__init__()
        if mode not in {"mean", "max", "mean_max"}:
            raise ValueError(f"unknown aggregation mode: {mode}")
        self.mode = mode

    def forward(self, messages: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        valid = valid.to(messages.dtype)
        if valid.shape[-1] != 1:
            valid = valid.unsqueeze(-1)
        count = valid.sum(dim=-2).clamp_min(1.0)
        has_message = valid.sum(dim=-2) > 0
        mean = (messages * valid).sum(dim=-2) / count
        masked = messages.masked_fill(valid <= 0, torch.finfo(messages.dtype).min)
        maximum = masked.max(dim=-2).values
        maximum = torch.where(has_message, maximum, torch.zeros_like(maximum))
        if self.mode == "mean":
            return mean
        if self.mode == "max":
            return maximum
        return torch.cat([mean, maximum], dim=-1)


class MultiHeadBlock(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, heads: int):
        super().__init__()
        if heads <= 0:
            raise ValueError("heads must be positive")
        self.heads = nn.ModuleList(nn.Linear(input_dim, output_dim) for _ in range(heads))

    def forward(self, x):
        return torch.stack([head(x) for head in self.heads], dim=-2)


Builder = Callable[[BlockSpec], nn.Module]


class BlockRegistry:
    def __init__(self):
        self._builders: dict[str, Builder] = {}

    def register(self, name: str, builder: Builder) -> None:
        if name in self._builders:
            raise ValueError(f"block already registered: {name}")
        self._builders[name] = builder

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._builders))

    def build(self, spec: BlockSpec) -> nn.Module:
        if spec.kind not in self._builders:
            raise KeyError(f"unknown block {spec.kind!r}; available={self.names()}")
        block = self._builders[spec.kind](spec)
        if spec.residual:
            if spec.kind in {"conv1d", "depthwise_conv1d", "aggregation", "recurrent"}:
                raise ValueError(f"generic residual wrapper is not valid for {spec.kind}")
            block = ResidualBlock(block, spec.input_dim, spec.output_dim)
        return block


def _linear(spec: BlockSpec) -> nn.Module:
    return nn.Linear(spec.input_dim, spec.output_dim)


def _mlp(spec: BlockSpec) -> nn.Module:
    hidden = int(spec.hidden_dim or max(spec.input_dim, spec.output_dim))
    depth = max(int(spec.depth), 1)
    layers: list[nn.Module] = []
    current = spec.input_dim
    for _ in range(depth - 1):
        layers.extend([nn.Linear(current, hidden), nn.ReLU()])
        current = hidden
    layers.append(nn.Linear(current, spec.output_dim))
    return nn.Sequential(*layers)


def _conv1d(spec: BlockSpec) -> nn.Module:
    return nn.Conv1d(
        spec.input_dim,
        spec.output_dim,
        spec.kernel_size,
        padding=spec.kernel_size // 2,
    )


def _depthwise(spec: BlockSpec) -> nn.Module:
    return DepthwiseSeparableConv1d(spec.input_dim, spec.output_dim, spec.kernel_size)


def _recurrent(spec: BlockSpec) -> nn.Module:
    return RecurrentStateUpdate(spec.input_dim, spec.output_dim)


def _aggregation(spec: BlockSpec) -> nn.Module:
    del spec
    return AggregationBlock("mean_max")


def _multi_head(spec: BlockSpec) -> nn.Module:
    return MultiHeadBlock(spec.input_dim, spec.output_dim, spec.heads)


DEFAULT_BLOCKS = BlockRegistry()
DEFAULT_BLOCKS.register("linear", _linear)
DEFAULT_BLOCKS.register("mlp", _mlp)
DEFAULT_BLOCKS.register("conv1d", _conv1d)
DEFAULT_BLOCKS.register("depthwise_conv1d", _depthwise)
DEFAULT_BLOCKS.register("recurrent", _recurrent)
DEFAULT_BLOCKS.register("aggregation", _aggregation)
DEFAULT_BLOCKS.register("multi_head", _multi_head)


def parameter_count(modules: nn.Module | Iterable[nn.Module]) -> int:
    if isinstance(modules, nn.Module):
        parameters = modules.parameters()
    else:
        parameters = (parameter for module in modules for parameter in module.parameters())
    return sum(parameter.numel() for parameter in parameters)


__all__ = [
    "AggregationBlock",
    "ArchitectureSpec",
    "BlockRegistry",
    "BlockSpec",
    "DEFAULT_BLOCKS",
    "DepthwiseSeparableConv1d",
    "MultiHeadBlock",
    "RecurrentStateUpdate",
    "parameter_count",
]
