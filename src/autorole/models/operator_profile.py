"""Exact block accounting and host-only latency probes for architecture screening."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import statistics
import time

import numpy as np
import torch

from autorole.models.registry import BlockSpec, DEFAULT_BLOCKS, parameter_count


@dataclass(frozen=True)
class OperatorCase:
    name: str
    spec: BlockSpec
    batch_size: int = 32
    sequence_length: int = 16


def operator_macs(case: OperatorCase) -> int:
    """Return exact multiply-accumulates per sample for the registered block."""

    spec = case.spec
    residual_macs = (
        spec.input_dim * spec.output_dim
        if spec.residual and spec.input_dim != spec.output_dim
        else 0
    )
    if spec.kind == "linear":
        return spec.input_dim * spec.output_dim + residual_macs
    if spec.kind == "mlp":
        depth = max(int(spec.depth), 1)
        if depth == 1:
            return spec.input_dim * spec.output_dim + residual_macs
        hidden = int(spec.hidden_dim or max(spec.input_dim, spec.output_dim))
        return residual_macs + (
            spec.input_dim * hidden
            + max(depth - 2, 0) * hidden * hidden
            + hidden * spec.output_dim
        )
    if spec.kind == "conv1d":
        return case.sequence_length * spec.input_dim * spec.output_dim * spec.kernel_size
    if spec.kind == "depthwise_conv1d":
        return case.sequence_length * (
            spec.input_dim * spec.kernel_size + spec.input_dim * spec.output_dim
        )
    if spec.kind == "recurrent":
        # GRUCell has reset/update/new gates for input and recurrent matrices.
        return 3 * (
            spec.input_dim * spec.output_dim + spec.output_dim * spec.output_dim
        )
    if spec.kind == "multi_head":
        return spec.heads * spec.input_dim * spec.output_dim
    raise ValueError(f"MAC accounting is not defined for block {spec.kind!r}")


def int8_live_bytes(case: OperatorCase) -> int:
    """Bound one block's live int8 input/output/intermediate tensors with reuse."""

    spec = case.spec
    if spec.kind == "depthwise_conv1d":
        input_bytes = spec.input_dim * case.sequence_length
        intermediate_bytes = input_bytes
        output_bytes = spec.output_dim * case.sequence_length
        # The depthwise result feeds the pointwise projection.  The input is
        # live with that intermediate first, then the intermediate is live with
        # the output.  Reusing the retired input buffer gives this exact peak.
        return int(intermediate_bytes + max(input_bytes, output_bytes))
    if spec.kind == "conv1d":
        input_bytes = spec.input_dim * case.sequence_length
        output_bytes = spec.output_dim * case.sequence_length
    else:
        input_bytes = spec.input_dim
        output_bytes = spec.output_dim * (spec.heads if spec.kind == "multi_head" else 1)
    intermediate = 0
    if spec.kind == "mlp" and spec.depth > 1:
        intermediate = int(spec.hidden_dim or max(spec.input_dim, spec.output_dim))
    if spec.kind == "recurrent":
        intermediate = spec.output_dim
    if spec.residual:
        intermediate = max(intermediate, spec.output_dim)
    return int(input_bytes + output_bytes + intermediate)


def default_operator_cases(
    widths: tuple[int, ...] = (16, 32, 64),
    *,
    batch_size: int = 32,
    sequence_length: int = 16,
) -> tuple[OperatorCase, ...]:
    cases = []
    for width in widths:
        common = {"batch_size": batch_size, "sequence_length": sequence_length}
        cases.extend(
            [
                OperatorCase(
                    f"linear_w{width}", BlockSpec("linear", width, width), **common
                ),
                OperatorCase(
                    f"mlp_w{width}_d2",
                    BlockSpec("mlp", width, width, hidden_dim=width, depth=2),
                    **common,
                ),
                OperatorCase(
                    f"mlp_w{width}_d4",
                    BlockSpec("mlp", width, width, hidden_dim=width, depth=4),
                    **common,
                ),
                OperatorCase(
                    f"residual_mlp_w{width}_d2",
                    BlockSpec(
                        "mlp", width, width, hidden_dim=width, depth=2, residual=True
                    ),
                    **common,
                ),
                OperatorCase(
                    f"conv1d_w{width}_k3",
                    BlockSpec("conv1d", width, width, kernel_size=3),
                    **common,
                ),
                OperatorCase(
                    f"dwconv1d_w{width}_k3",
                    BlockSpec("depthwise_conv1d", width, width, kernel_size=3),
                    **common,
                ),
                OperatorCase(
                    f"gru_w{width}", BlockSpec("recurrent", width, width), **common
                ),
                OperatorCase(
                    f"heads2_w{width}",
                    BlockSpec("multi_head", width, max(1, width // 2), heads=2),
                    **common,
                ),
            ]
        )
    return tuple(cases)


def _inputs(case: OperatorCase, device: torch.device) -> tuple[torch.Tensor, ...]:
    generator = torch.Generator().manual_seed(23)
    spec = case.spec
    if spec.kind in {"conv1d", "depthwise_conv1d"}:
        x = torch.randn(
            case.batch_size,
            spec.input_dim,
            case.sequence_length,
            generator=generator,
        )
        return (x.to(device),)
    x = torch.randn(case.batch_size, spec.input_dim, generator=generator).to(device)
    if spec.kind == "recurrent":
        state = torch.randn(case.batch_size, spec.output_dim, generator=generator).to(device)
        return x, state
    return (x,)


def profile_operator(
    case: OperatorCase,
    *,
    device: str = "cpu",
    warmup: int = 10,
    repeats: int = 50,
) -> dict[str, object]:
    """Time a registered block; latency is a host screening metric, never MCU evidence."""

    if warmup < 0 or repeats <= 0:
        raise ValueError("warmup must be non-negative and repeats must be positive")
    torch_device = torch.device(device)
    if torch_device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA operator profiling requested but CUDA is unavailable")
    torch.manual_seed(23)
    block = DEFAULT_BLOCKS.build(case.spec).eval().to(torch_device)
    inputs = _inputs(case, torch_device)
    with torch.inference_mode():
        for _ in range(warmup):
            output = block(*inputs)
        if torch_device.type == "cuda":
            torch.cuda.synchronize(torch_device)
        elapsed_us = []
        for _ in range(repeats):
            start = time.perf_counter_ns()
            output = block(*inputs)
            if torch_device.type == "cuda":
                torch.cuda.synchronize(torch_device)
            elapsed_us.append((time.perf_counter_ns() - start) / 1_000.0)
    params = parameter_count(block)
    macs = operator_macs(case)
    live_bytes = int8_live_bytes(case)
    return {
        "name": case.name,
        "spec": asdict(case.spec),
        "batch_size": case.batch_size,
        "sequence_length": case.sequence_length,
        "device": str(torch_device),
        "parameters": params,
        "projected_int8_weight_bytes": params,
        "macs_per_sample": macs,
        "int8_live_bytes_estimate": live_bytes,
        "macs_per_weight_byte": float(macs / max(params, 1)),
        "macs_per_live_byte": float(macs / max(live_bytes, 1)),
        "median_batch_us": float(statistics.median(elapsed_us)),
        "p95_batch_us": float(np.quantile(elapsed_us, 0.95)),
        "amortized_us_per_sample": float(statistics.median(elapsed_us) / case.batch_size),
        "output_shape": list(output.shape),
        "output_checksum": float(output.float().sum().cpu()),
        "claim_scope": "host_fp32_operator_screen_not_int8_or_nrf52840_latency_or_task_quality",
    }


__all__ = [
    "OperatorCase",
    "default_operator_cases",
    "int8_live_bytes",
    "operator_macs",
    "profile_operator",
]
