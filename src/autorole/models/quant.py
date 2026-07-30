from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


Q7_FRACTION_BITS = 7
Q7_DENOMINATOR = 1 << Q7_FRACTION_BITS
Q7_SCALE = 1.0 / Q7_DENOMINATOR


def fake_quant_q7(x: torch.Tensor) -> torch.Tensor:
    """Firmware-exact Q0.7 fake quantization with a straight-through gradient.

    The forward pass uses half-away-from-zero rounding and the asymmetric signed
    int8 range [-128, 127]. Parameters remain floating point so optimizers and AMP
    can train through the quantizer.
    """

    scaled = x * Q7_DENOMINATOR
    rounded = torch.sign(scaled) * torch.floor(torch.abs(scaled) + 0.5)
    quantized = rounded.clamp(-128, 127) / Q7_DENOMINATOR
    return x + (quantized - x).detach()


def fake_trunc_q7(x: torch.Tensor) -> torch.Tensor:
    """Simulate the firmware's truncating integer mean with STE gradients."""

    quantized = torch.trunc(x * Q7_DENOMINATOR).clamp(-128, 127) / Q7_DENOMINATOR
    return x + (quantized - x).detach()


def q7_linear(x: torch.Tensor, layer: nn.Linear, *, relu: bool = False) -> torch.Tensor:
    """Linear layer whose forward numerics mirror ``dense_q7``."""

    output = F.linear(
        fake_quant_q7(x),
        fake_quant_q7(layer.weight),
        fake_quant_q7(layer.bias) if layer.bias is not None else None,
    )
    if relu:
        output = F.relu(output)
    return fake_quant_q7(output)


def firmware_mailbox_metadata(
    batch_size: int,
    num_nodes: int,
    max_neighbors: int,
    meta_dim: int,
    *,
    valid_slots: int | None = None,
    device=None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Create normalized metadata with the same constants as the firmware."""

    if meta_dim < 4:
        raise ValueError("firmware mailbox metadata requires at least four dimensions")
    valid_slots = max_neighbors if valid_slots is None else int(valid_slots)
    valid_slots = max(0, min(valid_slots, max_neighbors))
    metadata = torch.zeros(
        batch_size, num_nodes, max_neighbors, meta_dim, device=device, dtype=dtype
    )
    metadata[..., :valid_slots, 0] = 127.0 * Q7_SCALE
    metadata[..., 2] = 127.0 * Q7_SCALE
    for slot in range(max_neighbors):
        metadata[..., slot, 3] = ((slot + 1) * 127 // max_neighbors) * Q7_SCALE
    return metadata


def fake_quant_tensor(x: torch.Tensor, bits: int = 8) -> torch.Tensor:
    qmax = 2 ** (bits - 1) - 1
    scale = x.detach().abs().max().clamp_min(1e-8) / qmax
    return torch.clamp(torch.round(x / scale), -qmax - 1, qmax) * scale


def quantize_array_symmetric(arr: np.ndarray, bits: int = 8):
    qmax = 2 ** (bits - 1) - 1
    scale = float(np.max(np.abs(arr)) / max(qmax, 1)) if arr.size else 1.0
    if scale == 0:
        scale = 1.0
    q = np.clip(np.round(arr / scale), -qmax - 1, qmax).astype(np.int8)
    return q, scale


def round_half_away_from_zero(x: np.ndarray) -> np.ndarray:
    """Round deterministically without NumPy's ties-to-even behavior."""

    x = np.asarray(x, dtype=np.float64)
    return np.copysign(np.floor(np.abs(x) + 0.5), x)


def quantize_array_q7(arr: np.ndarray) -> tuple[np.ndarray, float]:
    """Quantize to the firmware's legacy Q0.7 contract.

    The scale is deliberately fixed rather than fitted per tensor. This makes the
    hand-written kernel's seven-bit requantization mathematically traceable. Values
    outside the representable interval are saturated.
    """

    scaled = round_half_away_from_zero(np.asarray(arr, dtype=np.float64) * Q7_DENOMINATOR)
    return np.clip(scaled, -128, 127).astype(np.int8), Q7_SCALE
