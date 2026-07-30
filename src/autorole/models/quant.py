from __future__ import annotations

import numpy as np
import torch


Q7_FRACTION_BITS = 7
Q7_DENOMINATOR = 1 << Q7_FRACTION_BITS
Q7_SCALE = 1.0 / Q7_DENOMINATOR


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
