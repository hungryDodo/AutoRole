"""Torch-free NumPy reference for the firmware's fixed Q0.7 encoding."""

from __future__ import annotations

import numpy as np


Q7_FRACTION_BITS = 7
Q7_DENOMINATOR = 1 << Q7_FRACTION_BITS
Q7_SCALE = 1.0 / Q7_DENOMINATOR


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
