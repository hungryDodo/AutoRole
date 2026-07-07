from __future__ import annotations

import numpy as np
import torch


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
