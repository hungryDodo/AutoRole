from __future__ import annotations

import numpy as np


def inject_gaussian_event(x: np.ndarray, positions: np.ndarray, center: np.ndarray, sigma: float, amplitude: float, channel: int = -1):
    """Inject event into [T,N,C] or [N,C] data and return labels."""
    if x.ndim == 2:
        d2 = np.sum((positions - center) ** 2, axis=1)
        field = amplitude * np.exp(-d2 / (2 * sigma * sigma))
        y = (field > 0.35 * amplitude).astype(np.float32)
        out = x.copy()
        out[:, channel] += field
        return out, y
    out = x.copy()
    labels = np.zeros(x.shape[:2], dtype=np.float32)
    for t in range(x.shape[0]):
        c = center[t] if center.ndim == 2 else center
        d2 = np.sum((positions - c) ** 2, axis=1)
        field = amplitude * np.exp(-d2 / (2 * sigma * sigma))
        out[t, :, channel] += field
        labels[t] = (field > 0.35 * amplitude).astype(np.float32)
    return out, labels
