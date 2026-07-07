from __future__ import annotations

import numpy as np

from autorole.data.types import SensorGraphData


def inject_event_on_background(
    data: SensorGraphData,
    sigma: float = 4.0,
    amplitude: float = 2.0,
    channel: int = -1,
    seed: int = 0,
) -> SensorGraphData:
    if data.coords is None:
        raise ValueError("event injection requires node coordinates")
    rng = np.random.default_rng(seed)
    x = data.x.copy()
    labels = np.zeros(data.x.shape[:2], dtype=np.float32)
    centers = np.zeros((data.x.shape[0], 2), dtype=np.float32)
    lo = data.coords.min(axis=0)
    hi = data.coords.max(axis=0)
    center = rng.uniform(lo, hi)
    for t in range(data.x.shape[0]):
        center = np.clip(center + rng.normal(0, sigma * 0.03, size=2), lo, hi)
        centers[t] = center
        d2 = np.sum((data.coords - center) ** 2, axis=1)
        field = amplitude * np.exp(-d2 / max(2 * sigma * sigma, 1e-6))
        x[t, :, channel] += field.astype(np.float32)
        labels[t] = (field > 0.35 * amplitude).astype(np.float32)
    out = SensorGraphData(
        x=x,
        mask=data.mask.copy(),
        timestamps=data.timestamps,
        node_ids=data.node_ids,
        channel_names=data.channel_names,
        coords=data.coords,
        edge_index=data.edge_index,
        edge_weight=data.edge_weight,
        labels={**data.labels, "event": labels, "event_center": centers},
        metadata={**data.metadata, "task": "event_on_real_background", "event_sigma": sigma, "event_amplitude": amplitude},
        split=data.split,
        normalization=data.normalization,
    )
    return out
