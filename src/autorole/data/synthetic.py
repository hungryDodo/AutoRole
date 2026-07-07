from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np


@dataclass
class SensorGraphBatch:
    x: np.ndarray          # [T, N, C]
    mask: np.ndarray       # [T, N, C]
    positions: np.ndarray  # [N, 2]
    event_region: np.ndarray  # [T, N]
    event_center: np.ndarray  # [T, 2]


def make_positions(num_nodes: int, area_m: Tuple[float, float], topology: str = "grid", rng=None) -> np.ndarray:
    rng = np.random.default_rng(rng)
    if topology == "grid":
        cols = int(np.ceil(np.sqrt(num_nodes)))
        rows = int(np.ceil(num_nodes / cols))
        xs = np.linspace(0.1, area_m[0] - 0.1, cols)
        ys = np.linspace(0.1, area_m[1] - 0.1, rows)
        pts = np.array([(x, y) for y in ys for x in xs], dtype=np.float32)[:num_nodes]
        return pts
    if topology == "random":
        return rng.uniform([0, 0], area_m, size=(num_nodes, 2)).astype(np.float32)
    raise ValueError(f"Unknown topology {topology}")


def generate_synthetic_batch(cfg: Dict, rng=None) -> SensorGraphBatch:
    rng = np.random.default_rng(rng)
    data_cfg = cfg["data"]
    synth = data_cfg["synthetic"]
    n = int(data_cfg["num_nodes"])
    t = int(data_cfg["num_steps"])
    c = int(len(data_cfg.get("channels", [0, 1, 2])))
    positions = make_positions(n, tuple(synth["area_m"]), synth.get("topology", "grid"), rng)

    # Smooth background with weak channel-specific drift.
    x = np.zeros((t, n, c), dtype=np.float32)
    x[0] = rng.normal(0.0, 0.1, size=(n, c))
    smooth = float(synth.get("temporal_smoothness", 0.92))
    noise = float(synth.get("background_noise", 0.03))
    for step in range(1, t):
        x[step] = smooth * x[step - 1] + rng.normal(0.0, noise, size=(n, c))

    centers = np.zeros((t, 2), dtype=np.float32)
    event_region = np.zeros((t, n), dtype=np.float32)
    center = rng.uniform([0.2, 0.2], np.array(synth["area_m"]) - 0.2)
    sigma = float(synth.get("event_sigma_m", 0.85))
    amp = float(synth.get("event_amplitude", 1.0))
    prob = float(synth.get("event_probability", 0.55))
    for step in range(t):
        center = center + rng.normal(0.0, 0.04, size=2)
        center = np.clip(center, [0.0, 0.0], synth["area_m"])
        centers[step] = center
        if rng.random() < prob:
            d2 = np.sum((positions - center) ** 2, axis=1)
            field = amp * np.exp(-d2 / (2 * sigma * sigma))
            x[step, :, 2 % c] += field
            event_region[step] = (field > 0.35 * amp).astype(np.float32)

    mask = np.ones_like(x, dtype=np.float32)
    return SensorGraphBatch(x=x, mask=mask, positions=positions, event_region=event_region, event_center=centers)
