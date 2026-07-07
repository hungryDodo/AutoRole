from __future__ import annotations

import numpy as np


def local_only_event_score(x: np.ndarray, channel: int = -1) -> np.ndarray:
    vals = x[..., channel]
    mu = vals.mean(axis=-1, keepdims=True)
    sig = vals.std(axis=-1, keepdims=True) + 1e-6
    return 1.0 / (1.0 + np.exp(-(vals - mu) / sig))


def average_consensus(values: np.ndarray, neighbors: np.ndarray, rounds: int = 2) -> np.ndarray:
    out = values.astype(np.float32).copy()
    for _ in range(rounds):
        nxt = out.copy()
        for i in range(neighbors.shape[0]):
            ids = [j for j in neighbors[i] if j >= 0]
            if ids:
                nxt[i] = 0.5 * out[i] + 0.5 * np.mean(out[ids], axis=0)
        out = nxt
    return out


def fixed_duty_cycle_roles(num_nodes: int, step: int, cycle: int = 5) -> np.ndarray:
    roles = np.ones(num_nodes, dtype=np.int64)  # SENTINEL
    roles[(np.arange(num_nodes) + step) % cycle == 0] = 3  # RELAY
    roles[(np.arange(num_nodes) + step + 2) % cycle == 0] = 4  # REPORTER
    return roles
