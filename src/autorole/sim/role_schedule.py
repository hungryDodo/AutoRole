"""Deterministic duty-cycle execution for continuous role action gates."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


ACTION_NAMES = ("sensing", "communication", "compute", "message", "task")


@dataclass(frozen=True)
class RoleExecution:
    gates: np.ndarray
    active: np.ndarray

    def gate(self, name: str) -> np.ndarray:
        return self.gates[:, ACTION_NAMES.index(name)]

    def is_active(self, name: str) -> np.ndarray:
        return self.active[:, ACTION_NAMES.index(name)]


class DutyCycleScheduler:
    """Convert gates in [0, 1] into reproducible per-step execution decisions.

    Each gate accumulates credit. A gate of 1 runs every step, 0 never runs, and 0.5 runs
    every second step without introducing another random-number stream.
    """

    def __init__(self, node_count: int):
        if node_count <= 0:
            raise ValueError("node_count must be positive")
        self._credit = np.zeros((int(node_count), len(ACTION_NAMES)), dtype=np.float64)

    def reset(self) -> None:
        self._credit.fill(0.0)

    def step(self, gates: np.ndarray) -> RoleExecution:
        values = np.asarray(gates, dtype=np.float64)
        if values.shape != self._credit.shape:
            raise ValueError(f"role_action must have shape {self._credit.shape}")
        if not np.isfinite(values).all() or np.any(values < 0.0) or np.any(values > 1.0):
            raise ValueError("role_action gates must be finite and in [0, 1]")
        self._credit += values
        active = self._credit >= (1.0 - 1e-12)
        self._credit -= active.astype(np.float64)
        return RoleExecution(values.astype(np.float32), active)


__all__ = ["ACTION_NAMES", "DutyCycleScheduler", "RoleExecution"]
