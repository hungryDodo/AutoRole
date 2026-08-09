"""Realized action and event energy accounting for replay training."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from autorole.models.role_decoder import ACTION_NAMES
from autorole.train.energy_cost import EVENT_NAMES


class RealizedResourceCost:
    """Charge work that was executed, not merely requested gate values."""

    def __init__(
        self,
        coefficient: float,
        message_dim: int,
        weights: Sequence[float] = (1.0, 1.0, 1.0, 1.0, 0.5),
        *,
        event_weights: Sequence[float] = (0.0, 0.0, 0.0, 0.0, 0.0),
        normalization_reference_uj: float | None = None,
    ):
        if coefficient < 0:
            raise ValueError("resource cost coefficient must be non-negative")
        if message_dim <= 0 or len(weights) != len(ACTION_NAMES) or min(weights) < 0:
            raise ValueError("resource cost requires message_dim>0 and five non-negative weights")
        if len(event_weights) != len(EVENT_NAMES) or min(event_weights) < 0:
            raise ValueError("resource cost requires five non-negative event weights")
        self.coefficient = float(coefficient)
        self.message_dim = int(message_dim)
        self.weights = np.asarray(weights, dtype=np.float64)
        self.event_weights = np.asarray(event_weights, dtype=np.float64)
        if not np.isfinite(self.weights).all() or not np.isfinite(self.event_weights).all():
            raise ValueError("resource weights must be finite")
        if not float(self.weights.sum()):
            raise ValueError("at least one resource weight must be positive")
        reference = (
            float(self.weights.sum())
            if normalization_reference_uj is None
            else float(normalization_reference_uj)
        )
        if not np.isfinite(reference) or reference <= 0:
            raise ValueError("normalization reference must be finite and positive")
        self.normalization_reference_uj = reference

    def vector(self, action: dict) -> np.ndarray:
        active = np.asarray(action["role_active"], dtype=np.float64)
        if active.shape != (len(ACTION_NAMES),):
            raise ValueError("role_active must contain five realized scheduler values")
        vector = active.copy()
        hop_count = float(action.get("attempted_hops", 1.0))
        if hop_count < 0:
            raise ValueError("attempted_hops must be non-negative")
        vector[3] = (
            active[3]
            * float(action["payload_elements"])
            / self.message_dim
            * hop_count
        )
        return vector

    def event_vector(self, action: dict) -> np.ndarray:
        values = np.asarray(
            [
                action.get("received_messages", 0.0),
                action.get("received_payload_elements", 0.0),
                action.get("role_update_event", 0.0),
                action.get("role_switch_l1", 0.0),
                action.get("fault_recovery_event", 0.0),
            ],
            dtype=np.float64,
        )
        if values.shape != (len(EVENT_NAMES),) or not np.isfinite(values).all():
            raise ValueError("realized event values must be five finite scalars")
        if np.any(values < 0):
            raise ValueError("realized event values must be non-negative")
        return values

    def breakdown_uj(self, action: dict) -> dict:
        action_costs = self.vector(action) * self.weights
        event_costs = self.event_vector(action) * self.event_weights
        return {
            "action": {
                name: float(value) for name, value in zip(ACTION_NAMES, action_costs)
            },
            "event": {
                name: float(value) for name, value in zip(EVENT_NAMES, event_costs)
            },
            "total_uj": float(action_costs.sum() + event_costs.sum()),
        }

    def __call__(self, action: dict) -> float:
        return self.coefficient * self.utilization(action)

    def energy_uj(self, action: dict) -> float:
        return float(self.breakdown_uj(action)["total_uj"])

    def utilization(self, action: dict) -> float:
        return float(self.energy_uj(action) / self.normalization_reference_uj)


__all__ = ["RealizedResourceCost"]
