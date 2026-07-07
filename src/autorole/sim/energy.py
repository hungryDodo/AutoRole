from __future__ import annotations

from typing import Dict, Iterable

import numpy as np

from .roles import Role, RoleBehavior


class EnergyModel:
    def __init__(self, cfg: Dict, role_behaviors: Dict[Role, RoleBehavior]):
        self.coeff = cfg["energy"]
        self.behaviors = role_behaviors

    def role_energy_uJ(self, role: Role) -> float:
        b = self.behaviors[role]
        c = self.coeff
        return (
            c["sleep_uJ_per_round"]
            + c["sample_uJ"] / max(b.sample_period, 1)
            + c["infer_uJ"] / max(b.infer_period, 1)
            + c["rx_uJ_per_ms"] * b.rx_window_ms
            + c["tx_uJ_per_byte"] * b.payload_bytes * b.tx_prob
        )

    def batch_energy_uJ(self, role_ids: np.ndarray) -> float:
        total = 0.0
        for rid in role_ids.reshape(-1):
            total += self.role_energy_uJ(Role(int(rid)))
        return float(total)

    def expected_energy_from_probs(self, role_probs) -> float:
        import torch
        energies = torch.tensor([self.role_energy_uJ(Role(i)) for i in range(len(Role))], dtype=role_probs.dtype, device=role_probs.device)
        return (role_probs * energies).sum()
