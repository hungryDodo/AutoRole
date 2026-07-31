from __future__ import annotations

from typing import Dict

import torch
import torch.nn.functional as F


def event_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    class_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    return F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        labels.long().reshape(-1),
        weight=class_weights,
    )


def distill_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor, temperature: float = 2.0) -> torch.Tensor:
    s = F.log_softmax(student_logits / temperature, dim=-1)
    t = F.softmax(teacher_logits / temperature, dim=-1)
    return F.kl_div(s, t, reduction="batchmean") * (temperature ** 2)


def role_budget_loss(role_probs: torch.Tensor, target_awake: float = 0.45) -> torch.Tensor:
    # SLEEP is index 0. Awake ratio should not collapse to 0 or 1.
    awake = 1.0 - role_probs[..., 0].mean()
    return (awake - target_awake) ** 2


def continuous_action_budget_loss(gates: torch.Tensor, target_active: float = 0.45) -> torch.Tensor:
    """Budget the realized continuous action interface rather than a legacy role softmax."""
    return (gates.mean() - target_active) ** 2


def communication_loss(role_probs: torch.Tensor, payload_bytes) -> torch.Tensor:
    payload = torch.tensor(payload_bytes, dtype=role_probs.dtype, device=role_probs.device)
    return (role_probs * payload).sum(dim=-1).mean()
