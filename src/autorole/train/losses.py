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


def conditional_expected_task_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    task_gate: torch.Tensor,
    *,
    mode: str,
    abstain_penalty: float,
    target_mask: torch.Tensor | None = None,
    class_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Differentiable expected loss for a deployment duty-cycle task head.

    Heads remain dense during training so their weights receive gradients. The
    continuous gate receives quality credit through the expected active loss
    versus an explicit abstention penalty; deployment later realizes the same
    gate as deterministic Q8 credit.
    """

    if abstain_penalty < 0:
        raise ValueError("task abstention penalty must be non-negative")
    gate = task_gate.clamp(0.0, 1.0)
    if mode == "classification":
        losses = F.cross_entropy(
            prediction.reshape(-1, prediction.shape[-1]),
            target.long().reshape(-1),
            weight=class_weights,
            reduction="none",
        ).reshape(target.shape)
        if gate.shape != target.shape:
            raise ValueError("classification task gate must match target shape")
        normalizer = (
            torch.ones_like(losses)
            if class_weights is None
            else class_weights[target.long()]
        )
        return (
            gate * losses + (1.0 - gate) * float(abstain_penalty) * normalizer
        ).sum() / normalizer.sum().clamp_min(1.0)
    if mode != "regression" or target_mask is None:
        raise ValueError("regression conditional loss requires a target mask")
    if gate.shape != target.shape[:-1]:
        raise ValueError("regression task gate must match target node axes")
    gate = gate.unsqueeze(-1)
    squared = (prediction - target).square()
    penalty = float(abstain_penalty) ** 2
    return (
        (gate * squared + (1.0 - gate) * penalty) * target_mask
    ).sum() / target_mask.sum().clamp_min(1.0)


def communication_loss(role_probs: torch.Tensor, payload_bytes) -> torch.Tensor:
    payload = torch.tensor(payload_bytes, dtype=role_probs.dtype, device=role_probs.device)
    return (role_probs * payload).sum(dim=-1).mean()
