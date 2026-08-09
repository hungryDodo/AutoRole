"""Action-conditioned centralized Q credit for reconstruction gates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import torch
from torch import nn
from torch.distributions import Beta


@dataclass(frozen=True)
class ActionQState:
    """Training-only state; none of these global fields enter the actor API."""

    sensor: torch.Tensor
    sensor_mask: torch.Tensor
    actor_hidden: torch.Tensor
    mailbox_message: torch.Tensor
    mailbox_metadata: torch.Tensor
    global_features: torch.Tensor

    @property
    def batch_size(self) -> int:
        return int(self.sensor.shape[0])

    @property
    def node_count(self) -> int:
        return int(self.sensor.shape[1])

    def _global_by_node(self) -> torch.Tensor:
        if self.global_features.shape != (self.batch_size, self.node_count * 2):
            raise ValueError("action-Q global features must contain target and score per node")
        target, score = self.global_features.split(self.node_count, dim=-1)
        return torch.stack((target, score), dim=-1)

    def validate(self) -> None:
        if self.sensor.ndim != 3 or self.sensor_mask.shape != self.sensor.shape:
            raise ValueError("action-Q sensor and mask must have shape [batch,nodes,channels]")
        leading = (self.batch_size, self.node_count)
        if self.actor_hidden.ndim != 3 or self.actor_hidden.shape[:2] != leading:
            raise ValueError("action-Q hidden state has an incompatible node axis")
        if self.mailbox_message.ndim != 4 or self.mailbox_message.shape[:2] != leading:
            raise ValueError("action-Q mailbox message must include neighbor slots")
        if self.mailbox_metadata.ndim != 4 or self.mailbox_metadata.shape[:2] != leading:
            raise ValueError("action-Q mailbox metadata must include neighbor slots")
        if self.mailbox_message.shape[2] != self.mailbox_metadata.shape[2]:
            raise ValueError("action-Q mailbox message/metadata slot counts differ")
        tensors = (
            self.sensor,
            self.sensor_mask,
            self.actor_hidden,
            self.mailbox_message,
            self.mailbox_metadata,
            self.global_features,
        )
        if any(value.device != self.sensor.device for value in tensors):
            raise ValueError("action-Q state tensors must share one device")
        if any(value.dtype != self.sensor.dtype for value in tensors):
            raise ValueError("action-Q state tensors must share one dtype")
        self._global_by_node()

    def permute_nodes(self, order: torch.Tensor) -> "ActionQState":
        self.validate()
        if order.ndim != 1 or order.numel() != self.node_count:
            raise ValueError("node permutation has the wrong size")
        if order.dtype != torch.long or order.device != self.sensor.device:
            raise ValueError("node permutation must be a local int64 tensor")
        expected = torch.arange(self.node_count, device=order.device)
        if not torch.equal(torch.sort(order).values, expected):
            raise ValueError("node permutation contains duplicates or out-of-range indices")
        global_nodes = self._global_by_node()[:, order]
        global_features = torch.cat((global_nodes[..., 0], global_nodes[..., 1]), dim=-1)
        return ActionQState(
            sensor=self.sensor[:, order],
            sensor_mask=self.sensor_mask[:, order],
            actor_hidden=self.actor_hidden[:, order],
            mailbox_message=self.mailbox_message[:, order],
            mailbox_metadata=self.mailbox_metadata[:, order],
            global_features=global_features,
        )

    def repeat_candidates(self, count: int) -> "ActionQState":
        """Repeat each batch row contiguously for vectorized action replacements."""

        if count <= 0:
            raise ValueError("candidate repeat count must be positive")

        def repeat(value: torch.Tensor) -> torch.Tensor:
            shape = value.shape
            return (
                value[:, None]
                .expand(shape[0], count, *shape[1:])
                .reshape(shape[0] * count, *shape[1:])
            )

        return ActionQState(
            sensor=repeat(self.sensor),
            sensor_mask=repeat(self.sensor_mask),
            actor_hidden=repeat(self.actor_hidden),
            mailbox_message=repeat(self.mailbox_message),
            mailbox_metadata=repeat(self.mailbox_metadata),
            global_features=repeat(self.global_features),
        )


class _ActionQ(Protocol):
    def __call__(self, state: ActionQState, joint_actions: torch.Tensor) -> torch.Tensor: ...


class ActionConditionedQCritic(nn.Module):
    """Permutation-invariant team Q over global state and joint continuous gates."""

    def __init__(self, cfg: dict, *, hidden_dim: int = 64):
        super().__init__()
        if hidden_dim <= 0:
            raise ValueError("action-Q hidden dimension must be positive")
        model = cfg["model"]
        self.sensor_dim = int(model["sensor_dim"])
        self.actor_hidden_dim = int(model["hidden_dim"])
        self.message_dim = int(model["message_dim"])
        self.metadata_dim = int(model["meta_dim"])
        node_input = (
            2 * self.sensor_dim
            + self.actor_hidden_dim
            + self.message_dim
            + self.metadata_dim
            + 2
            + 5
        )
        self.node_encoder = nn.Sequential(
            nn.Linear(node_input, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.q_head = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 1, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, state: ActionQState, joint_actions: torch.Tensor) -> torch.Tensor:
        state.validate()
        dimensions = (
            (state.sensor.shape[-1], self.sensor_dim, "sensor"),
            (state.actor_hidden.shape[-1], self.actor_hidden_dim, "hidden"),
            (state.mailbox_message.shape[-1], self.message_dim, "message"),
            (state.mailbox_metadata.shape[-1], self.metadata_dim, "metadata"),
        )
        for actual, expected, name in dimensions:
            if actual != expected:
                raise ValueError(
                    f"action-Q {name} dimension differs: expected {expected}, got {actual}"
                )
        if joint_actions.shape != (state.batch_size, state.node_count, 5):
            raise ValueError("joint actions must have shape [batch,nodes,5]")
        observed = (state.sensor_mask > 0).to(state.sensor.dtype)
        mailbox_message = state.mailbox_message.mean(dim=-2)
        mailbox_metadata = state.mailbox_metadata.mean(dim=-2)
        node_inputs = torch.cat(
            (
                state.sensor * observed,
                observed,
                state.actor_hidden,
                mailbox_message,
                mailbox_metadata,
                state._global_by_node(),
                joint_actions,
            ),
            dim=-1,
        )
        encoded = self.node_encoder(node_inputs)
        mean = encoded.mean(dim=1)
        maximum = encoded.max(dim=1).values
        count = torch.full(
            (state.batch_size, 1),
            float(state.node_count),
            device=encoded.device,
            dtype=encoded.dtype,
        )
        return self.q_head(torch.cat((mean, maximum, torch.log1p(count)), dim=-1)).squeeze(-1)


def validate_action_q_math_contract(cfg: dict, *, quadrature_points: int) -> dict:
    """Run deterministic runtime checks recorded in every counterfactual experiment plan."""

    with torch.random.fork_rng():
        torch.manual_seed(41)
        model = cfg["model"]
        batch = 2
        nodes = int(cfg["data"]["num_nodes"])
        slots = int(cfg["hardware"]["max_mailbox_neighbors"])
        state = ActionQState(
            sensor=torch.randn(batch, nodes, int(model["sensor_dim"])),
            sensor_mask=torch.ones(batch, nodes, int(model["sensor_dim"])),
            actor_hidden=torch.randn(batch, nodes, int(model["hidden_dim"])),
            mailbox_message=torch.randn(batch, nodes, slots, int(model["message_dim"])),
            mailbox_metadata=torch.randn(batch, nodes, slots, int(model["meta_dim"])),
            global_features=torch.randn(batch, nodes * 2),
        )
        actions = torch.linspace(0.05, 0.95, batch * nodes * 5).reshape(batch, nodes, 5)
        critic = ActionConditionedQCritic(cfg, hidden_dim=16)
        order = torch.arange(nodes - 1, -1, -1)
        permutation_error = float(
            (critic(state, actions) - critic(state.permute_nodes(order), actions[:, order]))
            .abs()
            .max()
            .detach()
        )

        class SquaredActionQ(nn.Module):
            def forward(self, value: ActionQState, gates: torch.Tensor) -> torch.Tensor:
                del value
                return gates.square().sum(dim=(1, 2))

        alpha = torch.linspace(1.08, 8.92, actions.numel()).reshape_as(actions)
        beta = torch.flip(alpha, dims=(0, 1, 2))
        expected_second = alpha * (alpha + 1.0) / (
            (alpha + beta) * (alpha + beta + 1.0)
        )
        actual = counterfactual_gate_advantages(
            SquaredActionQ(),
            state,
            actions,
            Beta(alpha, beta),
            quadrature_points=quadrature_points,
        )
        quadrature_error = float(
            (actual - (actions.square() - expected_second)).abs().max()
        )
    return {
        "permutation_max_abs_error": permutation_error,
        "permutation_pass": permutation_error <= 1e-6,
        "quadrature_points": int(quadrature_points),
        "quadratic_beta_max_abs_error": quadrature_error,
        "quadrature_error_limit": 0.01,
        "quadrature_pass": quadrature_error <= 0.01 and bool(torch.isfinite(actual).all()),
    }


@torch.no_grad()
def counterfactual_gate_advantages(
    critic: _ActionQ,
    state: ActionQState,
    joint_actions: torch.Tensor,
    distribution: Beta,
    *,
    quadrature_points: int,
) -> torch.Tensor:
    """Compute Q(s,a)-E[Q(s,a_-ig,a'_ig)] for every node/gate coordinate."""

    state.validate()
    if quadrature_points < 2:
        raise ValueError("counterfactual quadrature requires at least two points")
    if joint_actions.shape != (state.batch_size, state.node_count, 5):
        raise ValueError("counterfactual actions must have shape [batch,nodes,5]")
    if distribution.batch_shape != joint_actions.shape:
        raise ValueError("counterfactual Beta distribution must match joint actions")
    nodes, gates = joint_actions.shape[1:]
    roots, base_weights = np.polynomial.legendre.leggauss(quadrature_points)
    points = torch.as_tensor(
        (roots + 1.0) * 0.5, device=joint_actions.device, dtype=joint_actions.dtype
    )
    legendre_weights = torch.as_tensor(
        base_weights * 0.5, device=joint_actions.device, dtype=joint_actions.dtype
    )
    candidates = nodes * gates * quadrature_points
    replaced = joint_actions[:, None].expand(-1, candidates, -1, -1).clone()
    node_index = torch.arange(nodes, device=joint_actions.device).repeat_interleave(
        gates * quadrature_points
    )
    gate_index = torch.arange(gates, device=joint_actions.device).repeat_interleave(
        quadrature_points
    ).repeat(nodes)
    point_index = torch.arange(quadrature_points, device=joint_actions.device).repeat(
        nodes * gates
    )
    replaced[:, torch.arange(candidates, device=joint_actions.device), node_index, gate_index] = (
        points[point_index]
    )
    candidate_q = critic(
        state.repeat_candidates(candidates),
        replaced.reshape(state.batch_size * candidates, nodes, gates),
    ).reshape(state.batch_size, nodes, gates, quadrature_points)
    log_density = distribution.log_prob(points.view(-1, 1, 1, 1)).permute(1, 2, 3, 0)
    weights = torch.exp(log_density) * legendre_weights.view(1, 1, 1, -1)
    normalizer = weights.sum(dim=-1, keepdim=True)
    if not torch.isfinite(weights).all() or torch.any(normalizer <= 0):
        raise RuntimeError("counterfactual quadrature produced invalid Beta weights")
    weights = weights / normalizer
    baseline = (candidate_q * weights).sum(dim=-1)
    factual = critic(state, joint_actions).view(state.batch_size, 1, 1)
    advantage = factual - baseline
    if not torch.isfinite(advantage).all():
        raise RuntimeError("counterfactual advantage is non-finite")
    return advantage


__all__ = [
    "ActionConditionedQCritic",
    "ActionQState",
    "counterfactual_gate_advantages",
    "validate_action_q_math_contract",
]
