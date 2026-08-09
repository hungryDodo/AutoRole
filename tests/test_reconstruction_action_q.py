from __future__ import annotations

import torch
from torch import nn
from torch.distributions import Beta
import pytest

from autorole.train.reconstruction_action_q import (
    ActionConditionedQCritic,
    ActionQState,
    counterfactual_gate_advantages,
    validate_action_q_math_contract,
)
from test_reconstruction_policy import _cfg


def _state(cfg: dict, batch: int = 2) -> ActionQState:
    nodes = int(cfg["data"]["num_nodes"])
    return ActionQState(
        sensor=torch.randn(batch, nodes, 1),
        sensor_mask=torch.ones(batch, nodes, 1),
        actor_hidden=torch.randn(batch, nodes, int(cfg["model"]["hidden_dim"])),
        mailbox_message=torch.randn(batch, nodes, 2, int(cfg["model"]["message_dim"])),
        mailbox_metadata=torch.randn(batch, nodes, 2, int(cfg["model"]["meta_dim"])),
        global_features=torch.randn(batch, nodes * 2),
    )


def test_action_q_is_invariant_to_consistent_node_permutation() -> None:
    cfg = _cfg()
    critic = ActionConditionedQCritic(cfg, hidden_dim=32)
    state = _state(cfg)
    actions = torch.rand(2, cfg["data"]["num_nodes"], 5)
    order = torch.tensor([2, 0, 1])

    expected = critic(state, actions)
    permuted = state.permute_nodes(order)
    actual = critic(permuted, actions[:, order])

    torch.testing.assert_close(actual, expected)


class _SumActionQ(nn.Module):
    def forward(self, state: ActionQState, joint_actions: torch.Tensor) -> torch.Tensor:
        del state
        return joint_actions.sum(dim=(1, 2))


def test_counterfactual_gate_advantage_matches_beta_mean_golden() -> None:
    cfg = _cfg()
    state = _state(cfg, batch=1)
    actions = torch.full((1, cfg["data"]["num_nodes"], 5), 0.7)
    alpha = torch.full_like(actions, 2.0)
    beta = torch.full_like(actions, 3.0)

    advantage = counterfactual_gate_advantages(
        _SumActionQ(),
        state,
        actions,
        Beta(alpha, beta),
        quadrature_points=16,
    )

    torch.testing.assert_close(advantage, actions - 0.4, atol=2e-5, rtol=0.0)


class _SquaredActionQ(nn.Module):
    def forward(self, state: ActionQState, joint_actions: torch.Tensor) -> torch.Tensor:
        del state
        return joint_actions.square().sum(dim=(1, 2))


class _ConstantActionQ(nn.Module):
    def forward(self, state: ActionQState, joint_actions: torch.Tensor) -> torch.Tensor:
        del joint_actions
        return torch.ones(state.batch_size)


def test_counterfactual_quadrature_handles_heterogeneous_beta_and_constant_q() -> None:
    cfg = _cfg()
    state = _state(cfg, batch=2)
    actions = torch.linspace(0.05, 0.95, 30).reshape(2, 3, 5)
    alpha = torch.linspace(1.08, 8.92, 30).reshape_as(actions)
    beta = torch.flip(alpha, dims=(0, 1, 2))
    distribution = Beta(alpha, beta)
    expected_second = alpha * (alpha + 1.0) / (
        (alpha + beta) * (alpha + beta + 1.0)
    )

    squared = counterfactual_gate_advantages(
        _SquaredActionQ(), state, actions, distribution, quadrature_points=16
    )
    constant = counterfactual_gate_advantages(
        _ConstantActionQ(), state, actions, distribution, quadrature_points=5
    )

    torch.testing.assert_close(squared, actions.square() - expected_second, atol=2e-3, rtol=0.0)
    torch.testing.assert_close(constant, torch.zeros_like(actions), atol=1e-6, rtol=0.0)
    assert torch.isfinite(squared).all()


def test_action_q_state_rejects_duplicate_permutation_and_slot_mismatch() -> None:
    cfg = _cfg()
    state = _state(cfg)
    with pytest.raises(ValueError, match="permutation"):
        state.permute_nodes(torch.tensor([0, 0, 2]))

    invalid = ActionQState(
        sensor=state.sensor,
        sensor_mask=state.sensor_mask,
        actor_hidden=state.actor_hidden,
        mailbox_message=state.mailbox_message,
        mailbox_metadata=state.mailbox_metadata[:, :, :1],
        global_features=state.global_features,
    )
    with pytest.raises(ValueError, match="slot"):
        invalid.validate()


def test_action_q_runtime_math_contract_covers_deployed_quadrature_budget() -> None:
    checks = validate_action_q_math_contract(_cfg(), quadrature_points=5)

    assert checks["permutation_pass"] is True
    assert checks["quadrature_pass"] is True
    assert checks["quadratic_beta_max_abs_error"] <= checks["quadrature_error_limit"]
