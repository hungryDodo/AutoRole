"""Runtime parity gate for the reconstruction soft-transition experiment."""

from __future__ import annotations

from copy import deepcopy

import torch

from autorole.data.types import SensorGraphData
from autorole.train.reconstruction_counterfactual import CounterfactualCTDEConfig
from autorole.train.reconstruction_ctde import _cost_model, _environment
from autorole.train.reconstruction_policy import ReconstructionRolePolicy
from autorole.train.reconstruction_soft_ranking import (
    SoftRankingConfig,
    _differentiable_policy_step,
)
from autorole.train.replay_evaluation import environment_actions, observations_to_tensors
from autorole.train.soft_role_transition import TensorizedRoleTransition


@torch.no_grad()
def validate_runtime_forward_parity(
    policy: ReconstructionRolePolicy,
    data: SensorGraphData,
    cfg: dict,
    algorithm: CounterfactualCTDEConfig,
    ranking: SoftRankingConfig,
    *,
    steps: int,
    device: str,
) -> dict:
    """Fail closed unless the target-config tensor transition matches the exact environment."""

    if steps <= 0 or steps > ranking.horizon:
        raise ValueError("soft-ranking parity steps must be within the frozen horizon")
    torch_device = torch.device(device)
    env = _environment(
        data,
        cfg,
        algorithm,
        split="val",
        episode_steps=steps,
        cost_model=_cost_model(cfg, algorithm),
    )
    observations, _ = env.reset(
        seed=ranking.episode_seed_offset + algorithm.selection_seed
    )
    assert env.batch is not None and env.communication_topology is not None
    exact_policy = deepcopy(policy).to(torch_device)
    soft_policy = deepcopy(policy).to(torch_device)
    exact_policy.reset()
    soft_policy.reset()
    nodes = len(env.possible_agents)
    exact_hidden = torch.zeros(
        1, nodes, int(cfg["model"]["hidden_dim"]), device=torch_device
    )
    soft_hidden = exact_hidden.clone()
    transition = TensorizedRoleTransition(
        env.communication_topology.neighbors,
        message_dim=int(cfg["model"]["message_dim"]),
        mailbox_slots=int(cfg["hardware"]["max_mailbox_neighbors"]),
        temperature=ranking.temperature,
    )

    def require_equal(left: torch.Tensor, right: torch.Tensor, field: str) -> None:
        if not torch.equal(left.detach().cpu(), right.detach().cpu()):
            raise RuntimeError(f"soft-ranking runtime parity failed: {field}")

    for step in range(steps):
        batch = observations_to_tensors(
            [observations], env.possible_agents, cfg, torch_device
        )
        sensor, sensor_mask, mailbox, metadata = transition.observations(
            torch.as_tensor(env.batch.x[step], dtype=torch.float32, device=torch_device),
            torch.as_tensor(env.batch.mask[step], dtype=torch.float32, device=torch_device),
            meta_dim=int(cfg["model"]["meta_dim"]),
        )
        for field, left, right in (
            ("sensor", sensor.unsqueeze(0), batch.sensor),
            ("sensor_mask", sensor_mask.unsqueeze(0), batch.sensor_mask),
            ("mailbox_message", mailbox.unsqueeze(0), batch.mailbox_message),
            ("mailbox_metadata", metadata.unsqueeze(0), batch.mailbox_metadata),
        ):
            require_equal(left, right, field)
        exact = exact_policy.step(
            batch.sensor,
            batch.sensor_mask,
            exact_hidden,
            batch.mailbox_message,
            batch.mailbox_metadata,
        )
        soft_hidden, outgoing, task, gates = _differentiable_policy_step(
            soft_policy,
            sensor.unsqueeze(0),
            sensor_mask.unsqueeze(0),
            soft_hidden,
            mailbox.unsqueeze(0),
            metadata.unsqueeze(0),
        )
        exact_hidden = exact.hidden
        for field, left, right in (
            ("hidden", soft_hidden, exact.hidden),
            ("outgoing", outgoing, exact.outgoing),
            ("task", task, exact.task_output),
            ("gates", gates, exact.gate_mean),
        ):
            require_equal(left, right, field)
        observations, _, _, _, _ = env.step(
            environment_actions(exact, env.possible_agents, exact.gate_mean)
        )
        execution = transition.step(gates[0], outgoing[0], task[0])
        for field, left, right in (
            ("mailbox_payload", execution.mailbox_payload, env.mailbox.state.payload),
            ("mailbox_age", execution.mailbox_age, env.mailbox.state.age),
            ("mailbox_valid", execution.mailbox_valid, env.mailbox.state.valid),
            ("mailbox_sender", execution.mailbox_sender, env.mailbox.state.sender),
        ):
            require_equal(left, torch.as_tensor(right), field)
    return {
        "passed": True,
        "steps": steps,
        "graph_max_neighbors": int(cfg["graph"]["max_neighbors"]),
        "mailbox_slots": int(cfg["hardware"]["max_mailbox_neighbors"]),
    }


__all__ = ["validate_runtime_forward_parity"]
