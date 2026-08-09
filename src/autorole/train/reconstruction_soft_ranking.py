"""Rank exact communication interventions with an exact-forward soft-backward graph."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json

import numpy as np
import torch

from autorole.data.types import SensorGraphData
from autorole.sim.role_schedule import ACTION_NAMES
from autorole.train.reconstruction_action_q_alignment import spearman_rank
from autorole.train.reconstruction_counterfactual import CounterfactualCTDEConfig
from autorole.train.reconstruction_ctde import _cost_model, _environment
from autorole.train.reconstruction_policy import ReconstructionRolePolicy
from autorole.train.replay_evaluation import environment_actions, observations_to_tensors
from autorole.train.soft_duty_scheduler import exact_forward_select
from autorole.train.soft_role_transition import TensorizedRoleTransition


@dataclass(frozen=True)
class SoftRankingConfig:
    horizon: int = 16
    episodes: int = 8
    episode_seed_offset: int = 500_000
    persistent_gate_value: float = 0.5
    temperature: float = 0.1
    gamma: float = 0.97
    minimum_usable_pairs: int = 80
    minimum_sample_sign_agreement: float = 0.75
    minimum_spearman_rank: float = 0.80
    minimum_coordinate_median_sign_agreement: float = 0.80
    delta_epsilon: float = 1e-8

    def validate(self) -> None:
        if self.horizon <= 0 or self.episodes <= 0 or self.minimum_usable_pairs <= 0:
            raise ValueError("soft-ranking budgets must be positive")
        if not 0.0 < self.persistent_gate_value < 1.0 or self.temperature <= 0:
            raise ValueError("soft-ranking midpoint/temperature are invalid")
        if not 0.0 < self.gamma <= 1.0 or self.delta_epsilon < 0:
            raise ValueError("soft-ranking gamma/epsilon are invalid")


def _differentiable_policy_step(
    policy: ReconstructionRolePolicy,
    sensor: torch.Tensor,
    sensor_mask: torch.Tensor,
    hidden: torch.Tensor,
    mailbox_message: torch.Tensor,
    mailbox_metadata: torch.Tensor,
):
    next_hidden, _, outgoing, task = policy.cell.forward_step(
        sensor, sensor_mask, hidden, mailbox_message, mailbox_metadata
    )
    if policy.gate_head is not None:
        role_latent = torch.tanh(policy.gate_head(next_hidden))
        centered = role_latent
    else:
        assert policy.role_encoder is not None and policy.role_decoder is not None
        role_latent = torch.tanh(policy.role_encoder(next_hidden))
        centered = policy.role_decoder(role_latent).clamp(-1.0, 1.0)
    gates = ((centered + 1.0) * 0.5).clamp(0.01, 0.99)
    return next_hidden, outgoing, task[..., 0], gates


def _surrogate_gradient(
    policy: ReconstructionRolePolicy,
    data: SensorGraphData,
    cfg: dict,
    algorithm: CounterfactualCTDEConfig,
    ranking: SoftRankingConfig,
    *,
    node_index: int,
    gate_name: str,
    episode: int,
    device: torch.device,
) -> float:
    cost_model = _cost_model(cfg, algorithm)
    env = _environment(
        data,
        cfg,
        algorithm,
        split="val",
        episode_steps=ranking.horizon,
        cost_model=cost_model,
    )
    episode_seed = ranking.episode_seed_offset + algorithm.selection_seed + episode
    env.reset(seed=episode_seed)
    assert env.batch is not None and env.communication_topology is not None
    policy.reset()
    nodes = len(env.possible_agents)
    transition = TensorizedRoleTransition(
        env.communication_topology.neighbors,
        message_dim=int(cfg["model"]["message_dim"]),
        mailbox_slots=int(cfg["hardware"]["max_mailbox_neighbors"]),
        temperature=ranking.temperature,
    )
    hidden = torch.zeros(1, nodes, int(cfg["model"]["hidden_dim"]), device=device)
    alpha = torch.tensor(
        ranking.persistent_gate_value, dtype=torch.float32, device=device, requires_grad=True
    )
    coordinate = torch.zeros(nodes, len(ACTION_NAMES), device=device)
    coordinate[node_index, ACTION_NAMES.index(gate_name)] = 1.0
    discounted_return = torch.zeros((), device=device)
    discount = 1.0
    weights = torch.as_tensor(
        algorithm.resource_weights, dtype=torch.float32, device=device
    )
    for step in range(ranking.horizon):
        sensor, sensor_mask, mailbox, metadata = transition.observations(
            torch.as_tensor(env.batch.x[step], dtype=torch.float32, device=device),
            torch.as_tensor(env.batch.mask[step], dtype=torch.float32, device=device),
            meta_dim=int(cfg["model"]["meta_dim"]),
        )
        hidden, outgoing, task, gates = _differentiable_policy_step(
            policy,
            sensor.unsqueeze(0),
            sensor_mask.unsqueeze(0),
            hidden,
            mailbox.unsqueeze(0),
            metadata.unsqueeze(0),
        )
        gates = gates[0] * (1.0 - coordinate) + alpha * coordinate
        execution = transition.step(gates, outgoing[0], task[0])
        target = torch.as_tensor(
            env.batch.event_region[step], dtype=torch.float32, device=device
        )
        score = torch.as_tensor(
            env.batch.task_score_mask[step], dtype=torch.bool, device=device
        )
        active_error = torch.abs(execution.predictions - target)
        abstain = torch.full_like(active_error, float(env.task_abstain_penalty))
        errors = exact_forward_select(execution.active[:, 4], active_error, abstain)
        task_error = errors[score].mean()
        resource_vector = execution.active.clone()
        resource_vector[:, 3] = (
            execution.active[:, 3]
            * execution.payload_elements.to(torch.float32)
            / int(cfg["model"]["message_dim"])
            * execution.attempted_hops
        )
        utilization = (resource_vector * weights).sum(dim=-1) / float(
            algorithm.resource_normalization_reference_uj
        )
        hardware = algorithm.resource_coefficient * utilization.mean()
        discounted_return = discounted_return + discount * (-task_error - hardware)
        discount *= ranking.gamma
    gradient = torch.autograd.grad(discounted_return, alpha, allow_unused=False)[0]
    return float(gradient.detach().cpu())


@torch.no_grad()
def _exact_intervention_return(
    policy: ReconstructionRolePolicy,
    data: SensorGraphData,
    cfg: dict,
    algorithm: CounterfactualCTDEConfig,
    ranking: SoftRankingConfig,
    *,
    node_index: int,
    gate_name: str,
    gate_value: float,
    episode: int,
    device: torch.device,
) -> dict:
    env = _environment(
        data,
        cfg,
        algorithm,
        split="val",
        episode_steps=ranking.horizon,
        cost_model=_cost_model(cfg, algorithm),
    )
    episode_seed = ranking.episode_seed_offset + algorithm.selection_seed + episode
    policy.reset()
    observations, reset_info = env.reset(seed=episode_seed)
    agents = env.possible_agents
    hidden = torch.zeros(1, len(agents), int(cfg["model"]["hidden_dim"]), device=device)
    discounted_return = 0.0
    discount = 1.0
    gate_index = ACTION_NAMES.index(gate_name)
    steps = 0
    while observations:
        batch = observations_to_tensors([observations], agents, cfg, device)
        output = policy.step(
            batch.sensor,
            batch.sensor_mask,
            hidden,
            batch.mailbox_message,
            batch.mailbox_metadata,
        )
        hidden = output.hidden
        gates = output.gate_mean.clone()
        gates[0, node_index, gate_index] = gate_value
        observations, _, _, truncations, infos = env.step(
            environment_actions(output, agents, gates)
        )
        errors = [
            float(infos[agent]["task_error"])
            for agent in agents
            if infos[agent]["task_score_active"]
        ]
        if not errors:
            raise RuntimeError("soft-ranking exact arm has no scored target")
        hardware = [float(infos[agent]["hardware_cost"]) for agent in agents]
        discounted_return += discount * (-float(np.mean(errors)) - float(np.mean(hardware)))
        discount *= ranking.gamma
        steps += 1
        if all(truncations.values()):
            break
    if steps != ranking.horizon:
        raise RuntimeError("soft-ranking exact arm ended before its frozen horizon")
    first = reset_info[agents[0]]
    schedule = {
        "episode_seed": episode_seed,
        "source_start": int(first["source_start"]),
        "source_stop": int(first["source_stop"]),
        "mask_seed": int(first["mask_seed"]),
        "physical_topology_hash": str(first["physical_topology_hash"]),
        "policy_topology_hash": str(first["policy_topology_hash"]),
        "mailbox_slots": int(first["mailbox_slots"]),
    }
    return {"return": discounted_return, "schedule": schedule}


def exact_gate_intervention_pairs(
    policy: ReconstructionRolePolicy,
    data: SensorGraphData,
    cfg: dict,
    algorithm: CounterfactualCTDEConfig,
    ranking: SoftRankingConfig,
    *,
    coordinates: list[tuple[int, str]],
    device: str,
) -> list[dict]:
    """Generate deployment-slot exact high/low labels for the same frozen actor."""

    ranking.validate()
    torch_device = torch.device(device)
    rows = []
    seen = set()
    for node_index, gate_name in coordinates:
        key = (int(node_index), str(gate_name))
        if key in seen:
            raise ValueError("soft-ranking coordinates must be unique")
        seen.add(key)
        if not 0 <= key[0] < int(data.x.shape[1]):
            raise ValueError("soft-ranking node index is out of range")
        if key[1] not in {"communication", "message"}:
            raise ValueError("soft ranking only accepts communication/message coordinates")
        for episode in range(ranking.episodes):
            common = dict(
                policy=policy,
                data=data,
                cfg=cfg,
                algorithm=algorithm,
                ranking=ranking,
                node_index=key[0],
                gate_name=key[1],
                episode=episode,
                device=torch_device,
            )
            low = _exact_intervention_return(**common, gate_value=0.0)
            high = _exact_intervention_return(**common, gate_value=1.0)
            if low["schedule"] != high["schedule"]:
                raise RuntimeError("soft-ranking low/high schedules differ")
            schedule_payload = json.dumps(
                low["schedule"], sort_keys=True, separators=(",", ":")
            ).encode()
            rows.append(
                {
                    "node_index": key[0],
                    "gate_name": key[1],
                    "episode": episode,
                    "schedule_sha256": hashlib.sha256(schedule_payload).hexdigest(),
                    "mailbox_slots": int(low["schedule"]["mailbox_slots"]),
                    "actual_return_delta": high["return"] - low["return"],
                }
            )
    return rows


def _decision(result: dict, config: SoftRankingConfig) -> dict:
    gates = {
        "usable": result["usable_pairs"] >= config.minimum_usable_pairs,
        "sample_sign": result["sample_sign_agreement"]
        >= config.minimum_sample_sign_agreement,
        "rank": result["spearman_rank"] >= config.minimum_spearman_rank,
        "coordinate_sign": result["coordinate_median_sign_agreement"]
        >= config.minimum_coordinate_median_sign_agreement,
        "finite": result["all_finite"],
    }
    passed = all(gates.values())
    return {
        "passed": passed,
        "gates": gates,
        "disposition": "train_soft_scheduler_seed7" if passed else "reject_soft_scheduler_route",
    }


def run_soft_gradient_ranking(
    policy: ReconstructionRolePolicy,
    data: SensorGraphData,
    cfg: dict,
    algorithm: CounterfactualCTDEConfig,
    ranking: SoftRankingConfig,
    *,
    exact_pairs: list[dict],
    device: str,
) -> dict:
    ranking.validate()
    torch_device = torch.device(device)
    rows = []
    for exact in exact_pairs:
        gate_name = str(exact["gate_name"])
        if gate_name not in {"communication", "message"}:
            raise ValueError("soft ranking only accepts communication/message coordinates")
        row = {
            "node_index": int(exact["node_index"]),
            "gate_name": gate_name,
            "episode": int(exact["episode"]),
            "actual_return_delta": float(exact["actual_return_delta"]),
        }
        for field in ("schedule_sha256", "mailbox_slots"):
            if field in exact:
                row[field] = exact[field]
        row["surrogate_gradient"] = _surrogate_gradient(
            policy,
            data,
            cfg,
            algorithm,
            ranking,
            node_index=row["node_index"],
            gate_name=gate_name,
            episode=row["episode"],
            device=torch_device,
        )
        rows.append(row)
    predicted = np.asarray([row["surrogate_gradient"] for row in rows])
    actual = np.asarray([row["actual_return_delta"] for row in rows])
    usable = np.abs(actual) > ranking.delta_epsilon
    predicted_usable = predicted[usable]
    actual_usable = actual[usable]
    sign_agreement = (
        float(np.mean(np.sign(predicted_usable) == np.sign(actual_usable)))
        if np.any(usable)
        else 0.0
    )
    coordinate_signs = []
    for key in sorted({(row["node_index"], row["gate_name"]) for row in rows}):
        selected = np.asarray(
            [(row["node_index"], row["gate_name"]) == key for row in rows]
        ) & usable
        if np.any(selected):
            coordinate_signs.append(
                np.sign(np.median(predicted[selected])) == np.sign(np.median(actual[selected]))
            )
    result = {
        "schema": "autorole.reconstruction-soft-ranking-result",
        "schema_version": 1,
        "held_out_test_consulted": False,
        "pairs": rows,
        "usable_pairs": int(np.count_nonzero(usable)),
        "sample_sign_agreement": sign_agreement,
        "spearman_rank": (
            spearman_rank(predicted_usable, actual_usable) if np.any(usable) else 0.0
        ),
        "coordinate_median_sign_agreement": (
            float(np.mean(coordinate_signs)) if coordinate_signs else 0.0
        ),
        "all_finite": bool(np.isfinite(predicted).all() and np.isfinite(actual).all()),
    }
    result["decision"] = _decision(result, ranking)
    return result


__all__ = [
    "SoftRankingConfig",
    "exact_gate_intervention_pairs",
    "run_soft_gradient_ranking",
]
