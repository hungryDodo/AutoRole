"""Exact closed-loop alignment of action-Q rankings with paired interventions."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Dict, Iterable

import numpy as np
import torch

from autorole.data.types import SensorGraphData
from autorole.sim.role_schedule import ACTION_NAMES
from autorole.train.reconstruction_action_q import ActionConditionedQCritic, ActionQState
from autorole.train.reconstruction_counterfactual import CounterfactualCTDEConfig
from autorole.train.reconstruction_ctde import _cost_model, _environment, _global_features
from autorole.train.reconstruction_policy import ReconstructionRolePolicy
from autorole.train.replay_evaluation import environment_actions, observations_to_tensors


@dataclass(frozen=True)
class ActionQAlignmentConfig:
    horizon: int = 16
    episodes: int = 8
    episode_seed_offset: int = 500_000
    low_gate: float = 0.0
    high_gate: float = 1.0
    gamma: float = 0.97
    minimum_usable_pairs: int = 40
    actual_delta_epsilon: float = 1e-8
    predicted_delta_epsilon: float = 1e-8
    minimum_sample_sign_agreement: float = 0.60
    minimum_spearman_rank: float = 0.30
    minimum_coordinate_median_sign_agreement: float = 0.60

    def validate(self) -> None:
        if self.horizon <= 0 or self.episodes <= 0 or self.minimum_usable_pairs <= 0:
            raise ValueError("action-Q alignment budgets must be positive")
        if not 0.0 <= self.low_gate < self.high_gate <= 1.0:
            raise ValueError("action-Q alignment requires 0 <= low < high <= 1")
        if not 0.0 < self.gamma <= 1.0:
            raise ValueError("action-Q alignment gamma must be in (0,1]")
        if self.actual_delta_epsilon < 0 or self.predicted_delta_epsilon < 0:
            raise ValueError("action-Q alignment epsilons must be non-negative")
        for value in (
            self.minimum_sample_sign_agreement,
            self.minimum_coordinate_median_sign_agreement,
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError("action-Q alignment agreement thresholds must be in [0,1]")
        if not -1.0 <= self.minimum_spearman_rank <= 1.0:
            raise ValueError("action-Q alignment rank threshold must be in [-1,1]")


def _rank(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(values):
        stop = start + 1
        while stop < len(values) and values[order[stop]] == values[order[start]]:
            stop += 1
        ranks[order[start:stop]] = 0.5 * (start + stop - 1)
        start = stop
    return ranks


def spearman_rank(left: Iterable[float], right: Iterable[float]) -> float:
    x = np.asarray(list(left), dtype=np.float64)
    y = np.asarray(list(right), dtype=np.float64)
    if x.shape != y.shape or x.ndim != 1 or not x.size:
        raise ValueError("Spearman inputs must be equally sized non-empty vectors")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Spearman inputs must be finite")
    x_rank = _rank(x)
    y_rank = _rank(y)
    if np.std(x_rank) == 0.0 or np.std(y_rank) == 0.0:
        return 0.0
    return float(np.corrcoef(x_rank, y_rank)[0, 1])


def _team_reward(infos: dict, agents: list[str]) -> float:
    errors = [
        float(infos[agent]["task_error"])
        for agent in agents
        if infos[agent]["task_score_active"]
    ]
    if not errors:
        raise RuntimeError("action-Q alignment step has no scored target")
    hardware = [float(infos[agent]["hardware_cost"]) for agent in agents]
    return -float(np.mean(errors)) - float(np.mean(hardware))


@torch.no_grad()
def _run_arm(
    policy: ReconstructionRolePolicy,
    action_q: ActionConditionedQCritic,
    data: SensorGraphData,
    cfg: Dict,
    algorithm: CounterfactualCTDEConfig,
    alignment: ActionQAlignmentConfig,
    *,
    node_index: int,
    gate_index: int,
    gate_value: float,
    episode_seed: int,
    device: torch.device,
    collect_q_delta: bool,
) -> dict:
    cost_model = _cost_model(cfg, algorithm)
    env = _environment(
        data,
        cfg,
        algorithm,
        split="val",
        episode_steps=alignment.horizon,
        cost_model=cost_model,
    )
    policy.reset()
    observations, reset_info = env.reset(seed=episode_seed)
    agents = env.possible_agents
    hidden = torch.zeros(1, len(agents), int(cfg["model"]["hidden_dim"]), device=device)
    discounted_return = 0.0
    discount = 1.0
    q_delta_sum = 0.0
    q_weight_sum = 0.0
    step_count = 0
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
        if collect_q_delta:
            state = ActionQState(
                sensor=batch.sensor,
                sensor_mask=batch.sensor_mask,
                actor_hidden=hidden.detach(),
                mailbox_message=batch.mailbox_message,
                mailbox_metadata=batch.mailbox_metadata,
                global_features=_global_features([env], device),
            )
            low_gates = gates.clone()
            high_gates = gates.clone()
            low_gates[0, node_index, gate_index] = alignment.low_gate
            high_gates[0, node_index, gate_index] = alignment.high_gate
            q_delta_sum += discount * float(
                (action_q(state, high_gates) - action_q(state, low_gates)).item()
            )
            q_weight_sum += discount
        actions = environment_actions(output, agents, gates)
        observations, _, _, truncations, infos = env.step(actions)
        discounted_return += discount * _team_reward(infos, agents)
        discount *= alignment.gamma
        step_count += 1
        if all(truncations.values()):
            break
    if step_count == 0:
        raise RuntimeError("action-Q alignment produced an empty episode")
    first = reset_info[agents[0]]
    schedule = {
        "episode_seed": int(episode_seed),
        "source_start": int(first["source_start"]),
        "source_stop": int(first["source_stop"]),
        "mask_seed": int(first["mask_seed"]),
        "physical_topology_hash": str(first["physical_topology_hash"]),
        "policy_topology_hash": str(first["policy_topology_hash"]),
    }
    return {
        "predicted_delta": q_delta_sum / q_weight_sum if collect_q_delta else None,
        "return": discounted_return,
        "schedule": schedule,
    }


def alignment_decision(result: dict, config: ActionQAlignmentConfig) -> dict:
    config.validate()
    gates = {
        "usable_pairs": int(result["usable_pairs"]) >= config.minimum_usable_pairs,
        "sample_sign": float(result["sample_sign_agreement"])
        >= config.minimum_sample_sign_agreement,
        "rank": float(result["spearman_rank"]) >= config.minimum_spearman_rank,
        "coordinate_sign": float(result["coordinate_median_sign_agreement"])
        >= config.minimum_coordinate_median_sign_agreement,
        "finite": bool(result["all_finite"]),
        "schedule": bool(result["schedule_identity"]),
    }
    passed = all(gates.values())
    return {
        "passed": passed,
        "gates": gates,
        "disposition": "freeze_three_seed_counterfactual_q" if passed else "reject_action_q_credit",
    }


def run_action_q_intervention_alignment(
    policy: ReconstructionRolePolicy,
    action_q: ActionConditionedQCritic,
    data: SensorGraphData,
    cfg: Dict,
    algorithm: CounterfactualCTDEConfig,
    alignment: ActionQAlignmentConfig,
    *,
    coordinates: list[dict],
    device: str,
) -> dict:
    """Compare same-state Q deltas with persistent paired closed-loop return deltas."""

    alignment.validate()
    torch_device = torch.device(device)
    rows = []
    schedule_identity = True
    allowed = {"communication", "message"}
    for coordinate in coordinates:
        gate_name = str(coordinate["gate_name"])
        node_index = int(coordinate["node_index"])
        if gate_name not in allowed:
            raise ValueError("alignment coordinates must be communication or message gates")
        gate_index = ACTION_NAMES.index(gate_name)
        for episode in range(alignment.episodes):
            episode_seed = alignment.episode_seed_offset + algorithm.selection_seed + episode
            common = dict(
                policy=policy,
                action_q=action_q,
                data=data,
                cfg=cfg,
                algorithm=algorithm,
                alignment=alignment,
                node_index=node_index,
                gate_index=gate_index,
                episode_seed=episode_seed,
                device=torch_device,
            )
            low = _run_arm(
                **common, gate_value=alignment.low_gate, collect_q_delta=True
            )
            high = _run_arm(
                **common, gate_value=alignment.high_gate, collect_q_delta=False
            )
            schedule_identity &= low["schedule"] == high["schedule"]
            rows.append(
                {
                    "node_index": node_index,
                    "gate_name": gate_name,
                    "episode": episode,
                    "schedule_sha256": hashlib.sha256(
                        json.dumps(low["schedule"], sort_keys=True, separators=(",", ":")).encode()
                    ).hexdigest(),
                    "predicted_return_delta": low["predicted_delta"],
                    "actual_return_delta": high["return"] - low["return"],
                }
            )
    predicted = np.asarray([row["predicted_return_delta"] for row in rows])
    actual = np.asarray([row["actual_return_delta"] for row in rows])
    usable = np.abs(actual) > alignment.actual_delta_epsilon
    predicted_usable = predicted[usable]
    actual_usable = actual[usable]
    predicted_sign = np.sign(predicted_usable)
    predicted_sign[np.abs(predicted_usable) <= alignment.predicted_delta_epsilon] = 0.0
    sample_sign = (
        float(np.mean(predicted_sign == np.sign(actual_usable))) if np.any(usable) else 0.0
    )
    coordinate_signs = []
    for coordinate in coordinates:
        selected = np.asarray(
            [
                row["node_index"] == int(coordinate["node_index"])
                and row["gate_name"] == str(coordinate["gate_name"])
                for row in rows
            ]
        ) & usable
        if np.any(selected):
            coordinate_signs.append(
                np.sign(np.median(predicted[selected])) == np.sign(np.median(actual[selected]))
            )
    result = {
        "schema": "autorole.reconstruction-action-q-alignment-result",
        "schema_version": 1,
        "held_out_test_consulted": False,
        "pairs": rows,
        "usable_pairs": int(np.count_nonzero(usable)),
        "sample_sign_agreement": sample_sign,
        "spearman_rank": (
            spearman_rank(predicted_usable, actual_usable) if np.any(usable) else 0.0
        ),
        "coordinate_median_sign_agreement": (
            float(np.mean(coordinate_signs)) if coordinate_signs else 0.0
        ),
        "all_finite": bool(np.isfinite(predicted).all() and np.isfinite(actual).all()),
        "schedule_identity": bool(schedule_identity),
    }
    result["decision"] = alignment_decision(result, alignment)
    return result


__all__ = [
    "ActionQAlignmentConfig",
    "alignment_decision",
    "run_action_q_intervention_alignment",
    "spearman_rank",
]
