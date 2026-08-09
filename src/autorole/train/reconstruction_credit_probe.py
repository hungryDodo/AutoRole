"""Exact paired gate interventions for reconstruction credit diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Dict

import numpy as np
import torch

from autorole.data.types import SensorGraphData
from autorole.sim.parallel_env import AutoRoleParallelEnv
from autorole.sim.reconstruction_replay import ReconstructionReplayFactory
from autorole.sim.role_schedule import ACTION_NAMES
from autorole.train.replay_evaluation import environment_actions, observations_to_tensors
from autorole.train.resource_cost import RealizedResourceCost


@dataclass(frozen=True)
class PairedGateProbeConfig:
    horizon: int
    episodes: int
    validation_mask_seed: int
    selection_seed: int
    mask_ratio: float
    block_length: int
    resource_coefficient: float
    resource_weights: tuple[float, ...]
    resource_normalization_reference_uj: float
    mask_channel: int = 0
    episode_seed_offset: int = 500_000
    low_gate: float = 0.0
    high_gate: float = 1.0

    def validate(self) -> None:
        if self.horizon <= 0 or self.episodes <= 0 or self.block_length <= 0:
            raise ValueError("paired gate probe budgets must be positive")
        if not 0.0 <= self.mask_ratio < 1.0:
            raise ValueError("paired gate probe mask ratio must be in [0, 1)")
        if not 0.0 <= self.low_gate < self.high_gate <= 1.0:
            raise ValueError("paired gate probe requires 0 <= low < high <= 1")
        if self.resource_coefficient < 0:
            raise ValueError("paired gate probe resource coefficient must be non-negative")
        if len(self.resource_weights) != len(ACTION_NAMES) or any(
            not np.isfinite(value) or value < 0 for value in self.resource_weights
        ):
            raise ValueError("paired gate probe requires five finite resource weights")
        if self.resource_normalization_reference_uj <= 0:
            raise ValueError("paired gate probe normalization must be positive")


@dataclass
class _ArmTrace:
    schedule: dict
    first_gates: np.ndarray
    first_outgoing: np.ndarray
    first_task: np.ndarray
    task_output: np.ndarray
    task_error: np.ndarray
    score_active: np.ndarray
    normalized_energy: np.ndarray
    received_messages: np.ndarray
    received_payload: np.ndarray
    attempted_hops: np.ndarray


def _make_environment(
    data: SensorGraphData,
    cfg: Dict,
    probe: PairedGateProbeConfig,
    cost_model: RealizedResourceCost,
) -> AutoRoleParallelEnv:
    factory = ReconstructionReplayFactory(
        data,
        split="val",
        episode_steps=probe.horizon,
        mask_seed=probe.validation_mask_seed,
        selection_seed=probe.selection_seed,
        mask_ratio=probe.mask_ratio,
        block_length=probe.block_length,
        mask_channel=probe.mask_channel,
    )
    return AutoRoleParallelEnv(
        cfg,
        batch_factory=factory,
        physical_topology=factory.topology,
        communication_topology=factory.topology,
        hardware_cost_model=cost_model,
    )


@torch.no_grad()
def _run_arm(
    policy,
    data: SensorGraphData,
    cfg: Dict,
    probe: PairedGateProbeConfig,
    cost_model: RealizedResourceCost,
    *,
    node_index: int,
    gate_index: int,
    gate_value: float,
    episode_seed: int,
    device: torch.device,
) -> _ArmTrace:
    policy.reset()
    env = _make_environment(data, cfg, probe, cost_model)
    observations, reset_info = env.reset(seed=episode_seed)
    agents = env.possible_agents
    if not 0 <= node_index < len(agents):
        raise ValueError("paired gate probe node index is outside the environment")
    hidden = torch.zeros(
        1, len(agents), int(cfg["model"]["hidden_dim"]), device=device
    )
    rows = {
        name: []
        for name in (
            "task_output",
            "task_error",
            "score_active",
            "normalized_energy",
            "received_messages",
            "received_payload",
            "attempted_hops",
        )
    }
    first_gates = first_outgoing = first_task = None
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
        gates[0, node_index, gate_index] = float(gate_value)
        if first_gates is None:
            first_gates = gates[0].cpu().numpy().copy()
            first_outgoing = output.outgoing[0].cpu().numpy().copy()
            first_task = output.task_probability[0].cpu().numpy().copy()
        actions = environment_actions(output, agents, gates)
        observations, _, _, truncations, infos = env.step(actions)
        rows["task_output"].append([infos[agent]["task_output"] for agent in agents])
        rows["task_error"].append([infos[agent]["task_error"] for agent in agents])
        rows["score_active"].append(
            [infos[agent]["task_score_active"] for agent in agents]
        )
        rows["normalized_energy"].append(
            [cost_model.utilization(infos[agent]) for agent in agents]
        )
        rows["received_messages"].append(
            [infos[agent]["received_messages"] for agent in agents]
        )
        rows["received_payload"].append(
            [infos[agent]["received_payload_elements"] for agent in agents]
        )
        rows["attempted_hops"].append(
            [infos[agent]["attempted_hops"] for agent in agents]
        )
        if all(truncations.values()):
            break
    if first_gates is None or env.batch is None:
        raise RuntimeError("paired gate probe produced an empty episode")
    first = reset_info[agents[0]]
    schedule = {
        "episode_seed": int(episode_seed),
        "source_start": int(first["source_start"]),
        "source_stop": int(first["source_stop"]),
        "mask_seed": int(first["mask_seed"]),
        "topology_provenance": str(first["topology_provenance"]),
        "physical_topology_hash": str(first["physical_topology_hash"]),
        "policy_topology_hash": str(first["policy_topology_hash"]),
    }
    return _ArmTrace(
        schedule=schedule,
        first_gates=first_gates,
        first_outgoing=first_outgoing,
        first_task=first_task,
        **{name: np.asarray(value) for name, value in rows.items()},
    )


def _masked_mean(values: np.ndarray, mask: np.ndarray) -> float:
    selected = np.asarray(values, dtype=np.float64)[np.asarray(mask, dtype=bool)]
    if not selected.size:
        raise RuntimeError("paired gate probe episode has no scored target")
    return float(selected.mean())


def run_paired_gate_intervention(
    policy,
    data: SensorGraphData,
    cfg: Dict,
    probe: PairedGateProbeConfig,
    *,
    node_index: int,
    gate_name: str,
    device: str,
) -> dict:
    """Compare persistent high/low interventions on one node/gate coordinate."""

    probe.validate()
    if gate_name not in ACTION_NAMES:
        raise ValueError(f"unknown paired gate probe action: {gate_name}")
    torch_device = torch.device(device)
    gate_index = ACTION_NAMES.index(gate_name)
    cost_model = RealizedResourceCost(
        probe.resource_coefficient,
        int(cfg["model"]["message_dim"]),
        probe.resource_weights,
        normalization_reference_uj=probe.resource_normalization_reference_uj,
    )
    episode_rows = []
    schedule_hashes = []
    initial_difference_counts = []
    first_content_matches = []
    for episode in range(probe.episodes):
        episode_seed = probe.episode_seed_offset + probe.selection_seed + episode
        common = dict(
            policy=policy,
            data=data,
            cfg=cfg,
            probe=probe,
            cost_model=cost_model,
            node_index=node_index,
            gate_index=gate_index,
            episode_seed=episode_seed,
            device=torch_device,
        )
        low = _run_arm(**common, gate_value=probe.low_gate)
        high = _run_arm(**common, gate_value=probe.high_gate)
        if low.schedule != high.schedule:
            raise RuntimeError("paired intervention arms do not share a schedule")
        schedule_hashes.append(
            hashlib.sha256(
                json.dumps(low.schedule, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest()
        )
        initial_difference_counts.append(
            int(np.count_nonzero(np.abs(high.first_gates - low.first_gates) > 0.0))
        )
        first_content_matches.append(
            bool(
                np.array_equal(high.first_outgoing, low.first_outgoing)
                and np.array_equal(high.first_task, low.first_task)
            )
        )
        other = np.ones(low.task_output.shape[1], dtype=bool)
        other[node_index] = False
        low_other_score = low.score_active[:, other]
        high_other_score = high.score_active[:, other]
        if not np.array_equal(low_other_score, high_other_score):
            raise RuntimeError("paired intervention changed the target score mask")
        output_delta = high.task_output[:, other] - low.task_output[:, other]
        low_mae = _masked_mean(low.task_error[:, other], low_other_score)
        high_mae = _masked_mean(high.task_error[:, other], high_other_score)
        other_received_low = int(low.received_messages[:, other].sum())
        other_received_high = int(high.received_messages[:, other].sum())
        other_payload_low = int(low.received_payload[:, other].sum())
        other_payload_high = int(high.received_payload[:, other].sum())
        episode_rows.append(
            {
                "episode": episode,
                "schedule_sha256": schedule_hashes[-1],
                "other_node_masked_mae_low": low_mae,
                "other_node_masked_mae_high": high_mae,
                "other_node_masked_mae_delta": high_mae - low_mae,
                "mean_absolute_other_node_task_output_delta": float(
                    np.mean(np.abs(output_delta))
                ),
                "downstream_task_difference_steps": int(
                    np.count_nonzero(np.any(np.abs(output_delta) > 1e-12, axis=1))
                ),
                "received_messages_other_delta": other_received_high - other_received_low,
                "received_payload_other_delta": other_payload_high - other_payload_low,
                "received_messages_target_delta": int(
                    high.received_messages[:, node_index].sum()
                    - low.received_messages[:, node_index].sum()
                ),
                "received_payload_target_delta": int(
                    high.received_payload[:, node_index].sum()
                    - low.received_payload[:, node_index].sum()
                ),
                "attempted_hops_target_delta": int(
                    high.attempted_hops[:, node_index].sum()
                    - low.attempted_hops[:, node_index].sum()
                ),
                "team_masked_mae_low": _masked_mean(low.task_error, low.score_active),
                "team_masked_mae_high": _masked_mean(high.task_error, high.score_active),
                "normalized_energy_low": float(low.normalized_energy.mean()),
                "normalized_energy_high": float(high.normalized_energy.mean()),
            }
        )
    delivery_count = sum(
        bool(
            row["received_messages_other_delta"]
            or row["received_payload_other_delta"]
            or row["received_messages_target_delta"]
            or row["received_payload_target_delta"]
        )
        for row in episode_rows
    )
    downstream_count = sum(
        row["downstream_task_difference_steps"] > 0 for row in episode_rows
    )
    return {
        "schema": "autorole.reconstruction-paired-gate-intervention",
        "schema_version": 1,
        "split": "val",
        "held_out_test_consulted": False,
        "node_index": int(node_index),
        "gate_index": int(gate_index),
        "gate_name": gate_name,
        "low_gate": float(probe.low_gate),
        "high_gate": float(probe.high_gate),
        "schedule_pairing_valid": len(schedule_hashes) == probe.episodes,
        "schedule_sha256": hashlib.sha256("".join(schedule_hashes).encode()).hexdigest(),
        "exogenous_coordinate_difference_count": max(initial_difference_counts),
        "first_content_identical": all(first_content_matches),
        "delivery_delta_episode_count": int(delivery_count),
        "downstream_task_difference_episode_count": int(downstream_count),
        "median_absolute_other_node_task_output_delta": float(
            np.median(
                [row["mean_absolute_other_node_task_output_delta"] for row in episode_rows]
            )
        ),
        "median_absolute_other_node_masked_mae_delta": float(
            np.median([abs(row["other_node_masked_mae_delta"]) for row in episode_rows])
        ),
        "episodes": episode_rows,
    }


def run_credit_probe_matrix(
    policy,
    data: SensorGraphData,
    cfg: Dict,
    probe: PairedGateProbeConfig,
    *,
    device: str,
    delivery_delta_min_episodes: int,
    other_node_mae_delta_min: float,
) -> dict:
    """Run the frozen node-by-gate matrix and apply the externality gate."""

    node_count = int(data.x.shape[1])
    if delivery_delta_min_episodes <= 0 or delivery_delta_min_episodes > probe.episodes:
        raise ValueError("delivery episode threshold is outside the probe budget")
    if not np.isfinite(other_node_mae_delta_min) or other_node_mae_delta_min <= 0:
        raise ValueError("other-node MAE threshold must be finite and positive")
    rows = [
        run_paired_gate_intervention(
            policy,
            data,
            cfg,
            probe,
            node_index=node,
            gate_name=gate_name,
            device=device,
        )
        for node in range(node_count)
        for gate_name in ACTION_NAMES
    ]
    candidates = [
        row
        for row in rows
        if row["gate_name"] in {"communication", "message"}
        and row["delivery_delta_episode_count"] >= delivery_delta_min_episodes
        and row["median_absolute_other_node_masked_mae_delta"]
        >= other_node_mae_delta_min
    ]
    return {
        "schema": "autorole.reconstruction-credit-probe-result",
        "schema_version": 1,
        "claim_scope": "paired_intervention_externality_feasibility",
        "paper_eligible": False,
        "held_out_test_consulted": False,
        "nodes": node_count,
        "gates": list(ACTION_NAMES),
        "coordinate_count": len(rows),
        "acceptance": {
            "delivery_delta_min_episodes": int(delivery_delta_min_episodes),
            "other_node_median_absolute_mae_delta_min": float(
                other_node_mae_delta_min
            ),
        },
        "passing_coordinates": [
            {"node_index": row["node_index"], "gate_name": row["gate_name"]}
            for row in candidates
        ],
        "decision": (
            "implement_action_conditioned_q_and_counterfactual_baseline"
            if candidates
            else "reject_continuous_coma_credit_for_current_frozen_content_and_scheduler"
        ),
        "coordinates": rows,
    }


__all__ = [
    "PairedGateProbeConfig",
    "run_credit_probe_matrix",
    "run_paired_gate_intervention",
]
