"""Evaluation and observation adapters for causal real-data role policies."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Dict, Sequence

import numpy as np
import torch

from autorole.data.types import SensorGraphData
from autorole.graph.regimes import TopologyRegime
from autorole.graph.topology import Topology, named_topology
from autorole.metrics import binary_metrics
from autorole.sim.data_replay import SAMPLING_POLICY, SensorGraphReplayFactory
from autorole.sim.parallel_env import AutoRoleParallelEnv
from autorole.sim.replay_faults import SignalHoldoutSpec
from autorole.sim.role_transition import RoleUpdateConfig, RoleUpdateController
from autorole.train.replay_policy import ReplayRolePolicy
from autorole.train.replay_topology import ReplayTopologySpec, resolve_replay_topologies
from autorole.train.evaluation import select_f1_threshold


REPLAY_EVALUATION_PROTOCOL = "system_and_selective_task_metrics_v2"


@dataclass(frozen=True)
class ObservationTensors:
    sensor: torch.Tensor
    sensor_mask: torch.Tensor
    mailbox_message: torch.Tensor
    mailbox_metadata: torch.Tensor


class RealizedResourceCost:
    """Cost realized scheduled work, rather than requested gate values."""

    def __init__(
        self,
        coefficient: float,
        message_dim: int,
        weights: Sequence[float] = (1.0, 1.0, 1.0, 1.0, 0.5),
    ):
        if coefficient < 0:
            raise ValueError("resource cost coefficient must be non-negative")
        if message_dim <= 0 or len(weights) != 5 or min(weights) < 0:
            raise ValueError("resource cost requires message_dim>0 and five non-negative weights")
        self.coefficient = float(coefficient)
        self.message_dim = int(message_dim)
        self.weights = np.asarray(weights, dtype=np.float32)
        if not float(self.weights.sum()):
            raise ValueError("at least one resource weight must be positive")

    def vector(self, action: dict) -> np.ndarray:
        active = np.asarray(action["role_active"], dtype=np.float32)
        if active.shape != (5,):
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

    def __call__(self, action: dict) -> float:
        return self.coefficient * self.utilization(action)

    def energy_uj(self, action: dict) -> float:
        return float(self.vector(action) @ self.weights)

    def utilization(self, action: dict) -> float:
        return float(self.energy_uj(action) / self.weights.sum())


def observations_to_tensors(
    observations: Sequence[dict[str, dict[str, np.ndarray]]],
    agents: Sequence[str],
    cfg: Dict,
    device: torch.device,
) -> ObservationTensors:
    """Stack local-only environment observations without adding target/global state."""

    if not observations:
        raise ValueError("at least one environment observation is required")
    sensor = np.stack(
        [[environment[agent]["sensor"] for agent in agents] for environment in observations]
    ).astype(np.float32)
    sensor_mask = np.stack(
        [[environment[agent]["sensor_mask"] for agent in agents] for environment in observations]
    ).astype(np.float32)
    mailbox_message = np.stack(
        [
            [environment[agent]["mailbox_message"] for agent in agents]
            for environment in observations
        ]
    ).astype(np.float32)
    valid = np.stack(
        [[environment[agent]["mailbox_valid"] for agent in agents] for environment in observations]
    ).astype(np.float32)
    age = np.stack(
        [[environment[agent]["mailbox_age"] for agent in agents] for environment in observations]
    ).astype(np.float32)
    meta_dim = int(cfg["model"].get("meta_dim", 4))
    if meta_dim < 4:
        raise ValueError("real replay requires at least four mailbox metadata dimensions")
    slots = mailbox_message.shape[2]
    metadata = np.zeros((*valid.shape, meta_dim), dtype=np.float32)
    metadata[..., 0] = valid * (127.0 / 128.0)
    metadata[..., 1] = np.clip(age / 16.0, 0.0, 127.0 / 128.0)
    metadata[..., 2] = 127.0 / 128.0
    metadata[..., 3] = (
        np.asarray([(slot + 1) * 127 // max(slots, 1) for slot in range(slots)])
        / 128.0
    ).reshape(1, 1, slots)
    return ObservationTensors(
        sensor=torch.as_tensor(sensor, device=device),
        sensor_mask=torch.as_tensor(sensor_mask, device=device),
        mailbox_message=torch.as_tensor(mailbox_message, device=device),
        mailbox_metadata=torch.as_tensor(metadata, device=device),
    )


def make_replay_env(
    data: SensorGraphData,
    cfg: Dict,
    *,
    split: str,
    horizon: int,
    selection_seed: int,
    topology_kind: str,
    topology_seed: int,
    cost_model: RealizedResourceCost,
    sampling_policy: str = SAMPLING_POLICY,
    physical_topology: Topology | None = None,
    policy_topology_regime: TopologyRegime | None = None,
    topology_spec: ReplayTopologySpec | None = None,
    signal_holdout: SignalHoldoutSpec | None = None,
) -> AutoRoleParallelEnv:
    node_count = int(data.x.shape[1])
    max_neighbors = min(int(cfg["graph"]["max_neighbors"]), node_count - 1)
    if topology_spec is not None and (
        physical_topology is not None or policy_topology_regime is not None
    ):
        raise ValueError("topology_spec cannot be combined with explicit topology objects")
    if topology_spec is not None:
        physical_topology, policy_topology_regime = resolve_replay_topologies(
            data, cfg, topology_spec
        )
    if policy_topology_regime is not None and split == "all":
        raise ValueError("a topology regime requires an explicit train, val, or test split")
    topology = physical_topology or named_topology(
        node_count,
        topology_kind,
        max(max_neighbors, 1),
        topology_seed,
    )
    factory = SensorGraphReplayFactory(
        data,
        split=split,
        label_name="event",
        episode_steps=horizon,
        selection_seed=selection_seed,
        coordinate_seed=topology_seed,
        sampling_policy=sampling_policy,
        signal_holdout=signal_holdout,
    )
    return AutoRoleParallelEnv(
        cfg,
        batch_factory=factory,
        physical_topology=topology,
        communication_topology=None if policy_topology_regime is not None else topology,
        policy_topology_regime=policy_topology_regime,
        topology_split=split if split != "all" else "train",
        hardware_cost_model=cost_model,
    )


def environment_actions(
    output, agents: Sequence[str], gates: torch.Tensor, *, batch_index: int = 0
) -> dict:
    messages = output.outgoing.detach().cpu().numpy()[batch_index]
    tasks = output.task_probability.detach().cpu().numpy()[batch_index]
    gate_values = gates.detach().cpu().numpy()[batch_index]
    return {
        agent: {
            "message": messages[index],
            "task": np.asarray([tasks[index]], dtype=np.float32),
            "role_action": gate_values[index],
        }
        for index, agent in enumerate(agents)
    }


def _task_quality_metrics(
    predictions: np.ndarray,
    targets: np.ndarray,
    active: np.ndarray,
    *,
    threshold: float = 0.5,
    prefix: str = "",
) -> dict[str, float]:
    """Report actual system output, active-only quality and coverage penalty."""

    scores = np.asarray(predictions, dtype=np.float64).reshape(-1)
    labels = np.asarray(targets, dtype=np.float32).reshape(-1)
    enabled = np.asarray(active, dtype=bool).reshape(-1)
    if scores.shape != labels.shape or enabled.shape != labels.shape:
        raise ValueError("task predictions, targets and active mask must share shape")
    if not np.isfinite(scores[enabled]).all():
        raise ValueError("active task predictions must be finite")
    system_scores = np.where(enabled, scores, 0.0)
    system = binary_metrics(system_scores, labels, threshold=threshold)
    selective = binary_metrics(scores[enabled], labels[enabled], threshold=threshold)
    coverage = float(enabled.mean())
    result = {f"{prefix}{name}": float(value) for name, value in system.items()}
    result.update(
        {f"system_{prefix}{name}": float(value) for name, value in system.items()}
    )
    result.update(
        {f"selective_{prefix}{name}": float(value) for name, value in selective.items()}
    )
    result.update(
        {
            f"coverage_adjusted_{prefix}{name}": float(value) * coverage
            for name, value in selective.items()
        }
    )
    return result


@torch.no_grad()
def evaluate_replay_policy(
    policy: ReplayRolePolicy,
    data: SensorGraphData,
    cfg: Dict,
    *,
    split: str,
    episodes: int,
    horizon: int,
    seed: int,
    selection_seed: int,
    topology_kind: str,
    topology_seed: int,
    cost_model: RealizedResourceCost,
    sampling_policy: str = SAMPLING_POLICY,
    intervention: str = "normal",
    device: torch.device,
    role_update_config: RoleUpdateConfig | None = None,
    topology_spec: ReplayTopologySpec | None = None,
    signal_holdout: SignalHoldoutSpec | None = None,
    calibration_threshold: float | None = None,
    select_calibration_threshold: bool = False,
) -> dict:
    if episodes <= 0 or horizon <= 0:
        raise ValueError("evaluation episodes and horizon must be positive")
    if calibration_threshold is not None and select_calibration_threshold:
        raise ValueError("cannot provide and select a calibration threshold together")
    if select_calibration_threshold and split != "val":
        raise ValueError("calibration threshold selection is validation-only")
    if calibration_threshold is not None and not 0.0 <= calibration_threshold <= 1.0:
        raise ValueError("calibration threshold must be in [0, 1]")
    env = make_replay_env(
        data,
        cfg,
        split=split,
        horizon=horizon,
        selection_seed=selection_seed,
        topology_kind=topology_kind,
        topology_seed=topology_seed,
        cost_model=cost_model,
        sampling_policy=sampling_policy,
        topology_spec=topology_spec,
        signal_holdout=signal_holdout,
    )
    policy_was_training = policy.training
    policy.eval()
    predictions: list[float] = []
    targets: list[float] = []
    rewards: list[float] = []
    costs: list[float] = []
    utilizations: list[float] = []
    energies_uj: list[float] = []
    active: list[np.ndarray] = []
    requested: list[np.ndarray] = []
    proposed: list[np.ndarray] = []
    payload_elements: list[int] = []
    attempted_hops: list[int] = []
    attempted_hop_payload_elements: list[int] = []
    received_messages: list[int] = []
    task_active: list[bool] = []
    held_membership: list[bool] = []
    run_ids: list[str | None] = []
    source_windows: list[dict] = []
    source_steps = 0
    role_updates: list[bool] = []
    gate_switches: list[float] = []
    transition_costs: list[float] = []
    event_scores: list[float] = []
    nonfinite_event_scores = 0
    initial_triggers: list[bool] = []
    event_triggers: list[bool] = []
    periodic_triggers: list[bool] = []
    max_hold_triggers: list[bool] = []
    event_sources: list[np.ndarray] = []
    permutation = torch.roll(
        torch.arange(len(env.possible_agents), device=device), shifts=1
    )
    for episode in range(episodes):
        observations, reset_info = env.reset(seed=seed + episode)
        first_reset = reset_info[env.possible_agents[0]]
        run_ids.append(first_reset.get("run_id"))
        source_window = {
            "seed": int(seed + episode),
            "run_id": first_reset.get("run_id"),
            "source_start": first_reset.get("source_start"),
            "source_stop": first_reset.get("source_stop"),
        }
        held_nodes = np.zeros(len(env.possible_agents), dtype=bool)
        if signal_holdout is not None:
            holdout_manifest = first_reset.get("signal_holdout")
            if not isinstance(holdout_manifest, dict):
                raise ValueError("signal holdout reset manifest is missing")
            held_indices = np.asarray(
                holdout_manifest.get("held_node_indices", []), dtype=np.int64
            )
            if (
                not held_indices.size
                or np.any(held_indices < 0)
                or np.any(held_indices >= len(env.possible_agents))
            ):
                raise ValueError("signal holdout reset manifest has invalid nodes")
            held_nodes[held_indices] = True
            source_window["signal_holdout"] = holdout_manifest
        source_windows.append(source_window)
        hidden = torch.zeros(
            1,
            len(env.possible_agents),
            int(cfg["model"]["hidden_dim"]),
            device=device,
        )
        frozen_role = None
        update_controller = RoleUpdateController(
            len(env.possible_agents),
            5,
            role_update_config or RoleUpdateConfig(),
        )
        while observations:
            batch = observations_to_tensors(
                [observations], env.possible_agents, cfg, device
            )
            output = policy.step(
                batch.sensor,
                batch.sensor_mask,
                hidden,
                batch.mailbox_message,
                batch.mailbox_metadata,
                intervention=intervention,
                frozen_role=frozen_role,
                permutation=permutation if intervention == "shuffle_latent" else None,
            )
            hidden = output.hidden
            if intervention == "freeze_latent" and frozen_role is None:
                frozen_role = output.raw_role.detach().clone()
            proposed_gates = output.gate_mean.detach().cpu().numpy()[0]
            decision = update_controller.step(
                proposed_gates,
                batch.sensor.detach().cpu().numpy()[0],
                batch.sensor_mask.detach().cpu().numpy()[0],
                hidden=hidden.detach().cpu().numpy()[0],
                mailbox_valid=(batch.mailbox_metadata[..., 0] > 0).detach().cpu().numpy()[0],
            )
            applied_gates = torch.as_tensor(
                decision.gates[None], dtype=output.gate_mean.dtype, device=device
            )
            actions = environment_actions(output, env.possible_agents, applied_gates)
            observations, step_rewards, _, truncations, infos = env.step(actions)
            for node_index, agent in enumerate(env.possible_agents):
                info = infos[agent]
                is_task_active = bool(info["task_active"])
                predictions.append(float(info["task_output"]))
                targets.append(float(info["target"]))
                rewards.append(float(step_rewards[agent]))
                costs.append(float(info["hardware_cost"]))
                utilizations.append(cost_model.utilization(info))
                energies_uj.append(cost_model.energy_uj(info))
                active.append(np.asarray(info["role_active"], dtype=np.float32))
                requested.append(np.asarray(info["role_gates"], dtype=np.float32))
                proposed.append(proposed_gates[node_index])
                payload_elements.append(int(info["payload_elements"]))
                attempted_hops.append(int(info["attempted_hops"]))
                attempted_hop_payload_elements.append(
                    int(info["attempted_hop_payload_elements"])
                )
                received_messages.append(int(info["received_messages"]))
                task_active.append(is_task_active)
                held_membership.append(bool(held_nodes[node_index]))
                role_updates.append(bool(decision.update_mask[node_index]))
                gate_switches.append(float(decision.switch_l1[node_index]))
                transition_costs.append(float(decision.transition_cost[node_index]))
                score = float(decision.event_score[node_index])
                if np.isfinite(score):
                    event_scores.append(score)
                else:
                    nonfinite_event_scores += 1
                initial_triggers.append(bool(decision.initial_trigger[node_index]))
                event_triggers.append(bool(decision.event_trigger[node_index]))
                periodic_triggers.append(bool(decision.periodic_trigger[node_index]))
                max_hold_triggers.append(bool(decision.max_hold_trigger[node_index]))
                event_sources.append(decision.event_source_active[node_index])
            source_steps += 1
            if all(truncations.values()):
                break
    if policy_was_training:
        policy.train()
    target_array = np.asarray(targets)
    positive_targets = int(np.count_nonzero(target_array))
    negative_targets = int(target_array.size - positive_targets)
    if not positive_targets or not negative_targets:
        raise ValueError(
            "replay evaluation needs positive and negative targets; increase episodes "
            "or use binary_balanced_segment_then_uniform_offset"
        )
    prediction_array = np.asarray(predictions)
    active_prediction = np.asarray(task_active, dtype=bool)
    predicted_targets = target_array[active_prediction]
    predicted_positive_targets = int(np.count_nonzero(predicted_targets))
    predicted_negative_targets = int(
        predicted_targets.size - predicted_positive_targets
    )
    if intervention == "normal" and (
        not predicted_positive_targets or not predicted_negative_targets
    ):
        raise ValueError(
            "normal replay evaluation needs active task predictions for both target "
            "classes; increase episodes or inspect task-gate collapse"
        )
    metrics = _task_quality_metrics(
        prediction_array, target_array, active_prediction
    )
    held_summary = {}
    held_array = np.asarray(held_membership, dtype=bool)
    if signal_holdout is not None:
        held_targets = target_array[held_array]
        held_predictions = prediction_array[held_array]
        held_active = active_prediction[held_array]
        held_positive = int(np.count_nonzero(held_targets))
        held_negative = int(held_targets.size - held_positive)
        if not held_positive or not held_negative:
            raise ValueError(
                "signal-holdout evaluation needs both held target classes; increase episodes"
            )
        metrics.update(
            _task_quality_metrics(
                held_predictions, held_targets, held_active, prefix="held_"
            )
        )
        held_active_targets = held_targets[held_active]
        held_summary = {
            "held_node_predictions": int(held_targets.size),
            "held_positive_targets": held_positive,
            "held_negative_targets": held_negative,
            "held_positive_target_rate": float(held_positive / held_targets.size),
            "held_task_active_predictions": int(np.count_nonzero(held_active)),
            "held_task_active_rate": float(np.mean(held_active)),
            "held_active_prediction_positive_targets": int(
                np.count_nonzero(held_active_targets)
            ),
            "held_active_prediction_negative_targets": int(
                held_active_targets.size - np.count_nonzero(held_active_targets)
            ),
        }
    selected_threshold = calibration_threshold
    if select_calibration_threshold:
        selected_threshold = select_f1_threshold(
            np.where(active_prediction, prediction_array, 0.0), target_array
        )
    if selected_threshold is not None:
        metrics.update(
            _task_quality_metrics(
                prediction_array,
                target_array,
                active_prediction,
                threshold=selected_threshold,
                prefix="calibrated_",
            )
        )
        metrics["validation_selected_threshold"] = float(selected_threshold)
    prediction_digest = hashlib.sha256()
    prediction_digest.update(active_prediction.astype(np.uint8).tobytes())
    if signal_holdout is not None:
        prediction_digest.update(held_array.astype(np.uint8).tobytes())
    prediction_digest.update(prediction_array.astype("<f8", copy=False).tobytes())
    prediction_digest.update(target_array.astype("<f4", copy=False).tobytes())
    active_array = np.stack(active)
    requested_array = np.stack(requested)
    proposed_array = np.stack(proposed)
    event_source_array = np.stack(event_sources)
    transition_config = role_update_config or RoleUpdateConfig()
    return {
        **metrics,
        **held_summary,
        "replay_evaluation_protocol": REPLAY_EVALUATION_PROTOCOL,
        "signal_holdout": (
            None if signal_holdout is None else signal_holdout.as_dict()
        ),
        "intervention": intervention,
        "episodes": int(episodes),
        "source_steps": int(source_steps),
        "node_predictions": int(len(predictions)),
        "positive_targets": positive_targets,
        "negative_targets": negative_targets,
        "positive_target_rate": float(positive_targets / target_array.size),
        "finite_prediction_targets": int(predicted_targets.size),
        "finite_prediction_positive_targets": predicted_positive_targets,
        "finite_prediction_negative_targets": predicted_negative_targets,
        "active_prediction_targets": int(predicted_targets.size),
        "active_prediction_positive_targets": predicted_positive_targets,
        "active_prediction_negative_targets": predicted_negative_targets,
        "prediction_target_sha256": prediction_digest.hexdigest(),
        "positive_prediction_coverage": float(
            predicted_positive_targets / positive_targets
        ),
        "negative_prediction_coverage": float(
            predicted_negative_targets / negative_targets
        ),
        "sampling_policy": sampling_policy,
        "task_active_predictions": int(np.count_nonzero(task_active)),
        "task_active_rate": float(np.mean(task_active)),
        "mean_reward": float(np.mean(rewards)),
        "mean_reward_with_transition_cost": float(
            np.mean(np.asarray(rewards) - np.asarray(transition_costs))
        ),
        "mean_hardware_cost": float(np.mean(costs)),
        "mean_resource_utilization": float(np.mean(utilizations)),
        "mean_realized_energy_uj": float(np.mean(energies_uj)),
        "requested_gate_mean": requested_array.mean(axis=0).tolist(),
        "proposed_gate_mean": proposed_array.mean(axis=0).tolist(),
        "realized_active_rate": active_array.mean(axis=0).tolist(),
        "mean_payload_elements": float(np.mean(payload_elements)),
        "mean_attempted_hops": float(np.mean(attempted_hops)),
        "mean_attempted_hop_payload_elements": float(
            np.mean(attempted_hop_payload_elements)
        ),
        "mean_received_messages": float(np.mean(received_messages)),
        "role_update_mode": transition_config.mode,
        "role_update_rate": float(np.mean(role_updates)),
        "mean_gate_switch_l1": float(np.mean(gate_switches)),
        "mean_transition_cost": float(np.mean(transition_costs)),
        "mean_finite_event_score": (
            float(np.mean(event_scores)) if event_scores else None
        ),
        "nonfinite_event_score_rate": float(nonfinite_event_scores / len(role_updates)),
        "initial_trigger_rate": float(np.mean(initial_triggers)),
        "event_trigger_rate": float(np.mean(event_triggers)),
        "periodic_trigger_rate": float(np.mean(periodic_triggers)),
        "max_hold_trigger_rate": float(np.mean(max_hold_triggers)),
        "event_source_active_rate": event_source_array.mean(axis=0).tolist(),
        "run_ids": run_ids,
        "source_windows": source_windows,
    }


__all__ = [
    "ObservationTensors",
    "REPLAY_EVALUATION_PROTOCOL",
    "RealizedResourceCost",
    "environment_actions",
    "evaluate_replay_policy",
    "make_replay_env",
    "observations_to_tensors",
]
