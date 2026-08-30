"""Soft-value ranking distillation for the causal local-policy benchmark.

The centralized teacher supplies the loss of every legal reporter-pair action.
Students only consume :class:`ImitationSequence.features`, which are built from
prior delivered cache entries, ages, reliability and prior estimates.  Rather
than treating nearly tied actions as unrelated classes, training matches a
temperature-scaled distribution over all teacher action values.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import combinations
import math
from typing import Literal

import numpy as np
import torch
from torch import nn

from autorole.sim.causal_student import (
    ContextualStudent,
    ImitationSequence,
    RecurrentStudent,
    StudentKind,
)
from autorole.sim.causal_field_benchmark import (
    CausalFieldConfig,
    _decode_position,
    _generate_field,
    _localization_error,
    _node_positions,
)
from autorole.sim.causal_mesh import CausalMeshSimulator, TopologyName
from autorole.sim.event_network import BurstLossConfig, RadioProfile


ObjectiveKind = Literal["soft_value_listwise"]
_STUDENT_ORDER: tuple[StudentKind, ...] = (
    "contextual_small",
    "contextual_current",
    "contextual_large",
    "recurrent_current",
)


@dataclass(frozen=True)
class ValueDistillationConfig:
    node_count: int = 20
    horizon: int = 3
    topology: TopologyName = "ring"
    topology_seed: int = 20260825
    steps: int = 128
    train_seeds: tuple[int, ...] = (101, 103, 107, 109, 113, 127)
    validation_seeds: tuple[int, ...] = (211, 223, 227)
    epochs: int = 100
    learning_rate: float = 0.003
    temperature: float = 0.05
    drop_probability: float = 0.08
    max_retries: int = 2
    objective: ObjectiveKind = "soft_value_listwise"
    student_kinds: tuple[StudentKind, ...] = (
        "contextual_small",
        "contextual_current",
        "contextual_large",
        "recurrent_current",
    )

    def __post_init__(self) -> None:
        if self.node_count < 5 or self.horizon not in (1, 2, 3):
            raise ValueError("value distillation needs node_count>=5 and H in {1,2,3}")
        if self.topology not in ("line", "star", "ring", "mesh", "random_connected"):
            raise ValueError("unsupported topology")
        if self.topology_seed < 0:
            raise ValueError("topology_seed must be non-negative")
        if self.steps < 8 or self.epochs < 1 or self.learning_rate <= 0:
            raise ValueError("steps/epochs/learning_rate must be positive")
        if self.temperature <= 0:
            raise ValueError("temperature must be positive")
        if self.objective != "soft_value_listwise":
            raise ValueError("objective must be soft_value_listwise")
        if not self.train_seeds or not self.validation_seeds:
            raise ValueError("train and validation seeds must be non-empty")
        if set(self.train_seeds).intersection(self.validation_seeds):
            raise ValueError("train and validation seeds must be disjoint")
        if len(set(self.student_kinds)) != len(self.student_kinds):
            raise ValueError("student kinds must be unique")


def soft_value_targets(action_losses: torch.Tensor, temperature: float) -> torch.Tensor:
    """Convert per-action losses into a stable teacher ranking distribution."""

    if action_losses.ndim != 2 or action_losses.shape[1] < 2:
        raise ValueError("action_losses must have shape [steps, actions>=2]")
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    relative_losses = action_losses - action_losses.amin(dim=-1, keepdim=True)
    return torch.softmax(-relative_losses / temperature, dim=-1)


def listwise_soft_value_loss(
    logits: torch.Tensor, action_losses: torch.Tensor, temperature: float
) -> torch.Tensor:
    """Cross entropy from the full centralized soft-value ranking."""

    if logits.shape != action_losses.shape:
        raise ValueError("student logits and teacher action losses must have equal shape")
    targets = soft_value_targets(action_losses, temperature)
    return -(targets * torch.log_softmax(logits, dim=-1)).sum(dim=-1).mean()


def run_value_distillation(config: ValueDistillationConfig) -> dict[str, object]:
    """Train all capacity variants and evaluate task regret on held-out seeds."""

    torch.set_num_threads(1)
    train = [build_value_sequence(config, seed) for seed in config.train_seeds]
    validation = [build_value_sequence(config, seed) for seed in config.validation_seeds]
    input_size = int(train[0].features.shape[1])
    action_count = int(train[0].action_losses.shape[1])
    train_fitted_static = _train_fitted_static(
        train, validation, config.validation_seeds
    )
    results: dict[str, object] = {}
    for kind in config.student_kinds:
        torch.manual_seed(20260825 + _STUDENT_ORDER.index(kind))
        results[kind] = _train_one(
            kind,
            config,
            train,
            validation,
            input_size,
            action_count,
            train_fitted_static,
        )
    return {
        "schema": "autorole.causal-value-ranking-distillation.exploration.v1",
        "config": asdict(config),
        "feature_count": input_size,
        "action_count": action_count,
        "train_validation_seed_overlap": [],
        "train_fitted_static": train_fitted_static,
        "results": results,
    }


def build_value_sequence(
    config: ValueDistillationConfig, task_seed: int
) -> ImitationSequence:
    field_config = CausalFieldConfig(
        node_count=config.node_count,
        steps=config.steps,
        horizon=config.horizon,
        topology=config.topology,
        seed=task_seed,
        report_budget=2,
        drop_probability=config.drop_probability,
        max_retries=config.max_retries,
    )
    positions = _node_positions(config.node_count, config.topology)
    values, centers = _generate_field(field_config, positions, seed=task_seed)
    simulator = CausalMeshSimulator(
        node_count=config.node_count,
        topology=config.topology,
        seed=config.topology_seed,
        radio=RadioProfile(max_retries=config.max_retries),
        burst_loss=BurstLossConfig(
            good_drop_probability=config.drop_probability,
            bad_drop_probability=config.drop_probability,
            good_to_bad_probability=0.0,
            bad_to_good_probability=0.0,
        ),
    )
    candidates = simulator.nodes_within_hops(0, config.horizon)
    actions = tuple(combinations(candidates, 2))
    if not actions:
        raise ValueError("topology/horizon exposes fewer than two candidate reporters")
    cache = np.zeros(config.node_count, dtype=np.float64)
    known = np.zeros(config.node_count, dtype=np.float64)
    age = np.full(config.node_count, 32.0, dtype=np.float64)
    reliability = np.full(config.node_count, 1.0 - config.drop_probability)
    estimate = np.asarray((0.5, 0.5), dtype=np.float64)
    previous_estimate = estimate.copy()
    feature_rows: list[np.ndarray] = []
    label_rows: list[int] = []
    action_loss_rows: list[np.ndarray] = []
    for step in range(config.steps):
        candidate_ids = list(candidates)
        candidate_features = np.column_stack(
            (
                positions[candidate_ids],
                cache[candidate_ids] / 127.0,
                known[candidate_ids],
                np.minimum(age[candidate_ids], 32.0) / 32.0,
                reliability[candidate_ids],
            )
        ).reshape(-1)
        velocity = estimate - previous_estimate
        phase = 2.0 * math.pi * step / config.steps
        feature_rows.append(
            np.concatenate(
                (
                    candidate_features,
                    estimate,
                    velocity,
                    np.asarray((math.sin(phase), math.cos(phase))),
                )
            )
        )
        losses = np.asarray(
            [
                _localization_error(
                    _decode_position(values[step], action, positions, estimate), centers[step]
                )
                for action in actions
            ],
            dtype=np.float64,
        )
        label_rows.append(int(np.argmin(losses)))
        action_loss_rows.append(losses)
        behavior_action = actions[step % len(actions)]
        delivered: list[int] = []
        for node in behavior_action:
            route = simulator.route_payload(node, 0, payload_bytes=4, horizon=config.horizon)
            success = route.status in ("local", "delivered", "delivered_unconfirmed")
            reliability[node] = 0.8 * reliability[node] + 0.2 * float(success)
            if success:
                cache[node] = values[step, node]
                known[node] = 1.0
                age[node] = 0.0
                delivered.append(node)
        age = np.minimum(age + 1.0, 32.0)
        previous_estimate, estimate = estimate, _decode_position(
            values[step], delivered, positions, estimate
        )
    action_losses = np.stack(action_loss_rows)
    labels = np.asarray(label_rows, dtype=np.int64)
    return ImitationSequence(
        features=np.asarray(feature_rows, dtype=np.float32),
        labels=labels,
        action_losses=action_losses,
        teacher_losses=action_losses[np.arange(config.steps), labels],
    )


def train_value_student_model(
    config: ValueDistillationConfig, kind: StudentKind
) -> tuple[nn.Module, dict[str, float | int]]:
    """Fit one student and return it for causal closed-loop evaluation."""

    train = [build_value_sequence(config, seed) for seed in config.train_seeds]
    return fit_value_student_sequences(config, kind, train)


def fit_value_student_sequences(
    config: ValueDistillationConfig,
    kind: StudentKind,
    train: list[ImitationSequence],
) -> tuple[nn.Module, dict[str, float | int]]:
    """Fit one student from caller-supplied full-action value sequences."""

    if kind not in _STUDENT_ORDER:
        raise ValueError(f"unknown student kind {kind!r}")
    if not train:
        raise ValueError("train sequences must be non-empty")
    torch.set_num_threads(1)
    torch.manual_seed(20260825 + _STUDENT_ORDER.index(kind))
    input_size = int(train[0].features.shape[1])
    action_count = int(train[0].action_losses.shape[1])
    if any(
        row.features.shape[1] != input_size or row.action_losses.shape[1] != action_count
        for row in train
    ):
        raise ValueError("train sequences must share feature and action dimensions")
    model, objective = _fit_model(kind, config, train, input_size, action_count)
    return model, {
        "input_size": input_size,
        "action_count": action_count,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "final_train_listwise_objective": objective,
    }


def _make_model(kind: StudentKind, input_size: int, action_count: int) -> nn.Module:
    if kind == "contextual_small":
        return ContextualStudent(input_size, action_count, (16,))
    if kind == "contextual_current":
        return ContextualStudent(input_size, action_count, (64, 32))
    if kind == "contextual_large":
        return ContextualStudent(input_size, action_count, (128, 128, 64))
    if kind == "recurrent_current":
        return RecurrentStudent(input_size, action_count)
    raise ValueError(f"unknown student kind {kind!r}")


def _logits(model: nn.Module, sequence: ImitationSequence) -> torch.Tensor:
    features = torch.from_numpy(sequence.features)
    if isinstance(model, RecurrentStudent):
        return model(features.unsqueeze(0)).squeeze(0)
    return model(features)


def _train_one(
    kind: StudentKind,
    config: ValueDistillationConfig,
    train: list[ImitationSequence],
    validation: list[ImitationSequence],
    input_size: int,
    action_count: int,
    train_fitted_static: dict[str, object],
) -> dict[str, object]:
    model, final_train_objective = _fit_model(
        kind, config, train, input_size, action_count
    )
    per_seed = [
        _evaluate_sequence(model, sequence, seed)
        for seed, sequence in zip(config.validation_seeds, validation, strict=True)
    ]
    total_steps = sum(int(row["steps"]) for row in per_seed)

    def weighted_mean(key: str) -> float:
        return float(sum(float(row[key]) * int(row["steps"]) for row in per_seed) / total_steps)

    mean_regret = weighted_mean("mean_task_regret")
    random_regret = weighted_mean("mean_random_task_regret")
    static_loss = float(train_fitted_static["mean_task_loss"])
    static_regret = float(train_fitted_static["mean_task_regret"])
    mean_task_loss = weighted_mean("mean_task_loss")
    parameters = sum(parameter.numel() for parameter in model.parameters())
    int8_weight_bytes = sum(
        parameter.numel() for parameter in model.parameters() if parameter.ndim > 1
    )
    int32_bias_bytes = 4 * sum(
        parameter.numel() for parameter in model.parameters() if parameter.ndim == 1
    )
    return {
        "parameters": parameters,
        "estimated_int8_parameter_bytes": int8_weight_bytes + int32_bias_bytes,
        "final_train_listwise_objective": final_train_objective,
        "mean_task_loss": mean_task_loss,
        "mean_teacher_task_loss": weighted_mean("mean_teacher_task_loss"),
        "mean_task_regret": mean_regret,
        "mean_random_task_regret": random_regret,
        "regret_reduction_vs_random": (
            1.0 - mean_regret / random_regret if random_regret > 0 else 0.0
        ),
        "task_loss_improvement_vs_train_static": static_loss - mean_task_loss,
        "relative_task_loss_improvement_vs_train_static": (
            1.0 - mean_task_loss / static_loss if static_loss > 0 else 0.0
        ),
        "regret_reduction_vs_train_static": (
            1.0 - mean_regret / static_regret if static_regret > 0 else 0.0
        ),
        "teacher_top1_accuracy": weighted_mean("teacher_top1_accuracy"),
        "validation_by_seed": per_seed,
    }


def _fit_model(
    kind: StudentKind,
    config: ValueDistillationConfig,
    train: list[ImitationSequence],
    input_size: int,
    action_count: int,
) -> tuple[nn.Module, float]:
    model = _make_model(kind, input_size, action_count)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    final_train_objective = float("nan")
    model.train()
    for _ in range(config.epochs):
        optimizer.zero_grad()
        objective = torch.stack(
            [
                listwise_soft_value_loss(
                    _logits(model, sequence),
                    torch.from_numpy(sequence.action_losses).to(torch.float32),
                    config.temperature,
                )
                for sequence in train
            ]
        ).mean()
        objective.backward()
        optimizer.step()
        final_train_objective = float(objective.detach())

    model.eval()
    return model, final_train_objective


def _train_fitted_static(
    train: list[ImitationSequence],
    validation: list[ImitationSequence],
    validation_seeds: tuple[int, ...],
) -> dict[str, object]:
    train_losses = np.concatenate([row.action_losses for row in train], axis=0)
    action = int(np.argmin(np.mean(train_losses, axis=0)))
    per_seed = [
        _evaluate_fixed_action(sequence, seed, action)
        for seed, sequence in zip(validation_seeds, validation, strict=True)
    ]
    total_steps = sum(int(row["steps"]) for row in per_seed)

    def weighted_mean(key: str) -> float:
        return float(sum(float(row[key]) * int(row["steps"]) for row in per_seed) / total_steps)

    return {
        "selected_action_index": action,
        "mean_task_loss": weighted_mean("mean_task_loss"),
        "mean_teacher_task_loss": weighted_mean("mean_teacher_task_loss"),
        "mean_task_regret": weighted_mean("mean_task_regret"),
        "validation_by_seed": per_seed,
    }


@torch.no_grad()
def _evaluate_sequence(
    model: nn.Module, sequence: ImitationSequence, seed: int
) -> dict[str, float | int]:
    logits = _logits(model, sequence)
    selected = torch.argmax(logits, dim=-1).cpu().numpy()
    steps = len(selected)
    rows = np.arange(steps)
    oracle_losses = np.min(sequence.action_losses, axis=1)
    selected_losses = sequence.action_losses[rows, selected]
    random_losses = np.mean(sequence.action_losses, axis=1)
    regrets = selected_losses - oracle_losses
    return {
        "seed": seed,
        "steps": steps,
        "mean_task_loss": float(np.mean(selected_losses)),
        "mean_teacher_task_loss": float(np.mean(oracle_losses)),
        "mean_task_regret": float(np.mean(regrets)),
        "p95_task_regret": float(np.percentile(regrets, 95)),
        "mean_random_task_regret": float(np.mean(random_losses - oracle_losses)),
        "teacher_top1_accuracy": float(np.mean(selected == sequence.labels)),
    }


def _evaluate_fixed_action(
    sequence: ImitationSequence, seed: int, action: int
) -> dict[str, float | int]:
    steps = len(sequence.labels)
    oracle_losses = np.min(sequence.action_losses, axis=1)
    selected_losses = sequence.action_losses[:, action]
    regrets = selected_losses - oracle_losses
    return {
        "seed": seed,
        "steps": steps,
        "mean_task_loss": float(np.mean(selected_losses)),
        "mean_teacher_task_loss": float(np.mean(oracle_losses)),
        "mean_task_regret": float(np.mean(regrets)),
        "p95_task_regret": float(np.percentile(regrets, 95)),
    }


__all__ = [
    "ValueDistillationConfig",
    "build_value_sequence",
    "fit_value_student_sequences",
    "listwise_soft_value_loss",
    "run_value_distillation",
    "soft_value_targets",
    "train_value_student_model",
]
