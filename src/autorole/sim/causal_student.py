"""Centralized-teacher to legal-local-student capacity experiment.

The teacher labels reporter pairs with current global field information.  A
student never receives that information: it sees only previously delivered
report cache entries, their ages, ACK-derived reliability, and its own prior
position estimate.  This makes imitation failure interpretable as an
information/history/model limitation instead of silently leaking the teacher.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import combinations
import math
from typing import Literal

import numpy as np
import torch
from torch import nn

from autorole.sim.causal_field_benchmark import (
    CausalFieldConfig,
    _decode_position,
    _generate_field,
    _localization_error,
    _node_positions,
)
from autorole.sim.causal_mesh import CausalMeshSimulator
from autorole.sim.event_network import BurstLossConfig, RadioProfile


StudentKind = Literal[
    "contextual_small",
    "contextual_current",
    "contextual_large",
    "recurrent_current",
]


@dataclass(frozen=True)
class ImitationConfig:
    node_count: int = 20
    horizon: int = 3
    topology: str = "ring"
    topology_seed: int | None = None
    steps: int = 96
    train_seeds: tuple[int, ...] = (7, 13, 23, 31)
    validation_seeds: tuple[int, ...] = (41, 47)
    epochs: int = 80
    learning_rate: float = 0.003
    drop_probability: float = 0.08
    max_retries: int = 2
    student_kinds: tuple[StudentKind, ...] = (
        "contextual_small",
        "contextual_current",
        "contextual_large",
        "recurrent_current",
    )

    def __post_init__(self) -> None:
        if self.node_count < 5 or self.horizon not in (1, 2, 3):
            raise ValueError("student experiment needs node_count>=5 and H in {1,2,3}")
        if self.topology not in ("line", "ring", "random_connected"):
            raise ValueError("student topology must be line/ring/random_connected")
        if self.topology_seed is not None and self.topology_seed < 0:
            raise ValueError("topology_seed must be non-negative or None")
        if self.steps < 8 or self.epochs < 1 or self.learning_rate <= 0:
            raise ValueError("steps/epochs/learning_rate must be positive")
        if not self.train_seeds or not self.validation_seeds:
            raise ValueError("train and validation seeds must be non-empty")
        if set(self.train_seeds).intersection(self.validation_seeds):
            raise ValueError("train and validation seeds must be disjoint")


@dataclass(frozen=True)
class ImitationSequence:
    features: np.ndarray
    labels: np.ndarray
    action_losses: np.ndarray
    teacher_losses: np.ndarray


class ContextualStudent(nn.Module):
    def __init__(self, input_size: int, action_count: int, widths: tuple[int, ...]) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        previous = input_size
        for width in widths:
            layers.extend((nn.Linear(previous, width), nn.ReLU()))
            previous = width
        layers.append(nn.Linear(previous, action_count))
        self.network = nn.Sequential(*layers)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.network(values)


class RecurrentStudent(nn.Module):
    def __init__(self, input_size: int, action_count: int, hidden_size: int = 48) -> None:
        super().__init__()
        self.recurrent = nn.GRU(input_size, hidden_size, batch_first=True)
        self.output = nn.Linear(hidden_size, action_count)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        hidden, _ = self.recurrent(values)
        return self.output(hidden)


def build_imitation_sequence(config: ImitationConfig, seed: int) -> ImitationSequence:
    field_config = CausalFieldConfig(
        node_count=config.node_count,
        steps=config.steps,
        horizon=config.horizon,
        topology=config.topology,
        seed=seed,
        report_budget=2,
        drop_probability=config.drop_probability,
        max_retries=config.max_retries,
    )
    positions = _node_positions(config.node_count, config.topology)
    values, centers = _generate_field(field_config, positions, seed=seed)
    simulator = CausalMeshSimulator(
        node_count=config.node_count,
        topology=config.topology,
        seed=seed if config.topology_seed is None else config.topology_seed,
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
        candidate_features = np.column_stack(
            (
                positions[list(candidates)],
                cache[list(candidates)] / 127.0,
                known[list(candidates)],
                np.minimum(age[list(candidates)], 32.0) / 32.0,
                reliability[list(candidates)],
            )
        ).reshape(-1)
        velocity = estimate - previous_estimate
        phase = 2.0 * math.pi * step / max(config.steps, 1)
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
        label = int(np.argmin(losses))
        label_rows.append(label)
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


def run_capacity_sweep(config: ImitationConfig) -> dict[str, object]:
    torch.set_num_threads(1)
    torch.manual_seed(20260825)
    train = [build_imitation_sequence(config, seed) for seed in config.train_seeds]
    validation = [build_imitation_sequence(config, seed) for seed in config.validation_seeds]
    input_size = train[0].features.shape[1]
    action_count = train[0].action_losses.shape[1]
    results = {
        kind: _train_one(kind, config, train, validation, input_size, action_count)
        for kind in config.student_kinds
    }
    return {
        "schema": "autorole.causal-teacher-student-capacity.exploration.v1",
        "config": asdict(config),
        "feature_count": input_size,
        "action_count": action_count,
        "results": results,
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
    config: ImitationConfig,
    train: list[ImitationSequence],
    validation: list[ImitationSequence],
    input_size: int,
    action_count: int,
) -> dict[str, float | int]:
    model = _make_model(kind, input_size, action_count)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    for _ in range(config.epochs):
        optimizer.zero_grad()
        loss = torch.stack(
            [nn.functional.cross_entropy(_logits(model, row), torch.from_numpy(row.labels)) for row in train]
        ).mean()
        loss.backward()
        optimizer.step()
    model.eval()
    predictions = [torch.argmax(_logits(model, row), dim=-1).numpy() for row in validation]
    total = sum(len(row.labels) for row in validation)
    correct = sum(int(np.sum(pred == row.labels)) for pred, row in zip(predictions, validation))
    student_loss = float(
        np.mean(
            [
                row.action_losses[np.arange(len(pred)), pred]
                for pred, row in zip(predictions, validation)
            ]
        )
    )
    teacher_loss = float(np.mean([row.teacher_losses for row in validation]))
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
        "teacher_top1_accuracy": correct / total,
        "mean_localization_error": student_loss,
        "teacher_mean_localization_error": teacher_loss,
        "teacher_gap": student_loss - teacher_loss,
    }


__all__ = [
    "ContextualStudent",
    "ImitationConfig",
    "ImitationSequence",
    "RecurrentStudent",
    "build_imitation_sequence",
    "run_capacity_sweep",
]
