"""Deterministic Q0.7 post-training proxy for causal local students.

This module intentionally stops short of an MCU parity claim.  It quantizes
weights, biases, inputs, recurrent state and intermediate activations to the
fixed signed Q0.7 grid, but evaluates affine accumulations and nonlinearities
with PyTorch.  Firmware accumulator widths, requantization order, sigmoid/tanh
LUTs and C++ kernels remain outside this exploratory proxy.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from autorole.sim import causal_student
from autorole.sim import causal_value_distillation
from autorole.sim.causal_student import (
    ContextualStudent,
    ImitationConfig,
    ImitationSequence,
    RecurrentStudent,
    StudentKind,
    build_imitation_sequence,
)
from autorole.sim.causal_value_distillation import (
    ValueDistillationConfig,
    listwise_soft_value_loss,
)


Q7_DENOMINATOR = 128
Q7_MIN = -128
Q7_MAX = 127


@dataclass
class Q7Telemetry:
    values: int = 0
    saturated: int = 0

    def observe(self, values: torch.Tensor) -> None:
        detached = values.detach()
        self.values += detached.numel()
        self.saturated += int(
            torch.count_nonzero((detached < -1.0) | (detached > Q7_MAX / Q7_DENOMINATOR))
        )

    @property
    def saturation_fraction(self) -> float:
        return self.saturated / self.values if self.values else 0.0


@dataclass(frozen=True)
class Q7ProxyConfig:
    imitation: ImitationConfig
    model_seed: int = 20260825

    def __post_init__(self) -> None:
        if self.model_seed < 0:
            raise ValueError("model_seed must be non-negative")


def quantize_q7(
    values: torch.Tensor, telemetry: Q7Telemetry | None = None
) -> torch.Tensor:
    """Return fixed Q0.7 values using deterministic half-away rounding."""

    if telemetry is not None:
        telemetry.observe(values)
    scaled = values * Q7_DENOMINATOR
    rounded = torch.sign(scaled) * torch.floor(torch.abs(scaled) + 0.5)
    return rounded.clamp(Q7_MIN, Q7_MAX) / Q7_DENOMINATOR


def _linear_q7(
    values: torch.Tensor,
    layer: nn.Linear,
    telemetry: Q7Telemetry,
) -> torch.Tensor:
    return quantize_q7(
        F.linear(
            quantize_q7(values, telemetry),
            quantize_q7(layer.weight, telemetry),
            quantize_q7(layer.bias, telemetry) if layer.bias is not None else None,
        ),
        telemetry,
    )


def contextual_logits_q7(
    model: ContextualStudent,
    features: torch.Tensor,
    telemetry: Q7Telemetry | None = None,
) -> torch.Tensor:
    """Run a contextual student with a quantization boundary after each op."""

    stats = telemetry if telemetry is not None else Q7Telemetry()
    values = quantize_q7(features, stats)
    for layer in model.network:
        if isinstance(layer, nn.Linear):
            values = _linear_q7(values, layer, stats)
        elif isinstance(layer, nn.ReLU):
            values = quantize_q7(F.relu(values), stats)
        else:  # pragma: no cover - guards future architecture drift
            raise TypeError(f"unsupported contextual Q7 layer: {type(layer).__name__}")
    return values


def recurrent_logits_q7(
    model: RecurrentStudent,
    features: torch.Tensor,
    telemetry: Q7Telemetry | None = None,
) -> torch.Tensor:
    """Run PyTorch-GRU equations with fixed Q0.7 state and activations."""

    if features.ndim != 2:
        raise ValueError("recurrent Q7 proxy expects [steps, features]")
    stats = telemetry if telemetry is not None else Q7Telemetry()
    gru = model.recurrent
    if gru.num_layers != 1 or gru.bidirectional:
        raise ValueError("Q7 proxy supports one unidirectional GRU layer")
    hidden = torch.zeros(
        gru.hidden_size,
        dtype=features.dtype,
        device=features.device,
    )
    outputs: list[torch.Tensor] = []
    for row in features:
        input_terms = quantize_q7(
            F.linear(
                quantize_q7(row, stats),
                quantize_q7(gru.weight_ih_l0, stats),
                quantize_q7(gru.bias_ih_l0, stats),
            ),
            stats,
        )
        hidden_terms = quantize_q7(
            F.linear(
                hidden,
                quantize_q7(gru.weight_hh_l0, stats),
                quantize_q7(gru.bias_hh_l0, stats),
            ),
            stats,
        )
        input_reset, input_update, input_new = input_terms.chunk(3)
        hidden_reset, hidden_update, hidden_new = hidden_terms.chunk(3)
        reset = quantize_q7(
            torch.sigmoid(quantize_q7(input_reset + hidden_reset, stats)), stats
        )
        update = quantize_q7(
            torch.sigmoid(quantize_q7(input_update + hidden_update, stats)), stats
        )
        candidate = quantize_q7(
            torch.tanh(
                quantize_q7(
                    input_new + quantize_q7(reset * hidden_new, stats), stats
                )
            ),
            stats,
        )
        hidden = quantize_q7(
            quantize_q7((1.0 - update) * candidate, stats)
            + quantize_q7(update * hidden, stats),
            stats,
        )
        outputs.append(_linear_q7(hidden, model.output, stats))
    return torch.stack(outputs)


def student_logits_q7(
    model: nn.Module,
    sequence: ImitationSequence,
    telemetry: Q7Telemetry | None = None,
) -> torch.Tensor:
    features = torch.from_numpy(sequence.features)
    if isinstance(model, ContextualStudent):
        return contextual_logits_q7(model, features, telemetry)
    if isinstance(model, RecurrentStudent):
        return recurrent_logits_q7(model, features, telemetry)
    raise TypeError(f"unsupported Q7 student: {type(model).__name__}")


def _float_logits(model: nn.Module, sequence: ImitationSequence) -> torch.Tensor:
    features = torch.from_numpy(sequence.features)
    if isinstance(model, RecurrentStudent):
        return model(features.unsqueeze(0)).squeeze(0)
    return model(features)


def _train_model(
    kind: StudentKind,
    config: Q7ProxyConfig,
    train: list[ImitationSequence],
    input_size: int,
    action_count: int,
) -> nn.Module:
    kind_offset = {
        "contextual_small": 11,
        "contextual_current": 23,
        "contextual_large": 37,
        "recurrent_current": 53,
    }[kind]
    torch.manual_seed(config.model_seed + kind_offset)
    model = causal_student._make_model(kind, input_size, action_count)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.imitation.learning_rate)
    for _ in range(config.imitation.epochs):
        optimizer.zero_grad()
        loss = torch.stack(
            [
                F.cross_entropy(_float_logits(model, sequence), torch.from_numpy(sequence.labels))
                for sequence in train
            ]
        ).mean()
        loss.backward()
        optimizer.step()
    model.eval()
    return model


def _evaluate_model(
    model: nn.Module,
    validation: list[ImitationSequence],
) -> dict[str, float | int]:
    float_logits: list[np.ndarray] = []
    q7_logits: list[np.ndarray] = []
    float_actions: list[np.ndarray] = []
    q7_actions: list[np.ndarray] = []
    telemetry = Q7Telemetry()
    with torch.no_grad():
        for sequence in validation:
            float_row = _float_logits(model, sequence).cpu().numpy()
            q7_row = student_logits_q7(model, sequence, telemetry).cpu().numpy()
            float_logits.append(float_row)
            q7_logits.append(q7_row)
            float_actions.append(np.argmax(float_row, axis=-1))
            q7_actions.append(np.argmax(q7_row, axis=-1))

    float_task_rows: list[np.ndarray] = []
    q7_task_rows: list[np.ndarray] = []
    teacher_rows: list[np.ndarray] = []
    teacher_labels: list[np.ndarray] = []
    for sequence, float_action, q7_action in zip(
        validation, float_actions, q7_actions, strict=True
    ):
        indices = np.arange(len(sequence.labels))
        float_task_rows.append(sequence.action_losses[indices, float_action])
        q7_task_rows.append(sequence.action_losses[indices, q7_action])
        teacher_rows.append(sequence.teacher_losses)
        teacher_labels.append(sequence.labels)

    float_task = np.concatenate(float_task_rows)
    q7_task = np.concatenate(q7_task_rows)
    teacher_task = np.concatenate(teacher_rows)
    float_action = np.concatenate(float_actions)
    q7_action = np.concatenate(q7_actions)
    labels = np.concatenate(teacher_labels)
    float_logit_values = np.concatenate(float_logits)
    q7_logit_values = np.concatenate(q7_logits)
    logit_delta = q7_logit_values - float_logit_values
    task_delta = q7_task - float_task
    parameter_values = torch.cat(
        [parameter.detach().reshape(-1) for parameter in model.parameters()]
    )
    parameter_saturation = float(
        torch.count_nonzero(
            (parameter_values < -1.0)
            | (parameter_values > Q7_MAX / Q7_DENOMINATOR)
        ).item()
        / parameter_values.numel()
    )
    return {
        "parameters": parameter_values.numel(),
        "validation_steps": len(labels),
        "parameter_saturation_fraction": parameter_saturation,
        "observed_q7_value_saturation_fraction": telemetry.saturation_fraction,
        "mean_absolute_logit_delta": float(np.mean(np.abs(logit_delta))),
        "max_absolute_logit_delta": float(np.max(np.abs(logit_delta))),
        "float_logits_outside_q7_range_fraction": float(
            np.mean(
                (float_logit_values < -1.0)
                | (float_logit_values > Q7_MAX / Q7_DENOMINATOR)
            )
        ),
        "q7_logits_at_storage_endpoint_fraction": float(
            np.mean(
                (q7_logit_values == -1.0)
                | (q7_logit_values == Q7_MAX / Q7_DENOMINATOR)
            )
        ),
        "action_agreement": float(np.mean(float_action == q7_action)),
        "float_unique_actions": int(np.unique(float_action).size),
        "q7_unique_actions": int(np.unique(q7_action).size),
        "float_teacher_top1_accuracy": float(np.mean(float_action == labels)),
        "q7_teacher_top1_accuracy": float(np.mean(q7_action == labels)),
        "float_mean_task_error": float(np.mean(float_task)),
        "q7_mean_task_error": float(np.mean(q7_task)),
        "teacher_mean_task_error": float(np.mean(teacher_task)),
        "q7_minus_float_task_regret": float(np.mean(task_delta)),
        "q7_positive_task_regret_fraction": float(np.mean(task_delta > 0.0)),
        "q7_worst_step_task_regret": float(np.max(task_delta)),
        "float_teacher_gap": float(np.mean(float_task - teacher_task)),
        "q7_teacher_gap": float(np.mean(q7_task - teacher_task)),
    }


def run_q7_proxy_sweep(config: Q7ProxyConfig) -> dict[str, object]:
    """Train float students once, then compare float and Q7-proxy inference."""

    torch.set_num_threads(1)
    imitation = config.imitation
    train = [build_imitation_sequence(imitation, seed) for seed in imitation.train_seeds]
    validation = [
        build_imitation_sequence(imitation, seed) for seed in imitation.validation_seeds
    ]
    input_size = train[0].features.shape[1]
    action_count = train[0].action_losses.shape[1]
    results: dict[str, dict[str, float | int]] = {}
    for kind in imitation.student_kinds:
        model = _train_model(kind, config, train, input_size, action_count)
        results[kind] = _evaluate_model(model, validation)
    return {
        "schema": "autorole.causal-student-q7-ptq-proxy.exploration.v1",
        "evidence_boundary": (
            "Python fixed-Q0.7 post-training proxy only; not MCU/C++ parity, integer "
            "accumulator parity, nonlinear-LUT parity, latency, memory, or energy evidence; "
            "the fixed random-connected graph is a quantization-mechanism smoke, not "
            "cross-topology or promising-route performance evidence."
        ),
        "quantization": {
            "format": "signed_fixed_Q0.7",
            "rounding": "half_away_from_zero",
            "storage_range": [Q7_MIN, Q7_MAX],
            "scale": 1.0 / Q7_DENOMINATOR,
            "boundaries": "weights_biases_inputs_hidden_and_intermediate_activations",
        },
        "config": asdict(config),
        "feature_count": input_size,
        "action_count": action_count,
        "results": results,
    }


def _train_value_model(
    kind: StudentKind,
    config: ValueDistillationConfig,
    train: list[ImitationSequence],
    input_size: int,
    action_count: int,
) -> tuple[nn.Module, float]:
    seed_offset = {
        "contextual_small": 0,
        "contextual_current": 1,
        "contextual_large": 2,
        "recurrent_current": 3,
    }[kind]
    torch.manual_seed(20260825 + seed_offset)
    model = causal_value_distillation._make_model(kind, input_size, action_count)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    final_objective = float("nan")
    model.train()
    for _ in range(config.epochs):
        optimizer.zero_grad()
        objective = torch.stack(
            [
                listwise_soft_value_loss(
                    _float_logits(model, sequence),
                    torch.from_numpy(sequence.action_losses).to(torch.float32),
                    config.temperature,
                )
                for sequence in train
            ]
        ).mean()
        objective.backward()
        optimizer.step()
        final_objective = float(objective.detach())
    model.eval()
    return model, final_objective


def run_value_q7_proxy_sweep(config: ValueDistillationConfig) -> dict[str, object]:
    """Compare float and Q0.7 inference for the retained value-ranking students."""

    torch.set_num_threads(1)
    train = [
        causal_value_distillation.build_value_sequence(config, seed)
        for seed in config.train_seeds
    ]
    validation = [
        causal_value_distillation.build_value_sequence(config, seed)
        for seed in config.validation_seeds
    ]
    input_size = int(train[0].features.shape[1])
    action_count = int(train[0].action_losses.shape[1])
    train_static = causal_value_distillation._train_fitted_static(
        train, validation, config.validation_seeds
    )
    static_loss = float(train_static["mean_task_loss"])
    static_regret = float(train_static["mean_task_regret"])
    results: dict[str, dict[str, float | int]] = {}
    for kind in config.student_kinds:
        model, final_objective = _train_value_model(
            kind, config, train, input_size, action_count
        )
        row = _evaluate_model(model, validation)
        float_regret = float(row["float_teacher_gap"])
        q7_regret = float(row["q7_teacher_gap"])
        row.update(
            {
                "final_train_listwise_objective": final_objective,
                "float_task_loss_improvement_vs_train_static": (
                    static_loss - float(row["float_mean_task_error"])
                ),
                "q7_task_loss_improvement_vs_train_static": (
                    static_loss - float(row["q7_mean_task_error"])
                ),
                "float_regret_reduction_vs_train_static": (
                    1.0 - float_regret / static_regret if static_regret > 0 else 0.0
                ),
                "q7_regret_reduction_vs_train_static": (
                    1.0 - q7_regret / static_regret if static_regret > 0 else 0.0
                ),
                "q7_minus_float_regret_capture": (
                    (1.0 - q7_regret / static_regret)
                    - (1.0 - float_regret / static_regret)
                    if static_regret > 0
                    else 0.0
                ),
            }
        )
        results[kind] = row
    return {
        "schema": "autorole.causal-value-student-q7-ptq-proxy.exploration.v1",
        "evidence_boundary": (
            "Python fixed-Q0.7 post-training proxy only; not MCU/C++ parity, integer "
            "accumulator parity, nonlinear-LUT parity, latency, memory, or energy evidence."
        ),
        "quantization": {
            "format": "signed_fixed_Q0.7",
            "rounding": "half_away_from_zero",
            "storage_range": [Q7_MIN, Q7_MAX],
            "scale": 1.0 / Q7_DENOMINATOR,
            "boundaries": "weights_biases_inputs_hidden_and_intermediate_activations",
        },
        "config": asdict(config),
        "feature_count": input_size,
        "action_count": action_count,
        "train_fitted_static": train_static,
        "results": results,
    }


__all__ = [
    "Q7ProxyConfig",
    "Q7Telemetry",
    "contextual_logits_q7",
    "quantize_q7",
    "recurrent_logits_q7",
    "run_q7_proxy_sweep",
    "run_value_q7_proxy_sweep",
    "student_logits_q7",
]
