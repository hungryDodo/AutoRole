"""Nested-LOSO prefix-conditioned risk models for Daphnet responsibility."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from itertools import combinations
from typing import Any, Mapping

import numpy as np
import torch
from torch import nn

from autorole.data.daphnet import DaphnetData, DaphnetEpochs
from autorole.train.daphnet_responsibility_persistence import (
    SITE_ACTIONS,
    _nested_static_action,
    _predictions_and_weights,
)
from autorole.train.daphnet_temporal_allocation import (
    NODE_NAMES,
    _control_schedules,
    build_blocks,
    extract_features,
)
from autorole.train.daphnet_within_block_prefix import (
    build_prefix_oracle_epoch_actions,
    epoch_schedule_metrics,
)


@dataclass(frozen=True)
class RiskSequence:
    segment_id: int
    features: np.ndarray
    targets: np.ndarray
    block_indices: np.ndarray


@dataclass(frozen=True)
class RiskModelBundle:
    kind: str
    model: nn.Module
    feature_mean: np.ndarray
    feature_scale: np.ndarray
    target_mean: np.ndarray
    target_scale: np.ndarray
    parameter_count: int
    final_train_loss: float


class DirectRiskModel(nn.Module):
    def __init__(self, input_dim: int, hidden: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.Tanh(), nn.Linear(hidden, len(SITE_ACTIONS)))

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.network(values)


class RecurrentRiskModel(nn.Module):
    def __init__(self, input_dim: int, hidden: int) -> None:
        super().__init__()
        self.recurrent = nn.GRU(input_dim, hidden, batch_first=True)
        self.output = nn.Linear(hidden, len(SITE_ACTIONS))

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        hidden, _ = self.recurrent(values)
        return self.output(hidden)


def validate_prefix_teacher_config(value: Mapping[str, Any]) -> dict[str, Any]:
    config = dict(value)
    if config.get("schema") != "autorole.daphnet-prefix-conditioned-teacher.v1":
        raise ValueError("Daphnet prefix-teacher schema mismatch")
    data = config.get("data")
    cut = config.get("information_cut")
    models = config.get("models")
    gate = config.get("gate")
    if not all(isinstance(section, Mapping) for section in (data, cut, models, gate)):
        raise ValueError("Daphnet prefix-teacher sections are incomplete")
    if tuple(data.get("opened_subjects", ())) != (1, 2, 3, 4, 5, 6):
        raise ValueError("Daphnet prefix-teacher subject roster changed")
    if tuple(data.get("reserved_subjects", ())) != (7, 8, 9, 10):
        raise ValueError("Daphnet prefix-teacher reserved roster changed")
    if (data.get("epoch_samples"), data.get("active_samples"), data.get("block_epochs")) != (64, 16, 4):
        raise ValueError("Daphnet prefix-teacher timing changed")
    expected_inputs = [
        "current_prefix_all_node_sentinel", "current_prefix_paid_probe_rich",
        "current_prefix_decoder_probability", "public_block_position",
    ]
    if (
        cut.get("prefix_site") != "nested_outer_train_static_site"
        or (cut.get("prefix_epochs"), cut.get("remainder_epochs")) != (1, 3)
        or cut.get("input_features") != expected_inputs
        or cut.get("train_targets") != "inner_loso_remainder_counterfactual_site_risk"
        or not cut.get("segment_reset") or not cut.get("no_subject_identity")
    ):
        raise ValueError("Daphnet prefix-teacher information cut changed")
    expected_models = {
        "direct_hidden": 52,
        "recurrent_hidden": 16,
        "train_epochs": 160,
        "learning_rate": 0.003,
        "weight_decay": 0.0001,
        "regret_weight": 2.0,
        "seeds": [31627, 31643, 31649],
        "maximum_parameter_ratio": 1.05,
        "no_hyperparameter_sweep": True,
    }
    if dict(models) != expected_models:
        raise ValueError("Daphnet prefix-teacher model budget changed")
    if gate.get("minimum_task_subject_wins") != 5 or gate.get("minimum_recurrent_subject_wins") != 5:
        raise ValueError("Daphnet prefix-teacher subject gate changed")
    return config


def build_paid_prefix_features(
    mode_features, blocks, held_blocks: np.ndarray, prefix_action: int,
    predictions: np.ndarray,
) -> np.ndarray:
    if prefix_action not in SITE_ACTIONS:
        raise ValueError("Daphnet prefix-teacher probe action is invalid")
    site = SITE_ACTIONS.index(prefix_action)
    rows = blocks.epoch_indices[held_blocks, 0]
    position = blocks.block_in_segment[held_blocks].astype(np.float64)
    position_features = np.stack((
        np.minimum(position, 31.0) / 31.0,
        (position == 0).astype(np.float64),
    ), axis=1)
    return np.concatenate((
        mode_features.sentinel[rows].astype(np.float64),
        mode_features.rich[rows, site].astype(np.float64),
        predictions[rows, prefix_action, None].astype(np.float64),
        position_features,
    ), axis=1).astype(np.float32)


def build_remainder_risk_targets(
    mode_features, blocks, held_blocks: np.ndarray,
    predictions: np.ndarray, weights: np.ndarray,
) -> np.ndarray:
    targets = np.empty((len(held_blocks), len(SITE_ACTIONS)), dtype=np.float64)
    for local, block in enumerate(held_blocks.tolist()):
        rows = blocks.epoch_indices[block][1:]
        denominator = float(np.sum(weights[rows], dtype=np.float64))
        for site, action in enumerate(SITE_ACTIONS):
            targets[local, site] = float(np.sum(
                weights[rows] * np.square(
                    predictions[rows, action] - mode_features.labels[rows]),
                dtype=np.float64,
            ) / denominator)
    return targets.astype(np.float32)


def split_risk_sequences(
    features: np.ndarray, targets: np.ndarray, held_blocks: np.ndarray, blocks,
) -> list[RiskSequence]:
    if features.shape[0] != len(held_blocks) or targets.shape != (len(held_blocks), 3):
        raise ValueError("Daphnet prefix-teacher arrays are misaligned")
    result = []
    segments = blocks.segment_ids[held_blocks]
    for segment in dict.fromkeys(int(value) for value in segments.tolist()):
        local = np.flatnonzero(segments == segment)
        result.append(RiskSequence(
            segment, features[local], targets[local], held_blocks[local]))
    return result


def _padded_training_tensors(
    sequences: list[RiskSequence], feature_mean: np.ndarray, feature_scale: np.ndarray,
    target_mean: np.ndarray, target_scale: np.ndarray,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    maximum = max(len(sequence.features) for sequence in sequences)
    x = np.zeros((len(sequences), maximum, len(feature_mean)), dtype=np.float32)
    y = np.zeros((len(sequences), maximum, len(target_mean)), dtype=np.float32)
    mask = np.zeros((len(sequences), maximum), dtype=np.float32)
    importance = np.ones((len(sequences), maximum), dtype=np.float32)
    spans = np.concatenate([
        sequence.targets.max(axis=1) - sequence.targets.min(axis=1) for sequence in sequences])
    scale = max(float(np.median(spans[spans > 1e-8])) if np.any(spans > 1e-8) else 1.0, 1e-8)
    for index, sequence in enumerate(sequences):
        count = len(sequence.features)
        x[index, :count] = (sequence.features - feature_mean) / feature_scale
        y[index, :count] = (sequence.targets - target_mean) / target_scale
        mask[index, :count] = 1.0
        importance[index, :count] += 2.0 * np.clip(
            (sequence.targets.max(axis=1) - sequence.targets.min(axis=1)) / scale, 0.0, 5.0)
    return tuple(torch.from_numpy(value) for value in (x, y, mask, importance))  # type: ignore[return-value]


def train_risk_model(
    sequences: list[RiskSequence], *, kind: str, direct_hidden: int,
    recurrent_hidden: int, epochs: int, learning_rate: float,
    weight_decay: float, seed: int,
) -> RiskModelBundle:
    if kind not in ("direct", "recurrent") or not sequences:
        raise ValueError("Daphnet prefix-teacher model request is invalid")
    all_features = np.concatenate([sequence.features for sequence in sequences]).astype(np.float32)
    all_targets = np.concatenate([sequence.targets for sequence in sequences]).astype(np.float32)
    feature_mean = all_features.mean(axis=0)
    feature_scale = all_features.std(axis=0)
    feature_scale[feature_scale < 1e-6] = 1.0
    target_mean = all_targets.mean(axis=0)
    target_scale = all_targets.std(axis=0)
    target_scale[target_scale < 1e-6] = 1.0
    x, y, mask, importance = _padded_training_tensors(
        sequences, feature_mean, feature_scale, target_mean, target_scale)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    if kind == "direct":
        model: nn.Module = DirectRiskModel(x.shape[-1], direct_hidden)
    else:
        model = RecurrentRiskModel(x.shape[-1], recurrent_hidden)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    final_loss = 0.0
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        prediction = model(x)
        per_row = torch.mean(torch.square(prediction - y), dim=2)
        loss = torch.sum(per_row * mask * importance) / torch.sum(mask * importance)
        loss.backward()
        optimizer.step()
        final_loss = float(loss.detach())
    return RiskModelBundle(
        kind=kind,
        model=model.eval(),
        feature_mean=feature_mean,
        feature_scale=feature_scale,
        target_mean=target_mean,
        target_scale=target_scale,
        parameter_count=sum(parameter.numel() for parameter in model.parameters()),
        final_train_loss=final_loss,
    )


def predict_risk_sequences(
    bundle: RiskModelBundle, sequences: list[RiskSequence],
) -> np.ndarray:
    rows = []
    with torch.no_grad():
        for sequence in sequences:
            normalized = (sequence.features - bundle.feature_mean) / bundle.feature_scale
            values = torch.from_numpy(normalized.astype(np.float32))[None]
            prediction = bundle.model(values)[0].numpy()
            rows.append(prediction * bundle.target_scale + bundle.target_mean)
    return np.concatenate(rows).astype(np.float64)


def parameter_budget(input_dim: int, direct_hidden: int, recurrent_hidden: int) -> dict[str, Any]:
    direct = DirectRiskModel(input_dim, direct_hidden)
    recurrent = RecurrentRiskModel(input_dim, recurrent_hidden)
    counts = {
        "direct": sum(parameter.numel() for parameter in direct.parameters()),
        "recurrent": sum(parameter.numel() for parameter in recurrent.parameters()),
    }
    counts["ratio"] = max(counts.values()) / min(counts.values())
    return counts


def _subject_sequences(
    subject: int, decoder_subjects: tuple[int, ...], prefix_action: int,
    mode_features, epochs, blocks, ridge: float,
) -> tuple[list[RiskSequence], np.ndarray, np.ndarray, np.ndarray]:
    train = np.flatnonzero(np.isin(epochs.subjects, decoder_subjects))
    predictions, weights = _predictions_and_weights(mode_features, train, ridge)
    held_blocks = np.flatnonzero(blocks.subjects == subject)
    inputs = build_paid_prefix_features(
        mode_features, blocks, held_blocks, prefix_action, predictions)
    targets = build_remainder_risk_targets(
        mode_features, blocks, held_blocks, predictions, weights)
    return split_risk_sequences(inputs, targets, held_blocks, blocks), predictions, weights, held_blocks


def _epoch_actions(prefix_action: int, remainder_actions: np.ndarray) -> np.ndarray:
    values = np.empty((len(remainder_actions), 4), dtype=np.int8)
    values[:, 0] = prefix_action
    values[:, 1:] = remainder_actions[:, None]
    return values.reshape(-1)


def run_prefix_conditioned_teacher(
    data: DaphnetData, epochs: DaphnetEpochs, config: Mapping[str, Any],
) -> dict[str, Any]:
    config = validate_prefix_teacher_config(config)
    mode_features = extract_features(data, epochs)
    blocks = build_blocks(epochs)
    ridge = float(config["decoder"]["ridge"])
    model_config = config["models"]
    budget = parameter_budget(
        len(mode_features.sentinel[0]) + len(mode_features.rich[0, 0]) + 3,
        int(model_config["direct_hidden"]), int(model_config["recurrent_hidden"]))
    if budget["ratio"] > float(model_config["maximum_parameter_ratio"]):
        raise ValueError(f"Daphnet prefix-teacher parameter budget changed: {budget}")
    subject_rows = []
    action_roster: dict[tuple[int, str, int], np.ndarray] = {}
    for held in range(1, 7):
        outer = tuple(subject for subject in range(1, 7) if subject != held)
        prefix_action = _nested_static_action(held, mode_features, epochs, blocks, ridge)
        train_sequences: list[RiskSequence] = []
        for teacher in outer:
            decoder_subjects = tuple(subject for subject in outer if subject != teacher)
            sequences, _, _, _ = _subject_sequences(
                teacher, decoder_subjects, prefix_action,
                mode_features, epochs, blocks, ridge)
            train_sequences.extend(sequences)
        held_sequences, predictions, weights, held_blocks = _subject_sequences(
            held, outer, prefix_action, mode_features, epochs, blocks, ridge)
        controls = _control_schedules(blocks, held_blocks)
        control_rows = {
            name: epoch_schedule_metrics(
                np.repeat(schedule, 4), held_blocks, blocks,
                predictions, mode_features.labels, weights)
            for name, schedule in controls.items()
        }
        reference_name = min(control_rows, key=lambda name: (control_rows[name]["loss"], name))
        reference = control_rows[reference_name]
        target_rows = np.concatenate([sequence.targets for sequence in held_sequences])
        oracle_epoch, oracle_actions = build_prefix_oracle_epoch_actions(
            target_rows, prefix_action)
        oracle = epoch_schedule_metrics(
            oracle_epoch, held_blocks, blocks, predictions, mode_features.labels, weights)
        static = epoch_schedule_metrics(
            np.full(len(held_blocks) * 4, prefix_action, dtype=np.int8),
            held_blocks, blocks, predictions, mode_features.labels, weights)
        runs = []
        for seed in model_config["seeds"]:
            for kind in ("direct", "recurrent"):
                bundle = train_risk_model(
                    train_sequences,
                    kind=kind,
                    direct_hidden=int(model_config["direct_hidden"]),
                    recurrent_hidden=int(model_config["recurrent_hidden"]),
                    epochs=int(model_config["train_epochs"]),
                    learning_rate=float(model_config["learning_rate"]),
                    weight_decay=float(model_config["weight_decay"]),
                    seed=int(seed),
                )
                predicted_risk = predict_risk_sequences(bundle, held_sequences)
                selected = np.asarray([
                    SITE_ACTIONS[int(index)] for index in np.argmin(predicted_risk, axis=1)
                ], dtype=np.int8)
                epoch_actions = _epoch_actions(prefix_action, selected)
                metrics = epoch_schedule_metrics(
                    epoch_actions, held_blocks, blocks,
                    predictions, mode_features.labels, weights)
                regret = target_rows[np.arange(len(target_rows)), [SITE_ACTIONS.index(int(a)) for a in selected]] - np.min(target_rows, axis=1)
                action_roster[(held, kind, int(seed))] = selected
                runs.append({
                    "arm": kind,
                    "seed": int(seed),
                    "metrics": metrics,
                    "relative_gain": (
                        float(reference["loss"]) - float(metrics["loss"]))
                        / float(reference["loss"]),
                    "best_site_accuracy": float(np.mean(selected == oracle_actions)),
                    "mean_remainder_regret": float(np.mean(regret)),
                    "parameter_count": bundle.parameter_count,
                    "final_train_loss": bundle.final_train_loss,
                    "action_counts": {
                        NODE_NAMES[index]: int(np.count_nonzero(selected == action))
                        for index, action in enumerate(SITE_ACTIONS)
                    },
                    "schedule_sha256": hashlib.sha256(epoch_actions.tobytes()).hexdigest(),
                })
        subject_rows.append({
            "held_subject": held,
            "blocks": len(held_blocks),
            "prefix_site": NODE_NAMES[SITE_ACTIONS.index(prefix_action)],
            "reference_arm": reference_name,
            "reference": reference,
            "nested_static_site": static,
            "prefix_remainder_site_oracle": oracle,
            "runs": runs,
        })

    aggregates = {}
    subject_arm_losses: dict[str, list[float]] = {}
    for kind in ("direct", "recurrent"):
        means = []
        for row in subject_rows:
            losses = [run["metrics"]["loss"] for run in row["runs"] if run["arm"] == kind]
            means.append(float(np.mean(losses)))
        subject_arm_losses[kind] = means
        reference_loss = float(np.mean([row["reference"]["loss"] for row in subject_rows]))
        loss = float(np.mean(means))
        disagreements = []
        for held in range(1, 7):
            schedules = [
                action_roster[(held, kind, int(seed))] for seed in model_config["seeds"]]
            disagreements.extend(float(np.mean(left != right)) for left, right in combinations(schedules, 2))
        aggregates[kind] = {
            "loss": loss,
            "relative_gain": (reference_loss - loss) / reference_loss,
            "subject_wins": sum(
                value < subject_rows[index]["reference"]["loss"]
                for index, value in enumerate(means)),
            "mean_seed_action_disagreement": float(np.mean(disagreements)),
            "best_site_accuracy": float(np.mean([
                run["best_site_accuracy"] for row in subject_rows for run in row["runs"]
                if run["arm"] == kind])),
            "mean_remainder_regret": float(np.mean([
                run["mean_remainder_regret"] for row in subject_rows for run in row["runs"]
                if run["arm"] == kind])),
        }
    reference_loss = float(np.mean([row["reference"]["loss"] for row in subject_rows]))
    oracle_loss = float(np.mean([
        row["prefix_remainder_site_oracle"]["loss"] for row in subject_rows]))
    recurrent_gain = (aggregates["direct"]["loss"] - aggregates["recurrent"]["loss"]) / aggregates["direct"]["loss"]
    recurrent_wins = sum(
        recurrent < direct for direct, recurrent in zip(
            subject_arm_losses["direct"], subject_arm_losses["recurrent"], strict=True))
    exact_work = all(
        run["metrics"]["high_rate_site_epochs"] == row["blocks"] * 4
        for row in subject_rows for run in row["runs"])
    prior = config["prior_evidence"]["prefix_opportunity"]
    tolerance = float(config["gate"]["require_prior_reproduction_tolerance"])
    reproduction = {
        "reference_loss_difference": reference_loss - float(prior["expected_reference_loss"]),
        "prefix_oracle_loss_difference": oracle_loss - float(prior["expected_prefix_oracle_loss"]),
    }
    reproduction["passed"] = all(abs(value) <= tolerance for value in reproduction.values())
    task_checks = {
        kind: {
            "relative_gain": aggregates[kind]["relative_gain"]
            >= float(config["gate"]["minimum_task_relative_gain"]),
            "subject_wins": aggregates[kind]["subject_wins"]
            >= int(config["gate"]["minimum_task_subject_wins"]),
        }
        for kind in ("direct", "recurrent")
    }
    state_checks = {
        "relative_gain_over_direct": recurrent_gain
        >= float(config["gate"]["minimum_recurrent_gain_over_direct"]),
        "subject_wins_over_direct": recurrent_wins
        >= int(config["gate"]["minimum_recurrent_subject_wins"]),
    }
    if all(task_checks["recurrent"].values()) and all(state_checks.values()):
        decision = "OPEN_PERSISTENT_PREFIX_RESPONSIBILITY_CONTROLLER"
    elif all(task_checks["direct"].values()) or all(task_checks["recurrent"].values()):
        decision = "OPEN_PREFIX_RESPONSIBILITY_WITHOUT_STATE_CLAIM"
    else:
        decision = "REJECT_TESTED_PREFIX_RISK_MODELS"
    return {
        "schema": "autorole.daphnet-prefix-conditioned-teacher-result.v1",
        "decision": decision,
        "result": {
            "by_subject": subject_rows,
            "aggregate": {
                "reference_loss": reference_loss,
                "prefix_oracle_loss": oracle_loss,
                "arms": aggregates,
                "recurrent_gain_over_direct": recurrent_gain,
                "recurrent_subject_wins_over_direct": recurrent_wins,
                "parameter_budget": budget,
            },
            "reproduction": reproduction,
            "checks": {
                "task": task_checks,
                "persistent_state": state_checks,
                "exact_site_epoch_work": exact_work,
                "prior_reproduced": reproduction["passed"],
            },
        },
        "scientific_boundary": {
            "held_remainder_values_labels_losses_used_as_input": False,
            "train_only_counterfactual_targets": True,
            "same_cut_causal_task_policy": True,
            "all_node_sentinel_telemetry_accounted": False,
            "network_admission_eligible": False,
            "opened_subjects": [1, 2, 3, 4, 5, 6],
            "reserved_subjects_opened": [],
            "q7_hardware_ble_energy_used": False,
        },
    }


__all__ = [
    "RiskSequence",
    "build_paid_prefix_features",
    "build_remainder_risk_targets",
    "parameter_budget",
    "predict_risk_sequences",
    "run_prefix_conditioned_teacher",
    "split_risk_sequences",
    "train_risk_model",
    "validate_prefix_teacher_config",
]
