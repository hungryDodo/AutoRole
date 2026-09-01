"""Nested causal prior-block value controller for Daphnet high-rate sensing."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Any, Mapping

import numpy as np

from autorole.data.daphnet import DaphnetData, DaphnetEpochs
from autorole.train.daphnet_temporal_allocation import (
    ACTION_COSTS,
    ACTION_COUNT,
    DecisionBlocks,
    ModeFeatures,
    _action_features,
    _control_schedules,
    _schedule_metrics,
    build_blocks,
    extract_features,
    fit_masked_decoder,
    fit_ridge,
)


@dataclass(frozen=True)
class SubjectArtifact:
    subject: int
    held_blocks: np.ndarray
    predictions: np.ndarray
    weights: np.ndarray
    value_features: np.ndarray
    value_targets: np.ndarray
    value_local_rows: np.ndarray


def validate_controller_config(value: Mapping[str, Any]) -> dict[str, Any]:
    config = dict(value)
    if config.get("schema") != "autorole.daphnet-prior-block-event-controller.v1":
        raise ValueError("Daphnet causal-controller schema mismatch")
    data = config.get("data")
    value_model = config.get("value_model")
    controller = config.get("controller")
    gate = config.get("gate")
    if not all(isinstance(section, Mapping) for section in (data, value_model, controller, gate)):
        raise ValueError("Daphnet causal-controller sections are incomplete")
    if tuple(data.get("opened_subjects", ())) != (1, 2, 3, 4, 5, 6):
        raise ValueError("Daphnet causal-controller subject roster changed")
    if tuple(data.get("reserved_subjects", ())) != (7, 8, 9, 10):
        raise ValueError("Daphnet causal-controller reserved roster changed")
    if (data.get("epoch_samples"), data.get("active_samples"), data.get("block_epochs")) != (64, 16, 4):
        raise ValueError("Daphnet causal-controller timing changed")
    if value_model.get("threshold_quantiles") != [0.50, 0.60, 0.70, 0.80, 0.90, 0.95]:
        raise ValueError("Daphnet causal-controller threshold grid changed")
    expected_controller = {
        "credit_refill_per_block": 1,
        "credit_capacity": 6,
        "burst_action": 7,
        "burst_cost": 3,
        "persistent_lease_blocks": 2,
        "matched_direct_lease_blocks": 1,
        "reset_credit_and_lease_at_source_segment": True,
        "first_block_has_no_prior_and_cannot_trigger": True,
    }
    if dict(controller) != expected_controller:
        raise ValueError("Daphnet causal-controller state recipe changed")
    if gate.get("minimum_subject_wins") != 5:
        raise ValueError("Daphnet causal-controller win gate changed")
    return config


def _all_predictions(model, features: ModeFeatures) -> np.ndarray:
    rows = np.arange(len(features.labels), dtype=np.int64)
    return np.stack([
        np.clip(model.predict(_action_features(features, rows, action)), 0.0, 1.0)
        for action in range(ACTION_COUNT)
    ], axis=1)


def block_freeze_indices(
    data: DaphnetData, epochs: DaphnetEpochs, blocks: DecisionBlocks,
) -> np.ndarray:
    """Return log freeze-band/locomotion-band power for each block and body site."""
    result = np.empty((len(blocks.epoch_indices), 3), dtype=np.float64)
    frequencies = np.fft.rfftfreq(256, d=1.0 / 64.0)
    locomotion = (frequencies >= 0.5) & (frequencies < 3.0)
    freezing = (frequencies >= 3.0) & (frequencies <= 8.0)
    for block, epoch_rows in enumerate(blocks.epoch_indices):
        starts = epochs.row_starts[epoch_rows]
        if not np.array_equal(starts, starts[0] + np.arange(4) * 64):
            raise ValueError("Daphnet four-second block is not source-contiguous")
        values = data.values[int(starts[0]):int(starts[0]) + 256, :, 1].astype(np.float64)
        values -= values.mean(axis=0, keepdims=True)
        power = np.square(np.abs(np.fft.rfft(values, axis=0)))
        ratio = power[freezing].sum(axis=0) / np.maximum(power[locomotion].sum(axis=0), 1e-12)
        result[block] = np.log1p(ratio)
    return result


def _prior_value_rows(
    features: ModeFeatures, blocks: DecisionBlocks, held_blocks: np.ndarray,
    predictions: np.ndarray, weights: np.ndarray, freeze_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_rows: list[np.ndarray] = []
    targets: list[float] = []
    local_rows: list[int] = []
    for local, block in enumerate(held_blocks.tolist()):
        if blocks.block_in_segment[block] == 0:
            continue
        prior = block - 1
        if blocks.segment_ids[prior] != blocks.segment_ids[block]:
            raise RuntimeError("prior-block feature crossed a source reset")
        prior_epochs = blocks.epoch_indices[prior]
        sentinel = features.sentinel[prior_epochs]
        base = np.concatenate((sentinel.mean(axis=0), sentinel.std(axis=0), sentinel[-1]))
        action_rows = []
        for action in range(ACTION_COUNT):
            prior_probability = predictions[prior_epochs, action]
            probability_summary = np.asarray([
                prior_probability.mean(), prior_probability.max(), prior_probability[-1],
                prior_probability[-1] - prior_probability[0],
            ])
            mask = np.asarray([(action >> node) & 1 for node in range(3)], dtype=np.float64)
            action_rows.append(np.concatenate((
                base, probability_summary, mask, freeze_indices[prior] * mask,
                np.asarray([ACTION_COSTS[action] / 3.0]),
            )))
        x_rows.append(np.stack(action_rows))
        current = blocks.epoch_indices[block]
        loss0 = np.sum(
            weights[current] * np.square(predictions[current, 0] - features.labels[current]),
            dtype=np.float64,
        )
        loss7 = np.sum(
            weights[current] * np.square(predictions[current, 7] - features.labels[current]),
            dtype=np.float64,
        )
        targets.append(float((loss0 - loss7) / np.sum(weights[current], dtype=np.float64)))
        local_rows.append(local)
    if not x_rows:
        raise ValueError("Daphnet causal controller has no prior-block rows")
    return np.stack(x_rows), np.asarray(targets), np.asarray(local_rows, dtype=np.int64)


def _subject_artifact(
    subject: int, decoder_subjects: tuple[int, ...], features: ModeFeatures,
    epochs: DaphnetEpochs, blocks: DecisionBlocks, freeze_indices: np.ndarray, ridge: float,
) -> SubjectArtifact:
    train_rows = np.flatnonzero(np.isin(epochs.subjects, decoder_subjects))
    model, positive, negative = fit_masked_decoder(features, train_rows, ridge)
    predictions = _all_predictions(model, features)
    weights = np.where(features.labels > 0.5, positive, negative)
    held_blocks = np.flatnonzero(blocks.subjects == subject)
    values, targets, local_rows = _prior_value_rows(
        features, blocks, held_blocks, predictions, weights, freeze_indices)
    return SubjectArtifact(
        subject, held_blocks, predictions, weights, values, targets, local_rows)


def _fit_value(artifacts: list[SubjectArtifact], ridge: float):
    values = np.concatenate([row.value_features.reshape(-1, row.value_features.shape[-1]) for row in artifacts])
    targets = np.concatenate([np.repeat(row.value_targets, ACTION_COUNT) for row in artifacts])
    owners = np.concatenate([
        np.full(len(row.value_targets) * ACTION_COUNT, row.subject, dtype=np.int16)
        for row in artifacts
    ])
    counts = {owner: int(np.count_nonzero(owners == owner)) for owner in np.unique(owners)}
    weights = np.asarray([1.0 / counts[int(owner)] for owner in owners], dtype=np.float64)
    weights *= len(weights) / np.sum(weights)
    return fit_ridge(values, targets, ridge=ridge, weights=weights)


def _nested_models(artifacts: list[SubjectArtifact], ridge: float) -> dict[int, Any]:
    models = {}
    for row in artifacts:
        models[row.subject] = _fit_value(
            [candidate for candidate in artifacts if candidate.subject != row.subject], ridge)
    return models


def controller_schedule(
    scores: np.ndarray, segments: np.ndarray, *, threshold: float,
    credit_capacity: int, lease_blocks: int,
) -> np.ndarray:
    if scores.shape != segments.shape or lease_blocks not in (1, 2):
        raise ValueError("causal controller inputs are invalid")
    actions = np.zeros(len(scores), dtype=np.int8)
    credit = 0
    lease = 0
    previous_segment = None
    for index, (score, segment) in enumerate(zip(scores.tolist(), segments.tolist(), strict=True)):
        if segment != previous_segment:
            credit = 0
            lease = 0
            previous_segment = segment
        credit = min(credit_capacity, credit + 1)
        if np.isfinite(score) and score >= threshold:
            lease = max(lease, lease_blocks)
        if lease > 0 and credit >= 3:
            actions[index] = 7
            credit -= 3
        if lease > 0:
            lease -= 1
    return actions


def _rollout_controller(
    artifact: SubjectArtifact, model: Any, segments: np.ndarray, *, threshold: float,
    credit_capacity: int, lease_blocks: int,
) -> np.ndarray:
    scores = np.full(len(artifact.held_blocks), -np.inf, dtype=np.float64)
    actions = np.zeros(len(scores), dtype=np.int8)
    credit = 0
    lease = 0
    previous_segment = None
    feature_by_local = {
        int(local): artifact.value_features[index]
        for index, local in enumerate(artifact.value_local_rows.tolist())
    }
    for index, segment in enumerate(segments.tolist()):
        if segment != previous_segment:
            credit = 0
            lease = 0
            previous_segment = segment
        credit = min(credit_capacity, credit + 1)
        if index in feature_by_local:
            prior_action = int(actions[index - 1])
            scores[index] = float(model.predict(feature_by_local[index][prior_action:prior_action + 1])[0])
        if np.isfinite(scores[index]) and scores[index] >= threshold:
            lease = max(lease, lease_blocks)
        if lease > 0 and credit >= 3:
            actions[index] = 7
            credit -= 3
        if lease > 0:
            lease -= 1
    return actions


def _thresholds(
    artifacts: list[SubjectArtifact], models: dict[int, Any], quantiles: list[float],
) -> tuple[float, ...]:
    finite = np.concatenate([
        models[row.subject].predict(
            row.value_features[:, (0, 7), :].reshape(-1, row.value_features.shape[-1]))
        for row in artifacts
    ])
    if not len(finite):
        raise ValueError("Daphnet causal controller has no finite OOF scores")
    return tuple(sorted(set(float(np.quantile(finite, value)) for value in quantiles)))


def _metrics_for_schedule(
    artifact: SubjectArtifact, schedule: np.ndarray, blocks: DecisionBlocks,
    features: ModeFeatures,
) -> dict[str, float | int]:
    return _schedule_metrics(
        schedule, artifact.held_blocks, blocks, artifact.predictions,
        features.labels, artifact.weights,
    )


def _select_threshold(
    artifacts: list[SubjectArtifact], models: dict[int, Any], thresholds: tuple[float, ...],
    *, lease_blocks: int, blocks: DecisionBlocks, features: ModeFeatures, capacity: int,
) -> tuple[float, float]:
    rows = []
    for threshold in thresholds:
        losses = []
        for artifact in artifacts:
            segments = blocks.segment_ids[artifact.held_blocks]
            schedule = _rollout_controller(
                artifact, models[artifact.subject], segments, threshold=threshold,
                credit_capacity=capacity, lease_blocks=lease_blocks,
            )
            losses.append(float(_metrics_for_schedule(artifact, schedule, blocks, features)["loss"]))
        rows.append((float(np.mean(losses)), threshold))
    return min(rows, key=lambda value: (value[0], value[1]))[1], min(row[0] for row in rows)


def _select_fixed_control(
    artifacts: list[SubjectArtifact], blocks: DecisionBlocks, features: ModeFeatures,
) -> tuple[str, float]:
    totals: dict[str, list[float]] = {}
    for artifact in artifacts:
        schedules = _control_schedules(blocks, artifact.held_blocks)
        for name, schedule in schedules.items():
            totals.setdefault(name, []).append(float(
                _metrics_for_schedule(artifact, schedule, blocks, features)["loss"]))
    rows = [(float(np.mean(losses)), name) for name, losses in totals.items()]
    best = min(rows, key=lambda value: (value[0], value[1]))
    return best[1], best[0]


def run_causal_controller(
    data: DaphnetData, epochs: DaphnetEpochs, config: Mapping[str, Any],
) -> dict[str, Any]:
    config = validate_controller_config(config)
    features = extract_features(data, epochs)
    blocks = build_blocks(epochs)
    freeze_indices = block_freeze_indices(data, epochs, blocks)
    decoder_ridge = float(config["decoder"]["ridge"])
    value_ridge = float(config["value_model"]["ridge"])
    capacity = int(config["controller"]["credit_capacity"])
    subject_rows = []
    for held in range(1, 7):
        outer_subjects = tuple(value for value in range(1, 7) if value != held)
        train_artifacts = [
            _subject_artifact(
                teacher, tuple(value for value in outer_subjects if value != teacher),
                features, epochs, blocks, freeze_indices, decoder_ridge,
            )
            for teacher in outer_subjects
        ]
        nested_models = _nested_models(train_artifacts, value_ridge)
        thresholds = _thresholds(
            train_artifacts, nested_models, config["value_model"]["threshold_quantiles"])
        persistent_threshold, persistent_train_loss = _select_threshold(
            train_artifacts, nested_models, thresholds, lease_blocks=2,
            blocks=blocks, features=features, capacity=capacity,
        )
        direct_threshold, direct_train_loss = _select_threshold(
            train_artifacts, nested_models, thresholds, lease_blocks=1,
            blocks=blocks, features=features, capacity=capacity,
        )
        fixed_name, fixed_train_loss = _select_fixed_control(train_artifacts, blocks, features)
        reference_name = "matched_direct" if direct_train_loss < fixed_train_loss else fixed_name
        final_value_model = _fit_value(train_artifacts, value_ridge)
        held_artifact = _subject_artifact(
            held, outer_subjects, features, epochs, blocks, freeze_indices, decoder_ridge)
        segments = blocks.segment_ids[held_artifact.held_blocks]
        persistent_actions = _rollout_controller(
            held_artifact, final_value_model, segments, threshold=persistent_threshold,
            credit_capacity=capacity, lease_blocks=2,
        )
        direct_actions = _rollout_controller(
            held_artifact, final_value_model, segments, threshold=direct_threshold,
            credit_capacity=capacity, lease_blocks=1,
        )
        fixed_actions = _control_schedules(blocks, held_artifact.held_blocks)[fixed_name]
        persistent = _metrics_for_schedule(held_artifact, persistent_actions, blocks, features)
        direct = _metrics_for_schedule(held_artifact, direct_actions, blocks, features)
        fixed = _metrics_for_schedule(held_artifact, fixed_actions, blocks, features)
        reference = direct if reference_name == "matched_direct" else fixed
        reference_actions = direct_actions if reference_name == "matched_direct" else fixed_actions
        subject_rows.append({
            "held_subject": held,
            "threshold_grid": list(thresholds),
            "persistent_threshold": persistent_threshold,
            "direct_threshold": direct_threshold,
            "train_selection_loss": {
                "persistent": persistent_train_loss,
                "matched_direct": direct_train_loss,
                "selected_fixed": fixed_train_loss,
            },
            "selected_fixed_arm": fixed_name,
            "reference_arm": reference_name,
            "persistent": persistent,
            "matched_direct": direct,
            "selected_fixed": fixed,
            "reference": reference,
            "persistent_gain": (float(reference["loss"]) - float(persistent["loss"])) / float(reference["loss"]),
            "persistent_gain_over_direct": (float(direct["loss"]) - float(persistent["loss"])) / float(direct["loss"]),
            "value_model_sha256": hashlib.sha256(
                final_value_model.coefficients.astype("<f8").tobytes()).hexdigest(),
            "persistent_actions": persistent_actions.tolist(),
            "direct_actions": direct_actions.tolist(),
            "reference_actions": reference_actions.tolist(),
        })

    def mean(arm: str, metric: str) -> float:
        return float(np.mean([row[arm][metric] for row in subject_rows]))

    reference_loss = mean("reference", "loss")
    persistent_loss = mean("persistent", "loss")
    direct_loss = mean("matched_direct", "loss")
    fixed_loss = mean("selected_fixed", "loss")
    gain = (reference_loss - persistent_loss) / reference_loss
    state_gain = (direct_loss - persistent_loss) / direct_loss
    wins = sum(row["persistent"]["loss"] < row["reference"]["loss"] for row in subject_rows)
    persistent_checks = {
        "relative_gain": gain >= float(config["gate"]["minimum_relative_gain"]),
        "subject_wins": wins >= int(config["gate"]["minimum_subject_wins"]),
        "persistent_gain_over_direct": state_gain >= float(config["gate"]["minimum_persistent_gain_over_direct"]),
        "balanced_error_noninferior": mean("persistent", "balanced_error") <= mean("reference", "balanced_error") + 1e-12,
        "onset_delay_noninferior": mean("persistent", "mean_onset_delay_epochs") <= mean("reference", "mean_onset_delay_epochs") + 1e-12,
        "work_noninferior_each_subject": all(
            row["persistent"]["high_rate_node_blocks"] <= row["reference"]["high_rate_node_blocks"]
            for row in subject_rows
        ),
        "switches_not_above_direct": all(
            row["persistent"]["switches"] <= row["matched_direct"]["switches"]
            for row in subject_rows
        ),
    }
    direct_gain = (fixed_loss - direct_loss) / fixed_loss
    direct_wins = sum(
        row["matched_direct"]["loss"] < row["selected_fixed"]["loss"] for row in subject_rows)
    direct_checks = {
        "relative_gain": direct_gain >= float(config["gate"]["minimum_relative_gain"]),
        "subject_wins": direct_wins >= int(config["gate"]["minimum_subject_wins"]),
        "balanced_error_noninferior": mean("matched_direct", "balanced_error") <= mean("selected_fixed", "balanced_error") + 1e-12,
        "onset_delay_noninferior": mean("matched_direct", "mean_onset_delay_epochs") <= mean("selected_fixed", "mean_onset_delay_epochs") + 1e-12,
        "work_noninferior_each_subject": all(
            row["matched_direct"]["high_rate_node_blocks"] <= row["selected_fixed"]["high_rate_node_blocks"]
            for row in subject_rows
        ),
    }
    if all(persistent_checks.values()):
        decision = "OPEN_DAPHNET_PERSISTENT_EVENT_CONTROLLER"
    elif all(direct_checks.values()):
        decision = "NARROW_DAPHNET_DIRECT_ADAPTIVE_SENSING"
    else:
        decision = "PIVOT_PERSISTENT_FAULT_ALLOCATION_CEILING"
    return {
        "schema": "autorole.daphnet-prior-block-event-controller-result.v1",
        "decision": decision,
        "result": {
            "by_subject": subject_rows,
            "aggregate": {
                "reference_loss": reference_loss,
                "persistent_loss": persistent_loss,
                "matched_direct_loss": direct_loss,
                "selected_fixed_loss": fixed_loss,
                "persistent_relative_gain": gain,
                "persistent_gain_over_direct": state_gain,
                "direct_relative_gain_over_fixed": direct_gain,
                "subject_wins": wins,
                "direct_subject_wins": direct_wins,
                "reference_balanced_error": mean("reference", "balanced_error"),
                "persistent_balanced_error": mean("persistent", "balanced_error"),
                "reference_onset_delay_epochs": mean("reference", "mean_onset_delay_epochs"),
                "persistent_onset_delay_epochs": mean("persistent", "mean_onset_delay_epochs"),
                "reference_work": mean("reference", "high_rate_node_blocks"),
                "persistent_work": mean("persistent", "high_rate_node_blocks"),
                "oracle_gap_recovery": gain / float(config["prior_ceiling"]["relative_gain"]),
            },
            "checks": {"persistent": persistent_checks, "matched_direct": direct_checks},
        },
        "scientific_boundary": {
            "action_is_prior_block_causal": True,
            "current_values_labels_future_hidden_outcomes_used": False,
            "centralized_low_rate_union": True,
            "low_rate_telemetry_accounted": False,
            "network_admission_eligible": False,
            "opened_subjects": [1, 2, 3, 4, 5, 6],
            "reserved_subjects_opened": [],
            "q7_hardware_ble_energy_used": False,
        },
    }


__all__ = [
    "block_freeze_indices", "controller_schedule", "run_causal_controller",
    "validate_controller_config",
]
