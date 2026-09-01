"""Equal-budget temporal high-rate allocation ceiling on Daphnet FOG events."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Any, Mapping

import numpy as np

from autorole.data.daphnet import DaphnetData, DaphnetEpochs, NODE_NAMES


ACTION_COUNT = 1 << len(NODE_NAMES)
ACTION_COSTS = np.asarray([value.bit_count() for value in range(ACTION_COUNT)], dtype=np.int8)


@dataclass(frozen=True)
class ModeFeatures:
    sentinel: np.ndarray
    rich: np.ndarray
    labels: np.ndarray


@dataclass(frozen=True)
class DecisionBlocks:
    epoch_indices: np.ndarray
    subjects: np.ndarray
    segment_ids: np.ndarray
    block_in_segment: np.ndarray
    discarded_epochs: int


@dataclass(frozen=True)
class RidgeModel:
    mean: np.ndarray
    scale: np.ndarray
    coefficients: np.ndarray

    def predict(self, values: np.ndarray) -> np.ndarray:
        standardized = (values.astype(np.float64) - self.mean) / self.scale
        design = np.concatenate((standardized, np.ones((len(values), 1))), axis=1)
        return design @ self.coefficients


@dataclass(frozen=True)
class HistoricalModels:
    sentinel: RidgeModel
    richer: RidgeModel
    positive_weight: float
    negative_weight: float


def validate_config(value: Mapping[str, Any]) -> dict[str, Any]:
    config = dict(value)
    if config.get("schema") != "autorole.daphnet-temporal-allocation-ceiling.v1":
        raise ValueError("Daphnet temporal config schema mismatch")
    data = config.get("data")
    model = config.get("model")
    gate = config.get("gate")
    if not isinstance(data, Mapping) or not isinstance(model, Mapping) or not isinstance(gate, Mapping):
        raise ValueError("Daphnet temporal config sections are incomplete")
    if tuple(data.get("opened_subjects", ())) != (1, 2, 3, 4, 5, 6):
        raise ValueError("Daphnet temporal opened-subject roster changed")
    if tuple(data.get("reserved_subjects", ())) != (7, 8, 9, 10):
        raise ValueError("Daphnet temporal reserved-subject roster changed")
    if (data.get("epoch_samples"), data.get("active_samples"), data.get("block_epochs")) != (64, 16, 4):
        raise ValueError("Daphnet temporal timing changed")
    if float(model.get("ridge", 0.0)) <= 0:
        raise ValueError("Daphnet temporal ridge must be positive")
    if gate.get("minimum_subject_wins") != 5:
        raise ValueError("Daphnet temporal subject-win gate changed")
    if not 0.0 <= float(gate.get("minimum_relative_gain", -1.0)) <= 1.0:
        raise ValueError("Daphnet temporal gain gate is invalid")
    return config


def extract_features(data: DaphnetData, epochs: DaphnetEpochs) -> ModeFeatures:
    sentinel_rows: list[np.ndarray] = []
    rich_rows: list[np.ndarray] = []
    for start in epochs.row_starts.tolist():
        window = data.values[start:start + 64].astype(np.float64)
        if window.shape != (64, 3, 3):
            raise ValueError("Daphnet epoch shape changed")
        sentinel_rows.append(window[::8].reshape(-1))
        nodes = []
        for node in range(3):
            values = window[:, node, :]
            binned = values.reshape(16, 4, 3).mean(axis=1).reshape(-1)
            statistics = np.concatenate((
                values.mean(axis=0), values.std(axis=0), values.min(axis=0),
                values.max(axis=0), np.mean(np.abs(np.diff(values, axis=0)), axis=0),
            ))
            nodes.append(np.concatenate((binned, statistics)))
        rich_rows.append(np.stack(nodes))
    return ModeFeatures(
        sentinel=np.stack(sentinel_rows).astype(np.float32),
        rich=np.stack(rich_rows).astype(np.float32),
        labels=(epochs.freeze_samples >= 16).astype(np.float64),
    )


def build_blocks(epochs: DaphnetEpochs) -> DecisionBlocks:
    rows: list[list[int]] = []
    subjects: list[int] = []
    segments: list[int] = []
    block_numbers: list[int] = []
    discarded = 0
    boundaries = np.concatenate((
        np.asarray([0]), np.flatnonzero(epochs.segment_ids[1:] != epochs.segment_ids[:-1]) + 1,
        np.asarray([len(epochs.segment_ids)]),
    ))
    for left, right in zip(boundaries[:-1], boundaries[1:], strict=True):
        count = (right - left) // 4
        discarded += int((right - left) - count * 4)
        for block in range(count):
            start = int(left + block * 4)
            rows.append(list(range(start, start + 4)))
            subjects.append(int(epochs.subjects[start]))
            segments.append(int(epochs.segment_ids[start]))
            block_numbers.append(block)
    return DecisionBlocks(
        epoch_indices=np.asarray(rows, dtype=np.int64),
        subjects=np.asarray(subjects, dtype=np.int16),
        segment_ids=np.asarray(segments, dtype=np.int32),
        block_in_segment=np.asarray(block_numbers, dtype=np.int16),
        discarded_epochs=discarded,
    )


def fit_ridge(
    values: np.ndarray, targets: np.ndarray, *, ridge: float, weights: np.ndarray,
) -> RidgeModel:
    x = values.astype(np.float64)
    y = targets.astype(np.float64)
    if x.ndim != 2 or y.shape != (len(x),) or weights.shape != (len(x),):
        raise ValueError("ridge arrays have incompatible shapes")
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-8] = 1.0
    design = np.concatenate(((x - mean) / scale, np.ones((len(x), 1))), axis=1)
    root = np.sqrt(weights.astype(np.float64))[:, None]
    weighted = design * root
    penalty = np.eye(design.shape[1], dtype=np.float64) * ridge
    penalty[-1, -1] = 0.0
    coefficients = np.linalg.solve(
        weighted.T @ weighted + penalty, weighted.T @ (y * root[:, 0]))
    return RidgeModel(mean=mean, scale=scale, coefficients=coefficients)


def _class_weights(labels: np.ndarray) -> tuple[np.ndarray, float, float]:
    positive = float(np.mean(labels))
    if not 0.0 < positive < 1.0:
        raise ValueError("training rows require both event classes")
    positive_weight = 0.5 / positive
    negative_weight = 0.5 / (1.0 - positive)
    return (
        np.where(labels > 0.5, positive_weight, negative_weight),
        positive_weight, negative_weight,
    )


def fit_historical_models(features: ModeFeatures, rows: np.ndarray, ridge: float) -> HistoricalModels:
    labels = features.labels[rows]
    weights, positive, negative = _class_weights(labels)
    sentinel = fit_ridge(features.sentinel[rows], labels, ridge=ridge, weights=weights)
    richer_x = np.concatenate([
        np.concatenate((features.sentinel[rows], features.rich[rows, node]), axis=1)
        for node in range(3)
    ])
    richer = fit_ridge(
        richer_x, np.concatenate([labels] * 3), ridge=ridge,
        weights=np.concatenate([weights] * 3),
    )
    return HistoricalModels(sentinel, richer, positive, negative)


def _historical_losses(
    models: HistoricalModels, features: ModeFeatures, rows: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    labels = features.labels[rows]
    weights = np.where(labels > 0.5, models.positive_weight, models.negative_weight)
    base = np.clip(models.sentinel.predict(features.sentinel[rows]), 0.0, 1.0)
    sentinel_loss = weights * np.square(base - labels)
    losses = []
    for node in range(3):
        joined = np.concatenate((features.sentinel[rows], features.rich[rows, node]), axis=1)
        prediction = np.clip(models.richer.predict(joined), 0.0, 1.0)
        losses.append(weights * np.square(prediction - labels))
    return sentinel_loss, np.stack(losses, axis=1), weights


def _action_features(features: ModeFeatures, rows: np.ndarray, action: int) -> np.ndarray:
    rich = np.zeros((len(rows), 3, features.rich.shape[2]), dtype=np.float64)
    mask = np.asarray([(action >> node) & 1 for node in range(3)], dtype=np.float64)
    for node in range(3):
        if mask[node]:
            rich[:, node] = features.rich[rows, node]
    masks = np.broadcast_to(mask, (len(rows), 3))
    return np.concatenate((features.sentinel[rows], rich.reshape(len(rows), -1), masks), axis=1)


def fit_masked_decoder(features: ModeFeatures, rows: np.ndarray, ridge: float) -> tuple[RidgeModel, float, float]:
    labels = features.labels[rows]
    weights, positive, negative = _class_weights(labels)
    count = len(rows) * ACTION_COUNT
    sums = None
    square_sums = None
    for action in range(ACTION_COUNT):
        values = _action_features(features, rows, action)
        sums = values.sum(axis=0) if sums is None else sums + values.sum(axis=0)
        square_sums = np.square(values).sum(axis=0) if square_sums is None else square_sums + np.square(values).sum(axis=0)
    assert sums is not None and square_sums is not None
    mean = sums / count
    scale = np.sqrt(np.maximum(square_sums / count - np.square(mean), 0.0))
    scale[scale < 1e-8] = 1.0
    dimension = len(mean) + 1
    xtx = np.zeros((dimension, dimension), dtype=np.float64)
    xty = np.zeros(dimension, dtype=np.float64)
    root = np.sqrt(weights)[:, None]
    for action in range(ACTION_COUNT):
        values = _action_features(features, rows, action)
        design = np.concatenate(((values - mean) / scale, np.ones((len(rows), 1))), axis=1)
        weighted = design * root
        xtx += weighted.T @ weighted
        xty += weighted.T @ (labels * root[:, 0])
    penalty = np.eye(dimension, dtype=np.float64) * ridge
    penalty[-1, -1] = 0.0
    return RidgeModel(mean, scale, np.linalg.solve(xtx + penalty, xty)), positive, negative


def _block_loss(epoch_loss: np.ndarray, weights: np.ndarray, rows: np.ndarray) -> float:
    return float(np.sum(epoch_loss[rows], dtype=np.float64) / np.sum(weights[rows], dtype=np.float64))


def _historical_train_static(
    held: int, features: ModeFeatures, epochs: DaphnetEpochs, blocks: DecisionBlocks, ridge: float,
) -> int:
    owner_means = []
    outer = tuple(subject for subject in range(1, 7) if subject != held)
    all_rows = np.arange(len(epochs.subjects), dtype=np.int64)
    for teacher in outer:
        train = np.flatnonzero(np.isin(epochs.subjects, [value for value in outer if value != teacher]))
        models = fit_historical_models(features, train, ridge)
        _, node_loss, weights = _historical_losses(models, features, all_rows)
        owner_blocks = np.flatnonzero(blocks.subjects == teacher)
        per_block = np.stack([
            [_block_loss(node_loss[:, node], weights, blocks.epoch_indices[index]) for node in range(3)]
            for index in owner_blocks
        ])
        owner_means.append(per_block.mean(axis=0))
    return int(np.argmin(np.stack(owner_means).mean(axis=0)))


def reproduce_historical(
    features: ModeFeatures, epochs: DaphnetEpochs, blocks: DecisionBlocks, ridge: float,
) -> dict[str, Any]:
    rows = []
    all_epoch_rows = np.arange(len(epochs.subjects), dtype=np.int64)
    for held in range(1, 7):
        train = np.flatnonzero(epochs.subjects != held)
        models = fit_historical_models(features, train, ridge)
        sentinel, node_loss, weights = _historical_losses(models, features, all_epoch_rows)
        held_blocks = np.flatnonzero(blocks.subjects == held)
        held_epochs = blocks.epoch_indices[held_blocks].reshape(-1)
        held_best = int(np.argmin(np.sum(node_loss[held_epochs], axis=0, dtype=np.float64)))
        train_static = _historical_train_static(held, features, epochs, blocks, ridge)
        actions = []
        for block_index in held_blocks.tolist():
            if blocks.block_in_segment[block_index] == 0:
                actions.append(train_static)
            else:
                losses = np.asarray([
                    _block_loss(node_loss[:, node], weights, blocks.epoch_indices[block_index])
                    for node in range(3)
                ])
                best = float(np.min(losses))
                actions.append(held_best if losses[held_best] <= best + 1e-12 else int(np.argmin(losses)))
        denominator = float(np.sum(weights[held_epochs], dtype=np.float64))
        truth_numerator = sum(
            float(np.sum(node_loss[blocks.epoch_indices[block], action], dtype=np.float64))
            for block, action in zip(held_blocks.tolist(), actions, strict=True)
        )
        rows.append({
            "held_subject": held,
            "all_sentinel_only": float(np.sum(sentinel[held_epochs], dtype=np.float64) / denominator),
            "held_best_fixed_envelope": float(np.sum(node_loss[held_epochs, held_best], dtype=np.float64) / denominator),
            "truth_oracle": truth_numerator / denominator,
            "held_best_node": held_best,
            "train_static_node": train_static,
        })
    return {
        "by_subject": rows,
        "means": {name: float(np.mean([row[name] for row in rows])) for name in (
            "all_sentinel_only", "held_best_fixed_envelope", "truth_oracle")},
    }


def _pattern_schedule(count: int, pattern: tuple[int, ...], phase: int, offset: int) -> np.ndarray:
    costs = np.asarray([pattern[(index + phase) % len(pattern)] for index in range(count)], dtype=np.int8)
    delta = count - int(np.sum(costs))
    for index in range(count - 1, -1, -1):
        if delta > 0:
            change = min(3 - int(costs[index]), delta)
        elif delta < 0:
            change = -min(int(costs[index]), -delta)
        else:
            break
        costs[index] += change
        delta -= change
    if delta or int(np.sum(costs)) != count:
        raise RuntimeError("failed to build exact-budget temporal control")
    actions = []
    for index, cost in enumerate(costs.tolist()):
        nodes = [((index + offset + step) % 3) for step in range(cost)]
        actions.append(sum(1 << node for node in nodes))
    return np.asarray(actions, dtype=np.int8)


def _control_schedules(blocks: DecisionBlocks, held_blocks: np.ndarray) -> dict[str, np.ndarray]:
    schedules: dict[str, np.ndarray] = {}
    for node in range(3):
        schedules[f"fixed_{NODE_NAMES[node]}"] = np.full(len(held_blocks), 1 << node, dtype=np.int8)
    for offset in range(3):
        schedules[f"round_robin_{offset}"] = np.asarray([
            1 << ((int(blocks.block_in_segment[index]) + offset) % 3) for index in held_blocks
        ], dtype=np.int8)
    for pattern_name, pattern in (("triple_burst", (3, 0, 0)), ("pair_burst", (2, 0))):
        for phase in range(len(pattern)):
            for offset in range(3):
                schedule = np.empty(len(held_blocks), dtype=np.int8)
                for segment in np.unique(blocks.segment_ids[held_blocks]).tolist():
                    local = np.flatnonzero(blocks.segment_ids[held_blocks] == segment)
                    schedule[local] = _pattern_schedule(len(local), pattern, phase, offset)
                schedules[f"{pattern_name}_p{phase}_o{offset}"] = schedule
    for schedule in schedules.values():
        if int(np.sum(ACTION_COSTS[schedule])) != len(held_blocks):
            raise RuntimeError("temporal control violates exact work")
    return schedules


def _exact_budget_oracle(block_losses: np.ndarray, segments: np.ndarray) -> np.ndarray:
    chosen = np.empty(len(block_losses), dtype=np.int8)
    for segment in np.unique(segments).tolist():
        local = np.flatnonzero(segments == segment)
        count = len(local)
        dp = np.full((count + 1, count + 1), np.inf, dtype=np.float64)
        previous_budget = np.full((count + 1, count + 1), -1, dtype=np.int16)
        previous_action = np.full((count + 1, count + 1), -1, dtype=np.int8)
        dp[0, 0] = 0.0
        for step in range(count):
            for budget in np.flatnonzero(np.isfinite(dp[step])).tolist():
                for action, cost in enumerate(ACTION_COSTS.tolist()):
                    new_budget = budget + cost
                    if new_budget > count:
                        continue
                    candidate = dp[step, budget] + block_losses[local[step], action]
                    if candidate < dp[step + 1, new_budget] - 1e-15:
                        dp[step + 1, new_budget] = candidate
                        previous_budget[step + 1, new_budget] = budget
                        previous_action[step + 1, new_budget] = action
        if not np.isfinite(dp[count, count]):
            raise RuntimeError("exact temporal budget is unreachable")
        budget = count
        for step in range(count, 0, -1):
            action = int(previous_action[step, budget])
            chosen[local[step - 1]] = action
            budget = int(previous_budget[step, budget])
    return chosen


def _schedule_metrics(
    schedule: np.ndarray, held_blocks: np.ndarray, blocks: DecisionBlocks,
    predictions: np.ndarray, labels: np.ndarray, weights: np.ndarray,
) -> dict[str, float | int]:
    epoch_rows = blocks.epoch_indices[held_blocks].reshape(-1)
    epoch_actions = np.repeat(schedule, 4)
    selected = predictions[epoch_rows, epoch_actions]
    truth = labels[epoch_rows]
    weighted_loss = weights[epoch_rows] * np.square(selected - truth)
    positives = truth > 0.5
    predicted = selected >= 0.5
    false_negative = float(np.mean(~predicted[positives])) if np.any(positives) else 0.0
    false_positive = float(np.mean(predicted[~positives])) if np.any(~positives) else 0.0
    delays: list[int] = []
    segment_rows = np.repeat(blocks.segment_ids[held_blocks], 4)
    for segment in np.unique(segment_rows).tolist():
        local = np.flatnonzero(segment_rows == segment)
        active = positives[local]
        starts = np.flatnonzero(active & np.concatenate(([True], ~active[:-1])))
        for start in starts.tolist():
            stop = start + 1
            while stop < len(active) and active[stop]:
                stop += 1
            detections = np.flatnonzero(predicted[local[start:stop]])
            delays.append(int(detections[0]) if len(detections) else stop - start + 1)
    block_segments = blocks.segment_ids[held_blocks]
    switches = (schedule[1:] != schedule[:-1]) & (block_segments[1:] == block_segments[:-1])
    return {
        "loss": float(np.sum(weighted_loss, dtype=np.float64) / np.sum(weights[epoch_rows], dtype=np.float64)),
        "balanced_error": 0.5 * (false_negative + false_positive),
        "mean_onset_delay_epochs": float(np.mean(delays)) if delays else 0.0,
        "fog_onsets": len(delays),
        "high_rate_node_blocks": int(np.sum(ACTION_COSTS[schedule])),
        "switches": int(np.count_nonzero(switches)),
    }


def run_temporal_ceiling(
    data: DaphnetData, epochs: DaphnetEpochs, config: Mapping[str, Any],
) -> dict[str, Any]:
    config = validate_config(config)
    ridge = float(config["model"]["ridge"])
    features = extract_features(data, epochs)
    blocks = build_blocks(epochs)
    historical = reproduce_historical(features, epochs, blocks, ridge)
    expected = config["historical_reproduction"]["expected_means"]
    tolerance = float(config["historical_reproduction"]["absolute_tolerance"])
    differences = {name: historical["means"][name] - float(expected[name]) for name in expected}
    if any(abs(value) > tolerance for value in differences.values()):
        raise ValueError(f"historical Daphnet baseline did not reproduce: {differences}")

    subject_rows = []
    for held in range(1, 7):
        train_rows = np.flatnonzero(epochs.subjects != held)
        model, positive_weight, negative_weight = fit_masked_decoder(features, train_rows, ridge)
        predictions = np.stack([
            np.clip(model.predict(_action_features(features, np.arange(len(features.labels)), action)), 0.0, 1.0)
            for action in range(ACTION_COUNT)
        ], axis=1)
        weights = np.where(features.labels > 0.5, positive_weight, negative_weight)
        held_blocks = np.flatnonzero(blocks.subjects == held)
        block_costs = np.empty((len(held_blocks), ACTION_COUNT), dtype=np.float64)
        for local, block in enumerate(held_blocks.tolist()):
            rows = blocks.epoch_indices[block]
            for action in range(ACTION_COUNT):
                block_costs[local, action] = float(np.sum(
                    weights[rows] * np.square(predictions[rows, action] - features.labels[rows]),
                    dtype=np.float64,
                ))
        controls = _control_schedules(blocks, held_blocks)
        control_metrics = {
            name: _schedule_metrics(schedule, held_blocks, blocks, predictions, features.labels, weights)
            for name, schedule in controls.items()
        }
        reference_name = min(control_metrics, key=lambda name: (control_metrics[name]["loss"], name))
        reference = control_metrics[reference_name]
        oracle_schedule = _exact_budget_oracle(block_costs, blocks.segment_ids[held_blocks])
        oracle = _schedule_metrics(
            oracle_schedule, held_blocks, blocks, predictions, features.labels, weights)
        subject_rows.append({
            "held_subject": held,
            "blocks": len(held_blocks),
            "reference_arm": reference_name,
            "reference": reference,
            "oracle": oracle,
            "relative_gain": (float(reference["loss"]) - float(oracle["loss"])) / float(reference["loss"]),
            "action_change_fraction": float(np.mean(oracle_schedule != controls[reference_name])),
            "reference_schedule_sha256": hashlib.sha256(controls[reference_name].tobytes()).hexdigest(),
            "oracle_schedule_sha256": hashlib.sha256(oracle_schedule.tobytes()).hexdigest(),
            "control_losses": {name: row["loss"] for name, row in control_metrics.items()},
        })
    reference_loss = float(np.mean([row["reference"]["loss"] for row in subject_rows]))
    oracle_loss = float(np.mean([row["oracle"]["loss"] for row in subject_rows]))
    wins = sum(row["oracle"]["loss"] < row["reference"]["loss"] for row in subject_rows)
    reference_error = float(np.mean([row["reference"]["balanced_error"] for row in subject_rows]))
    oracle_error = float(np.mean([row["oracle"]["balanced_error"] for row in subject_rows]))
    reference_delay = float(np.mean([row["reference"]["mean_onset_delay_epochs"] for row in subject_rows]))
    oracle_delay = float(np.mean([row["oracle"]["mean_onset_delay_epochs"] for row in subject_rows]))
    change = float(np.mean([row["action_change_fraction"] for row in subject_rows]))
    gain = (reference_loss - oracle_loss) / reference_loss
    checks = {
        "relative_gain": gain >= float(config["gate"]["minimum_relative_gain"]),
        "subject_wins": wins >= int(config["gate"]["minimum_subject_wins"]),
        "balanced_error_noninferior": oracle_error <= reference_error + 1e-12,
        "onset_delay_noninferior": oracle_delay <= reference_delay + 1e-12,
        "schedule_change": change >= float(config["gate"]["minimum_schedule_change"]),
        "exact_work": all(
            row["reference"]["high_rate_node_blocks"] == row["oracle"]["high_rate_node_blocks"] == row["blocks"]
            for row in subject_rows
        ),
    }
    decision = "OPEN_CAUSAL_DAPHNET_EVENT_CONTROLLER" if all(checks.values()) else "PIVOT_PERSISTENT_FAULT_ALLOCATION_CEILING"
    trace = json.dumps(subject_rows, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return {
        "schema": "autorole.daphnet-temporal-allocation-result.v1",
        "decision": decision,
        "historical_reproduction": {**historical, "differences": differences, "passed": True},
        "result": {
            "by_subject": subject_rows,
            "aggregate": {
                "reference_loss": reference_loss, "oracle_loss": oracle_loss,
                "relative_gain": gain, "subject_wins": wins,
                "reference_balanced_error": reference_error, "oracle_balanced_error": oracle_error,
                "reference_onset_delay_epochs": reference_delay,
                "oracle_onset_delay_epochs": oracle_delay,
                "schedule_change_fraction": change,
            },
            "checks": checks,
            "schedule_trace_sha256": hashlib.sha256(trace).hexdigest(),
        },
        "scientific_boundary": {
            "admission_eligible": False,
            "current_fog_labels_used_by_oracle": True,
            "opened_subjects": [1, 2, 3, 4, 5, 6],
            "reserved_subjects_opened": [],
            "same_decoder_and_exact_high_rate_work": True,
            "network_q7_hardware_energy_used": False,
        },
    }


__all__ = [
    "ACTION_COSTS", "DecisionBlocks", "ModeFeatures", "build_blocks", "extract_features",
    "fit_masked_decoder", "reproduce_historical", "run_temporal_ceiling", "validate_config",
]
